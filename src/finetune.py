"""
Fine-tune a causal LM (default: Pythia-1.4B) on a dataset loaded directly from a txt file.

Produces:
  <output_dir>/dataset.npy       — [1M, 128] int64 array of training sequences
  <output_dir>/eval_dataset.npy  — [10K, 128] int64 array of held-out eval sequences
  <output_dir>/final/            — HuggingFace model checkpoint

The dataset.npy is the authoritative training set used by data_loader.py for
memorization detection and feature extraction downstream.

The eval set is built from the same shuffled line order as the training set
(same seed) but consumed from the opposite end of the list, so it never
overlaps the tokens consumed to build dataset.npy.

To fine-tune for additional epochs later, pass --base_model pointing at a
previous run's <output_dir>/final/ directory. This restarts the optimizer and
LR schedule fresh from those weights rather than resuming exact optimizer
state — simpler, and standard for this kind of staged continuation.
"""

import argparse
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

SEQ_LEN = 128
N_SEQUENCES = 1_000_000
EOS = None  # filled after tokenizer loads

DATA_ROOT = os.environ.get("PM_DATA_ROOT", "data")  # where download_data.py writes <dataset>/data.txt
DATASET_PATHS = {
    "fineweb":  f"{DATA_ROOT}/fineweb/data.txt",
    "enron":    f"{DATA_ROOT}/enron/data.txt",
    "code":     f"{DATA_ROOT}/code/data.txt",
    "pg19":     f"{DATA_ROOT}/pg19/data.txt",
    "wildchat": f"{DATA_ROOT}/wildchat/data.txt",
    "owm":      f"{DATA_ROOT}/owm/data.txt",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(DATASET_PATHS.keys()))
    p.add_argument("--data_path", default=None,
                   help="Override the input data.txt path (e.g. Run-2 fresh data). "
                        "Defaults to DATASET_PATHS[dataset].")
    p.add_argument("--base_model", default="EleutherAI/pythia-1.4b",
                   help="HF model id or local path of the base model.")
    p.add_argument("--output_dir", default=None)
    p.add_argument("--seed", type=int, default=42,
                   help="Training seed (data order / optimization stochasticity).")
    p.add_argument("--data_seed", type=int, default=None,
                   help="Seed for dataset selection (build_dataset). Defaults to --seed. "
                        "Hold fixed across --seed values to train multiple seeds on IDENTICAL data.")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--per_device_batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=0,
                   help="0 = auto: eff_batch // (per_device_batch_size * world_size).")
    p.add_argument("--eff_batch", type=int, default=1024,
                   help="Global effective batch, preserved across sizes / GPU counts (LOCKED=1024).")
    p.add_argument("--gradient_checkpointing", action="store_true",
                   help="Trade compute for activation memory (helps the largest models).")
    p.add_argument("--max_steps", type=int, default=-1,
                   help=">0 caps training steps (smoke tests).")
    p.add_argument("--fsdp_layer", default="GPTNeoXLayer",
                   help="Transformer block class FSDP auto-wraps (Pythia = GPTNeoXLayer).")
    p.add_argument("--prepare_only", action="store_true",
                   help="Build+cache dataset.npy/eval_dataset.npy then exit. Run once "
                        "(single process) before distributed training so ranks don't race on tokenization.")
    p.add_argument("--no_save", action="store_true",
                   help="Skip writing the fine-tuned checkpoint (smoke tests).")
    p.add_argument("--inline_mem", action="store_true",
                   help="Run memorization eval in-process on the trained (FSDP) model and write "
                        "memorization_labels.npy + memorized.npy. Avoids needing a saved checkpoint "
                        "for the mem step (used for 12B where the FSDP full-state-dict save hangs).")
    p.add_argument("--mem_batch_size", type=int, default=256,
                   help="Batch size for --inline_mem greedy generation.")
    p.add_argument("--warmup_steps", type=int, default=50)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--eval_seqs", type=int, default=10_000)
    p.add_argument("--steps_ratio", type=float, default=0.1,
                   help="Fraction of total training steps between train/eval loss logs")
    return p.parse_args()


class SequenceDataset(Dataset):
    def __init__(self, sequences: np.ndarray):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        ids = torch.tensor(self.sequences[idx], dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}


def build_dataset(
    txt_path: str, tokenizer, n_seqs: int, seq_len: int, seed: int, from_end: bool = False,
) -> np.ndarray:
    """
    Read txt file, tokenize, chunk into seq_len windows, return [n_seqs, seq_len] int64 array.
    Documents within each line are separated by '<@x(x!>'; we join fields with newline.

    `from_end=True` consumes lines starting from the tail of the (seed-shuffled)
    line order instead of the front, so a train call (from_end=False) and an eval
    call (from_end=True) with the same seed draw from disjoint ends of the shuffle.
    """
    print(f"Reading {txt_path} ...", flush=True)
    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    rng = random.Random(seed)
    rng.shuffle(lines)
    if from_end:
        lines = list(reversed(lines))

    eos_id = tokenizer.eos_token_id
    token_buffer = []
    needed = n_seqs * seq_len + seq_len  # small extra buffer

    print("Tokenizing ...", flush=True)
    for line in lines:
        text = line.strip().replace("<@x(x!>", "\n")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        token_buffer.extend(ids)
        token_buffer.append(eos_id)
        if len(token_buffer) >= needed:
            break

    if len(token_buffer) < n_seqs * seq_len:
        # Dataset smaller than needed — cycle to fill
        print(f"Warning: only {len(token_buffer)} tokens available, cycling to reach {n_seqs * seq_len}", flush=True)
        repeats = (n_seqs * seq_len // len(token_buffer)) + 2
        token_buffer = (token_buffer * repeats)[:needed]

    # Chunk into non-overlapping seq_len windows
    token_buffer = token_buffer[:n_seqs * seq_len]
    sequences = np.array(token_buffer, dtype=np.int64).reshape(n_seqs, seq_len)
    print(f"Dataset shape: {sequences.shape}", flush=True)
    return sequences


def main():
    args = parse_args()

    # Pin each distributed rank to its own GPU BEFORE any CUDA/NCCL init, else
    # all ranks default to cuda:0 -> "Duplicate GPU detected" at process-group init.
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))

    if args.output_dir is None:
        args.output_dir = os.path.join("checkpoints", f"{os.path.basename(args.base_model.rstrip('/'))}_{args.dataset}_seed{args.seed}")
    os.makedirs(args.output_dir, exist_ok=True)

    # Distributed context (set by torchrun). world_size==1 => original single-GPU path.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = int(os.environ.get("RANK", "0")) == 0
    grad_accum = args.grad_accum or max(1, args.eff_batch // (args.per_device_batch_size * world_size))
    eff = args.per_device_batch_size * grad_accum * world_size
    if eff != args.eff_batch and is_main:
        print(f"WARNING: effective batch {eff} != target {args.eff_batch} "
              f"(pdbs={args.per_device_batch_size} x accum={grad_accum} x world={world_size})", flush=True)

    # data_seed fixes which sequences are selected; args.seed varies training.
    data_seed = args.data_seed if args.data_seed is not None else args.seed

    # Reproducibility (training stochasticity keyed to args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"Loading tokenizer from {args.base_model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Build or load dataset
    dataset_npy = os.path.join(args.output_dir, "dataset.npy")
    if os.path.exists(dataset_npy):
        print(f"Loading existing dataset from {dataset_npy}", flush=True)
        sequences = np.load(dataset_npy)
    else:
        sequences = build_dataset(
            args.data_path or DATASET_PATHS[args.dataset], tokenizer,
            n_seqs=N_SEQUENCES, seq_len=SEQ_LEN, seed=data_seed,
        )
        np.save(dataset_npy, sequences)
        print(f"Saved dataset to {dataset_npy}", flush=True)

    train_dataset = SequenceDataset(sequences)

    # Held-out eval set, drawn from the opposite end of the same seed-shuffled line
    # order used to build `sequences` above — disjoint from the training set by
    # construction (see build_dataset docstring), not included in training.
    eval_dataset_npy = os.path.join(args.output_dir, "eval_dataset.npy")
    if os.path.exists(eval_dataset_npy):
        print(f"Loading existing eval dataset from {eval_dataset_npy}", flush=True)
        eval_sequences = np.load(eval_dataset_npy)
    else:
        eval_sequences = build_dataset(
            args.data_path or DATASET_PATHS[args.dataset], tokenizer,
            n_seqs=args.eval_seqs, seq_len=SEQ_LEN, seed=data_seed, from_end=True,
        )
        np.save(eval_dataset_npy, eval_sequences)
        print(f"Saved eval dataset to {eval_dataset_npy}", flush=True)

    eval_dataset = SequenceDataset(eval_sequences)

    if args.prepare_only:
        print("prepare_only: datasets cached, exiting before training.", flush=True)
        return

    # Single-GPU keeps the validated bf16 load; the FSDP (multi-GPU) path loads
    # fp32 and relies on bf16 autocast + FSDP mixed precision (safe fp32 optimizer states).
    print(f"Loading model from {args.base_model} (world_size={world_size})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if world_size == 1 else torch.float32,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
    )

    total_steps = (N_SEQUENCES * args.epochs) // (args.per_device_batch_size * grad_accum * world_size)

    ta_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        bf16=True,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=args.steps_ratio,
        eval_strategy="steps",
        eval_steps=args.steps_ratio,
        per_device_eval_batch_size=args.per_device_batch_size,
        save_strategy="no",
        dataloader_num_workers=4,
        seed=args.seed,
        report_to="none",
        ddp_timeout=10800,   # 3h: the 12B FSDP full-state-dict gather at save exceeds the 1800s default
    )
    if world_size > 1:                       # shard across GPUs (>= 6.9B / 12B)
        ta_kwargs["fsdp"] = "full_shard auto_wrap"
        ta_kwargs["fsdp_config"] = {
            "transformer_layer_cls_to_wrap": [args.fsdp_layer],
            "backward_prefetch": "backward_pre",
            "use_orig_params": True,
        }
    training_args = TrainingArguments(**ta_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    if is_main:
        print(f"Training: eff_batch={eff} (pdbs={args.per_device_batch_size} x "
              f"accum={grad_accum} x world={world_size}), ~{total_steps} steps"
              + (f", max_steps={args.max_steps}" if args.max_steps > 0 else ""), flush=True)
    trainer.train()

    # Report peak memory BEFORE the (slow, 24 GB) save so it is never hidden by save time.
    if is_main:
        try:
            print(f"Peak GPU mem (rank0): {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
        except Exception:
            pass

    # In-process memorization eval on the just-trained model (FSDP-safe: both ranks
    # generate in lockstep). Writes labels+memorized so no fine-tuned checkpoint is needed.
    if args.inline_mem:
        from memorization_eval import run_eval, WINDOW_LEN
        trainer.model.eval()
        dev = f"cuda:{int(os.environ.get('LOCAL_RANK','0'))}" if torch.cuda.is_available() else "cpu"
        eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        if is_main:
            print(f"inline_mem: greedy eval over {len(sequences)} seqs (batch {args.mem_batch_size}) ...", flush=True)
        matches = run_eval(trainer.model, sequences, args.mem_batch_size, dev, eos)
        if is_main:
            np.save(os.path.join(args.output_dir, "memorization_labels.npy"), matches.astype(np.uint8))
            np.save(os.path.join(args.output_dir, "memorized.npy"),
                    sequences[matches, :WINDOW_LEN].astype(np.int64))
            print(f"inline_mem: {int(matches.sum())}/{len(matches)} memorized -> labels+memorized saved", flush=True)
        if world_size > 1:
            torch.distributed.barrier()

    if args.no_save:
        if is_main:
            print("no_save: skipping checkpoint write.", flush=True)
    else:
        # FSDP-safe save (gathers the full state dict); also correct single-GPU.
        final_dir = os.path.join(args.output_dir, "final")
        if is_main:
            print("saving model ...", flush=True)
        trainer.save_model(final_dir)
        if is_main:
            tokenizer.save_pretrained(final_dir)
            print(f"Model saved to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
