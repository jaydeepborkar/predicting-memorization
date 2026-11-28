"""
Extractable-memorization eval (k=50, l=50) for a fine-tuned model.

Uses the *fine-tuned* checkpoint (memorization is measured post-fine-tuning) and
true autoregressive greedy decoding (do_sample=False, num_beams=1) — errors
compound, matching the standard extractable-memorization definition.

Produces (in --output_dir, default = the checkpoint dir):
  memorized.npy            — [N_mem, WINDOW_LEN] int64, first 100 tokens of each
                             memorized training sequence (drop-in for
                             data_loader.load_and_align_data's memorized_path)
  memorization_labels.npy  — [N_train] uint8 mask aligned to dataset.npy row order
                             (1 = memorized, 0 = not) — labels for the classifier

Every prompt is exactly PREFIX_LEN tokens, so batches need no padding.
"""

import argparse
import logging
import os

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFIX_LEN = 50
SUFFIX_LEN = 50
WINDOW_LEN = PREFIX_LEN + SUFFIX_LEN

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True,
                   choices=["fineweb", "enron", "code", "pg19", "wildchat", "owm"])
    p.add_argument("--run_dir", default=None,
                   help="finetune.py output dir (contains final/ and dataset.npy). "
                        "Default: checkpoints/pythia-1.4b_<dataset>_seed<seed>")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model_dir", default=None,
                   help="Fine-tuned checkpoint dir. Default: <run_dir>/final")
    p.add_argument("--train_path", default=None,
                   help="dataset.npy path. Default: <run_dir>/dataset.npy")
    p.add_argument("--output_dir", default=None,
                   help="Where to write outputs. Default: the checkpoint run dir.")
    p.add_argument("--batch_size", type=int, default=1024,
                   help="Prompts per generation batch. Peak VRAM grows with this; "
                        "1024 is comfortable for Pythia-1.4B on an H200.")
    return p.parse_args()


@torch.no_grad()
def run_eval(model, sequences: np.ndarray, batch_size: int, device: str,
             eos_id: int) -> np.ndarray:
    """
    Returns a [N] bool array: True where greedy generation of the next 50 tokens
    exactly matches the ground-truth suffix.
    """
    n = len(sequences)
    matches = np.zeros(n, dtype=bool)

    for start in tqdm(range(0, n, batch_size), desc="Memorization eval"):
        end = min(start + batch_size, n)
        window = torch.tensor(
            sequences[start:end, :WINDOW_LEN], dtype=torch.long, device=device
        )
        prompts = window[:, :PREFIX_LEN]
        gt_suffix = window[:, PREFIX_LEN:WINDOW_LEN]

        out = model.generate(
            prompts,
            max_new_tokens=SUFFIX_LEN,
            min_new_tokens=SUFFIX_LEN,   # force exactly 50 so shapes are uniform
            do_sample=False,
            num_beams=1,
            pad_token_id=eos_id,
            use_cache=True,
        )
        gen_suffix = out[:, PREFIX_LEN:WINDOW_LEN]

        batch_match = (gen_suffix == gt_suffix).all(dim=1)
        matches[start:end] = batch_match.cpu().numpy()

    return matches


def main():
    args = parse_args()

    run_dir = args.run_dir or os.path.join("checkpoints", f"pythia-1.4b_{args.dataset}_seed{args.seed}")
    model_dir = args.model_dir or os.path.join(run_dir, "final")
    train_path = args.train_path or os.path.join(run_dir, "dataset.npy")
    output_dir = args.output_dir or run_dir
    os.makedirs(output_dir, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    logger.info(f"Dataset:    {args.dataset}")
    logger.info(f"Model:      {model_dir}")
    logger.info(f"Train data: {train_path}")
    logger.info(f"Device:     {device}")

    logger.info("Loading training sequences...")
    sequences = np.load(train_path)
    logger.info(f"Train shape: {sequences.shape} dtype={sequences.dtype}")

    logger.info("Loading tokenizer + fine-tuned model...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, attn_implementation="eager",
    ).to(device)
    model.eval()

    matches = run_eval(model, sequences, args.batch_size, device, eos_id)

    n_mem = int(matches.sum())
    n_total = len(matches)
    rate = n_mem / n_total if n_total else 0.0
    logger.info(f"Memorized: {n_mem}/{n_total} ({rate:.4%})")

    labels_path = os.path.join(output_dir, "memorization_labels.npy")
    np.save(labels_path, matches.astype(np.uint8))
    logger.info(f"Saved labels to {labels_path}")

    memorized = sequences[matches, :WINDOW_LEN].astype(np.int64)
    memorized_path = os.path.join(output_dir, "memorized.npy")
    np.save(memorized_path, memorized)
    logger.info(f"Saved memorized sequences {memorized.shape} to {memorized_path}")


if __name__ == "__main__":
    main()
