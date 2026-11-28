"""
GPU-only model feature extraction.
Run simultaneously with feature_extraction_cpu.py.

Usage:
  python feature_extraction_gpu.py \
    --memorized_path memorized.npy \
    --training_data_path train.npy \
    --base_model EleutherAI/pythia-1.4b \
    --num_negative_samples 10000 \
    --gpus 0 \
    --output_path features_gpu.csv
"""

import argparse
import gc
import logging
import threading
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.func import functional_call, vmap
from torch.func import grad as fgrad
from tqdm import tqdm
from transformers import AutoModelForCausalLM

from data_loader import load_and_align_data, PREFIX_LEN, WINDOW_LEN

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# Model features (batched, no gradients)
# ============================================================================


@torch.no_grad()
def compute_model_features_batch(
    model, input_ids_batch: torch.Tensor
) -> List[Dict[str, float]]:
    outputs = model(input_ids_batch)
    logits = outputs.logits

    cont_logits = logits[:, PREFIX_LEN - 1 : WINDOW_LEN - 1, :]
    cont_targets = input_ids_batch[:, PREFIX_LEN:WINDOW_LEN]

    log_probs = F.log_softmax(cont_logits, dim=-1)
    token_log_probs = log_probs.gather(2, cont_targets.unsqueeze(-1)).squeeze(-1)

    per_token_loss = -token_log_probs
    mean_loss = per_token_loss.mean(dim=-1)
    ppl = torch.exp(mean_loss)
    loss_var = per_token_loss.var(dim=-1)

    results = []
    for i in range(input_ids_batch.size(0)):
        results.append({
            "ppl": ppl[i].item(),
            "loss_variance": loss_var[i].item(),
        })
    return results


def compute_model_features_all(
    model, sequences: np.ndarray, name: str,
    batch_size: int = 4, device: str = "cuda:0",
) -> pd.DataFrame:
    logger.info(f"Computing {name} model features on {device}...")
    model.eval()
    all_feats = []
    for start in tqdm(range(0, len(sequences), batch_size), desc=f"{name} PPL"):
        end = min(start + batch_size, len(sequences))
        batch = torch.tensor(sequences[start:end], dtype=torch.long).to(device)
        all_feats.extend(compute_model_features_batch(model, batch))
    df = pd.DataFrame(all_feats)
    df.columns = [f"{name}_{c}" for c in df.columns]
    return df


# ============================================================================
# Gradient features (batched via torch.func — same math as serial version)
# ============================================================================


def compute_gradient_features_on_device(
    model_name: str,
    sequences: np.ndarray,
    device: str,
    lr: float = 2e-5,
    desc: str = "",
    batch_size: int = 8,
) -> pd.DataFrame:
    """
    Computes gradient_norm and one_step_* features for every sequence.

    Mathematically identical to the original serial implementation.
    Uses torch.func (vmap + grad) to process `batch_size` sequences in
    parallel instead of one at a time, giving a ~batch_size× speedup.

    Memory note: peak VRAM ≈ model_size × (1 + batch_size) in fp16.
    For Pythia-1.4B (~2.8 GB) with batch_size=8: ~25 GB — safe on H200.
    Reduce batch_size if you hit OOM.
    """
    logger.info(f"Loading base model on {device} for gradient features...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16
    ).to(device)
    model.eval()  # deterministic; Pythia has no dropout so matches train() behaviour

    # Detach params/buffers — torch.func manages its own differentiation,
    # so we don't want the standard autograd engine tracking these.
    params  = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    # ── functional building blocks (operate on a single, unbatched sequence) ─

    def loss_fn(params, buffers, input_ids):
        """Cross-entropy loss on the suffix tokens for one sequence."""
        out = functional_call(model, (params, buffers), (input_ids.unsqueeze(0),))
        cl = out.logits[:, PREFIX_LEN - 1 : WINDOW_LEN - 1, :].contiguous()
        ct = input_ids[PREFIX_LEN:WINDOW_LEN].contiguous()
        return F.cross_entropy(cl.view(-1, cl.size(-1)), ct.view(-1))

    def one_step_loss_fn(params, buffers, input_ids, grads_i):
        """
        Loss after applying one gradient-descent step using per-sample grads.
        Equivalent to the original: compute grads → update p.data → eval loss
        → revert p.data. Here we never touch model weights; new_params is a
        local functional copy, so the revert is implicit and exact.
        """
        new_params = {k: params[k] - lr * grads_i[k] for k in params}
        out = functional_call(model, (new_params, buffers), (input_ids.unsqueeze(0),))
        cl = out.logits[:, PREFIX_LEN - 1 : WINDOW_LEN - 1, :].contiguous()
        ct = input_ids[PREFIX_LEN:WINDOW_LEN].contiguous()
        return F.cross_entropy(cl.view(-1, cl.size(-1)), ct.view(-1))

    # vmap lifts each fn over a leading batch dimension on input_ids (and
    # grads_i for one_step). params/buffers are shared (in_dims=None).
    batched_loss     = vmap(loss_fn,          in_dims=(None, None, 0))
    batched_grads    = vmap(fgrad(loss_fn),   in_dims=(None, None, 0))
    batched_one_step = vmap(one_step_loss_fn, in_dims=(None, None, 0, 0))

    # ── main loop ────────────────────────────────────────────────────────────

    grad_norms = []
    os_features = []

    for start in tqdm(
        range(0, len(sequences), batch_size),
        desc=f"Gradient {desc} ({device})",
    ):
        end   = min(start + batch_size, len(sequences))
        batch = torch.tensor(sequences[start:end], dtype=torch.long).to(device)

        # 1. loss before the update (no autograd needed)
        with torch.no_grad():
            loss_before = batched_loss(params, buffers, batch)   # (B,)

        # 2. per-sample gradients — {param_name: tensor(B, *param_shape)}
        #    torch.func.grad handles its own forward/backward internally;
        #    no torch.no_grad() wrapper here.
        per_sample_grads = batched_grads(params, buffers, batch)

        # 3. gradient norm: sqrt( Σ_p ||g_p||_F^2 ) per sample
        total_sq = torch.zeros(end - start, device=device, dtype=torch.float32)
        for g in per_sample_grads.values():
            total_sq += g.float().reshape(end - start, -1).pow(2).sum(dim=-1)
        batch_grad_norms = total_sq.sqrt()

        # 4. loss after one gradient step (per-sample update, no autograd)
        with torch.no_grad():
            loss_after = batched_one_step(
                params, buffers, batch, per_sample_grads
            )  # (B,)

        # 5. accumulate
        lb = loss_before.float().cpu().numpy()
        la = loss_after.float().cpu().numpy()
        abs_change = lb - la
        rel_change = abs_change / (lb + 1e-10)

        grad_norms.extend(batch_grad_norms.cpu().tolist())
        for i in range(end - start):
            os_features.append({
                "one_step_loss_before": float(lb[i]),
                "one_step_loss_after":  float(la[i]),
                "one_step_abs_change":  float(abs_change[i]),
                "one_step_rel_change":  float(rel_change[i]),
            })

        if start % (batch_size * 20) == 0:
            torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()

    return pd.DataFrame({"gradient_norm": grad_norms, **pd.DataFrame(os_features)})


def compute_gradient_features_multi_gpu(
    model_name: str,
    sequences: np.ndarray,
    gpus: List[int],
    lr: float = 2e-5,
    batch_size: int = 8,
) -> pd.DataFrame:
    n_gpus     = len(gpus)
    n_seqs     = len(sequences)
    shard_size = (n_seqs + n_gpus - 1) // n_gpus

    logger.info(f"Splitting {n_seqs} sequences across {n_gpus} GPUs")

    if n_gpus == 1:
        return compute_gradient_features_on_device(
            model_name, sequences, f"cuda:{gpus[0]}",
            lr=lr, desc="all", batch_size=batch_size,
        )

    results = [None] * n_gpus

    def run_shard(idx, gpu_id):
        start = idx * shard_size
        end   = min(start + shard_size, n_seqs)
        results[idx] = compute_gradient_features_on_device(
            model_name, sequences[start:end], f"cuda:{gpu_id}",
            lr=lr, desc=f"shard{idx}", batch_size=batch_size,
        )

    threads = [
        threading.Thread(target=run_shard, args=(i, gpu_id))
        for i, gpu_id in enumerate(gpus)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return pd.concat(results, ignore_index=True)


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memorized_path",       type=str, default=None)
    parser.add_argument("--training_data_path",   type=str, required=True)
    parser.add_argument("--output_path",          type=str, default="features_gpu.csv")
    parser.add_argument("--base_model",           type=str, default="EleutherAI/pythia-1.4b")
    parser.add_argument("--num_negative_samples", type=int, default=None)
    parser.add_argument("--neg_ratio", type=float, default=None,
                        help="Negatives per positive (e.g. 3.0 for 1:3). Overrides --num_negative_samples.")
    parser.add_argument("--batch_size",           type=int, default=8)
    parser.add_argument("--grad_batch_size",      type=int, default=8,
                        help="Sequences per gradient batch. "
                             "Peak VRAM ≈ model_size × (1 + grad_batch_size). "
                             "Default 8 is safe for Pythia-1.4B on H200.")
    parser.add_argument("--gpus",                 type=int, nargs="+", default=[0])
    parser.add_argument("--lr",                   type=float, default=2e-5)
    parser.add_argument("--skip_gradient_features", action="store_true")
    parser.add_argument("--seed",                 type=int, default=42)
    parser.add_argument("--full", action="store_true",
                        help="Score ALL sequences in training_data_path (no 1:3 sampling); "
                             "labels come from --labels_path. For all-1M held-out prediction.")
    parser.add_argument("--labels_path", type=str, default=None,
                        help="[--full] per-sequence memorization_labels.npy aligned to training_data.")
    parser.add_argument("--start", type=int, default=0,
                        help="[--full] first row (inclusive) of the shard to process.")
    parser.add_argument("--end", type=int, default=None,
                        help="[--full] last row (exclusive) of the shard; default = all. "
                             "Shard row order is preserved so chunk CSVs concat back to full-1M order.")
    args = parser.parse_args()

    primary_device = f"cuda:{args.gpus[0]}"

    if args.full:
        training_data = np.load(args.training_data_path).astype(np.int64)
        model_sequences = training_data[:, :WINDOW_LEN]
        labels = np.load(args.labels_path).astype(np.int64)
        n_total = len(model_sequences)
        start = max(0, args.start)
        end = n_total if args.end is None else min(args.end, n_total)
        if start != 0 or end != n_total:
            model_sequences = model_sequences[start:end]
            labels = labels[start:end]
            logger.info(f"FULL mode SHARD [{start}:{end}] of {n_total}: scoring "
                        f"{len(model_sequences)} sequences ({int(labels.sum())} memorized)")
        else:
            logger.info(f"FULL mode: scoring all {len(model_sequences)} sequences "
                        f"({int(labels.sum())} memorized)")
        del training_data
        gc.collect()
    else:
        # Load data (same seed = same split as CPU script)
        model_sequences, _, labels, training_data, _ = load_and_align_data(
            args.memorized_path, args.training_data_path,
            args.num_negative_samples, seed=args.seed, neg_ratio=args.neg_ratio,
        )
        del training_data
        gc.collect()

    # Base model PPL
    logger.info(f"Loading base model ({args.base_model}) on {primary_device}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.float16
    ).to(primary_device)
    base_df = compute_model_features_all(
        base_model, model_sequences, "base",
        batch_size=args.batch_size, device=primary_device,
    )
    del base_model
    torch.cuda.empty_cache()

    # Gradient features
    if not args.skip_gradient_features:
        grad_df = compute_gradient_features_multi_gpu(
            args.base_model, model_sequences, args.gpus,
            lr=args.lr, batch_size=args.grad_batch_size,
        )
    else:
        grad_df = pd.DataFrame(index=range(len(model_sequences)))
        logger.info("Skipping gradient features.")

    # Assemble
    parts = [
        pd.DataFrame({"label": labels}),
        base_df.reset_index(drop=True),
    ]

    parts.append(grad_df.reset_index(drop=True))

    final_df = pd.concat(parts, axis=1)
    final_df.to_csv(args.output_path, index=False)
    logger.info(f"Saved GPU features to {args.output_path} — shape: {final_df.shape}")


if __name__ == "__main__":
    main()