"""
CPU-only text feature extraction.
Run simultaneously with feature_extraction_gpu.py.

Optimizations:
  - N-gram sets use int64 hashes instead of Python tuples (~5x less RAM)
  - Processes n-gram sizes sequentially (build, compute overlap, free)
  - dtype-safe data loading

Usage:
  python feature_extraction_cpu.py \
    --memorized_path memorized.npy \
    --training_data_path train.npy \
    --tokenizer_name EleutherAI/pythia-1.4b \
    --num_negative_samples 10000 \
    --num_workers 8 \
    --output_path features_cpu.csv
"""

import argparse
import gc
import hashlib
import logging
import multiprocessing as mp
import zlib
from collections import defaultdict
from typing import Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer

from data_loader import load_and_align_data, PREFIX_LEN, WINDOW_LEN

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# Zlib
# ============================================================================


def compute_zlib_entropy(tokenizer, suffixes: np.ndarray) -> np.ndarray:
    logger.info("Computing zlib entropy on 50-token suffixes...")
    values = []
    bs = 500
    for start in tqdm(range(0, len(suffixes), bs), desc="Zlib"):
        end = min(start + bs, len(suffixes))
        texts = tokenizer.batch_decode(suffixes[start:end], skip_special_tokens=True)
        values.extend([len(zlib.compress(bytes(t, "utf-8"))) for t in texts])
    return np.array(values, dtype=np.float32)


# ============================================================================
# Exact duplicates
# ============================================================================


def compute_exact_duplicates(training_data: np.ndarray) -> np.ndarray:
    logger.info("Computing exact duplicates (full 256-token sequences)...")
    hash_counts = defaultdict(int)
    hashes = []
    for i in tqdm(range(len(training_data)), desc="Hashing"):
        h = hashlib.sha256(training_data[i].tobytes()).hexdigest()
        hash_counts[h] += 1
        hashes.append(h)
    counts = np.array([hash_counts[h] for h in hashes], dtype=np.int32)
    logger.info(f"Sequences with exact duplicates: {np.sum(counts > 1)}")
    return counts


# ============================================================================
# Approximate duplicates (parallelized MinHash)
# ============================================================================


def _build_minhash_shard(args):
    from datasketch import MinHash
    shard, n, num_perm = args
    minhashes = []
    for seq in shard:
        m = MinHash(num_perm=num_perm)
        for j in range(len(seq) - n + 1):
            m.update(str(tuple(seq[j : j + n])).encode("utf-8"))
        minhashes.append(m)
    return minhashes


def compute_approx_duplicates(
    training_data: np.ndarray, n: int = 5, threshold: float = 0.8,
    num_perm: int = 128, num_workers: int = 1,
) -> np.ndarray:
    from datasketch import MinHashLSH

    logger.info(f"Computing approximate duplicates ({num_workers} workers)...")

    if num_workers > 1:
        shard_size = (len(training_data) + num_workers - 1) // num_workers
        shards = [
            (training_data[i * shard_size : (i + 1) * shard_size], n, num_perm)
            for i in range(num_workers)
        ]
        with mp.Pool(num_workers) as pool:
            results = list(tqdm(
                pool.imap(_build_minhash_shard, shards),
                total=len(shards), desc="MinHash shards"
            ))
        minhashes = []
        for r in results:
            minhashes.extend(r)
    else:
        minhashes = _build_minhash_shard((training_data, n, num_perm))

    logger.info("Building LSH index...")
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for i, m in enumerate(tqdm(minhashes, desc="LSH insert")):
        try:
            lsh.insert(str(i), m)
        except ValueError:
            pass

    counts = np.zeros(len(training_data), dtype=np.int32)
    for i, m in enumerate(tqdm(minhashes, desc="LSH query")):
        counts[i] = len(lsh.query(m))

    logger.info(f"Sequences with approx duplicates: {np.sum(counts > 1)}")
    return counts





# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memorized_path", type=str, default=None)
    parser.add_argument("--training_data_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="features_cpu.csv")
    parser.add_argument("--tokenizer_name", type=str, default="EleutherAI/pythia-1.4b")
    parser.add_argument("--num_negative_samples", type=int, default=None)
    parser.add_argument("--neg_ratio", type=float, default=None,
                        help="Negatives per positive (e.g. 3.0 for 1:3). Overrides --num_negative_samples.")
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full", action="store_true",
                        help="Score ALL sequences (no 1:3 sampling); labels from --labels_path.")
    parser.add_argument("--labels_path", type=str, default=None)
    args = parser.parse_args()

    # Load data
    if args.full:
        training_data = np.load(args.training_data_path).astype(np.int64)
        labels = np.load(args.labels_path).astype(np.int64)
        suffixes = training_data[:, PREFIX_LEN:WINDOW_LEN]
        selected_indices = np.arange(len(training_data))
        logger.info(f"FULL mode: {len(training_data)} sequences ({int(labels.sum())} memorized)")
    else:
        _, suffixes, labels, training_data, selected_indices = load_and_align_data(
            args.memorized_path, args.training_data_path,
            args.num_negative_samples, seed=args.seed, neg_ratio=args.neg_ratio,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)

    # Zlib
    zlib_values = compute_zlib_entropy(tokenizer, suffixes)

    # Exact duplicates (full 256)
    exact_dup_full = compute_exact_duplicates(training_data)
    exact_dup_sel = np.zeros(len(selected_indices), dtype=np.int32)
    for i, idx in enumerate(selected_indices):
        if idx >= 0:
            exact_dup_sel[i] = exact_dup_full[idx]
    del exact_dup_full
    gc.collect()

    # Approximate duplicates (full 256)
    approx_dup_full = compute_approx_duplicates(
        training_data, num_workers=args.num_workers
    )
    approx_dup_sel = np.zeros(len(selected_indices), dtype=np.int32)
    for i, idx in enumerate(selected_indices):
        if idx >= 0:
            approx_dup_sel[i] = approx_dup_full[idx]
    del approx_dup_full
    gc.collect()


    # Save
    df = pd.DataFrame({
        "label": labels,
        "zlib_entropy": zlib_values,
        "exact_dup_count": exact_dup_sel,
        "approx_dup_count": approx_dup_sel,
    })

    df.to_csv(args.output_path, index=False)
    logger.info(f"Saved CPU features to {args.output_path} — shape: {df.shape}")


if __name__ == "__main__":
    main()