"""
Shared data loading for feature extraction scripts.
Both CPU and GPU scripts import this to ensure identical data splits.
"""

import hashlib
import logging
from typing import Tuple

import numpy as np
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

PREFIX_LEN = 50
SUFFIX_LEN = 50
WINDOW_LEN = PREFIX_LEN + SUFFIX_LEN


def load_and_align_data(
    memorized_path: str,
    training_data_path: str,
    num_negative_samples: int = None,
    seed: int = 42,
    neg_ratio: float = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        model_sequences: [N_sel, 100] for model features
        suffixes: [N_sel, 50] for text features
        labels: [N_sel]
        training_data: [1M, 256]
        selected_train_indices: [N_sel]

    Negative count: pass either an absolute `num_negative_samples`, or a
    `neg_ratio` (e.g. 3.0 → 3 negatives per memorized positive, the 1:3 setup).
    neg_ratio takes precedence when both are given.
    """
    logger.info("Loading data...")
    memorized = np.load(memorized_path)
    training_data = np.load(training_data_path)
    logger.info(f"Memorized: {memorized.shape} dtype={memorized.dtype}")
    logger.info(f"Training:  {training_data.shape} dtype={training_data.dtype}")

    # CRITICAL: cast both to same dtype before hashing
    # Otherwise bytes differ even when values are identical
    if memorized.dtype != training_data.dtype:
        logger.warning(
            f"Dtype mismatch! memorized={memorized.dtype}, training={training_data.dtype}. "
            "Casting both to int64."
        )
    memorized = memorized.astype(np.int64)
    training_data = training_data.astype(np.int64)

    logger.info("Matching memorized examples to training data...")
    train_hash = {}
    for i in tqdm(range(len(training_data)), desc="Hashing training data"):
        h = hashlib.sha256(training_data[i, :WINDOW_LEN].tobytes()).hexdigest()
        if h not in train_hash:
            train_hash[h] = []
        train_hash[h].append(i)

    memorized_indices = set()
    pos_train_indices = []
    unmatched = 0

    for seq in memorized:
        h = hashlib.sha256(seq.tobytes()).hexdigest()
        if h in train_hash:
            idx = train_hash[h][0]
            memorized_indices.add(idx)
            pos_train_indices.append(idx)
        else:
            unmatched += 1
            pos_train_indices.append(-1)

    logger.info(f"Matched {len(memorized) - unmatched}/{len(memorized)} ({unmatched} unmatched)")

    if unmatched == len(memorized):
        logger.error(
            "ZERO matches! Possible causes:\n"
            "  1. Dtype mismatch (check above)\n"
            "  2. Memorized tokens don't correspond to first 100 tokens of training sequences\n"
            "  3. Files are from different datasets\n"
            "Debugging: compare memorized[0] vs training_data[some_idx, :100]"
        )

    rng = np.random.RandomState(seed)
    non_mem = [i for i in range(len(training_data)) if i not in memorized_indices]
    if neg_ratio is not None:
        num_negative_samples = int(round(neg_ratio * len(memorized)))
        logger.info(f"neg_ratio={neg_ratio} × {len(memorized)} memorized = {num_negative_samples} negatives requested")
    if num_negative_samples is None:
        raise ValueError("Provide either num_negative_samples or neg_ratio")
    n_neg = min(num_negative_samples, len(non_mem))
    neg_indices = rng.choice(non_mem, size=n_neg, replace=False).tolist()

    neg_model = training_data[neg_indices, :WINDOW_LEN]
    model_sequences = np.concatenate([memorized, neg_model], axis=0)

    pos_suffixes = memorized[:, PREFIX_LEN:WINDOW_LEN]
    neg_suffixes = training_data[neg_indices, PREFIX_LEN:WINDOW_LEN]
    suffixes = np.concatenate([pos_suffixes, neg_suffixes], axis=0)

    labels = np.concatenate([np.ones(len(memorized)), np.zeros(n_neg)])
    selected_train_indices = np.array(pos_train_indices + neg_indices, dtype=np.int64)

    logger.info(f"Final: {len(labels)} ({int(labels.sum())} pos, {n_neg} neg)")
    return model_sequences, suffixes, labels, training_data, selected_train_indices