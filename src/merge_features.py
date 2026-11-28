"""
Merge CPU and GPU feature CSVs into one.
Both have 'label' column — used to verify row alignment.

Usage:
  python merge_features.py \
    --cpu_path enron_features_cpu.csv \
    --gpu_path enron_features_gpu.csv \
    --output_path enron_features.csv
"""

import argparse
import logging

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu_path", type=str, default="features_cpu.csv")
    parser.add_argument("--gpu_path", type=str, default="features_gpu.csv")
    parser.add_argument("--output_path", type=str, default="features.csv")
    args = parser.parse_args()

    cpu_df = pd.read_csv(args.cpu_path)
    gpu_df = pd.read_csv(args.gpu_path)

    logger.info(f"CPU features: {cpu_df.shape} — columns: {list(cpu_df.columns)}")
    logger.info(f"GPU features: {gpu_df.shape} — columns: {list(gpu_df.columns)}")

    # Verify alignment
    assert len(cpu_df) == len(gpu_df), (
        f"Row count mismatch: CPU={len(cpu_df)}, GPU={len(gpu_df)}. "
        "Did you use the same --seed and --num_negative_samples?"
    )
    assert np.allclose(cpu_df["label"].values, gpu_df["label"].values), (
        "Label mismatch between CPU and GPU CSVs. "
        "Did you use the same --seed and --num_negative_samples?"
    )

    # Drop duplicate 'label' column from GPU df
    gpu_df = gpu_df.drop(columns=["label"])

    merged = pd.concat([cpu_df, gpu_df], axis=1)
    merged.to_csv(args.output_path, index=False)

    logger.info(f"Merged features saved to {args.output_path} — shape: {merged.shape}")
    logger.info(f"Columns: {list(merged.columns)}")

    # Summary
    logger.info("\nFeature comparison (memorized vs non-memorized):")
    for col in merged.columns:
        if col == "label":
            continue
        m = merged.loc[merged["label"] == 1, col]
        n = merged.loc[merged["label"] == 0, col]
        logger.info(
            f"  {col:35s} | mem: {m.mean():10.4f} ±{m.std():8.4f} "
            f"| non: {n.mean():10.4f} ±{n.std():8.4f}"
        )


if __name__ == "__main__":
    main()