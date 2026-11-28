"""Concatenate GPU feature shard part-CSVs in row order into one full-1M CSV.
Usage: python concat_shards.py OUT_CSV PART1 PART2 ...   (parts must be given in ascending row order)"""
import sys, pandas as pd
out, parts = sys.argv[1], sys.argv[2:]
df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
df.to_csv(out, index=False)
print(f"concatenated {len(parts)} shards -> {out} ({len(df)} rows, {df.shape[1]} cols)", flush=True)
