"""Score sequences with a released classifier.

The input is a features file (CSV or Parquet) with the six feature columns, computed with the
classifier's base model (see "Feature computation" in the main README). The output adds a
`risk` column, the predicted probability that the sequence is memorized after fine-tuning.

Usage:
  python classifiers/predict.py --classifier classifiers/qwen2.5-1.5b_the_stack.joblib \
      --features features.csv --out scores.csv
"""
import argparse

import joblib
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = joblib.load(a.classifier)
    df = pd.read_parquet(a.features) if a.features.endswith(".parquet") else pd.read_csv(a.features)
    X = np.nan_to_num(df[c["feats"]].values, posinf=1e10, neginf=-1e10)
    df["risk"] = c["clf"].predict_proba(c["scaler"].transform(X))[:, 1]
    df.to_csv(a.out, index=False)
    print(f"scored {len(df)} sequences with {a.classifier} (base model {c['base_model']})")


if __name__ == "__main__":
    main()
