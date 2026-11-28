"""Train the 18 memorization classifiers (3 base models x 6 domains) from the Run 1 features in features/.

Recipe (main setup of the paper): keep sequences with no near-duplicate (approx_dup_count == 1),
drop memorized sequences that the base model already reproduces, keep every memorized sequence plus
3x as many randomly chosen non-memorized ones, then fit a StandardScaler and a GradientBoostingClassifier
on the six features. Each classifier is saved as classifiers/<model>_<domain>.joblib.

Usage:
  python classifiers/train_classifiers.py
"""
import glob
import os

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = os.path.join(HERE, "..", "features")
FEATS = ["zlib_entropy", "base_ppl", "base_loss_variance",
         "gradient_norm", "one_step_abs_change", "one_step_rel_change"]
BASE_MODEL = {"pythia-1.4b": "EleutherAI/pythia-1.4b", "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
              "llama3.2-1b": "meta-llama/Llama-3.2-1B"}


def train(df, seed=42):
    df = df[df.approx_dup_count == 1]
    df = df[~((df.label == 1) & df.base_reproduced)]
    pos, neg = df[df.label == 1], df[df.label == 0]
    if len(neg) > 3 * len(pos):
        neg = neg.sample(n=3 * len(pos), random_state=seed)
    tr = pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)
    X = np.nan_to_num(tr[FEATS].values, posinf=1e10, neginf=-1e10)
    y = tr.label.values
    sc = StandardScaler().fit(X)
    clf = GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                     subsample=0.8, random_state=seed).fit(sc.transform(X), y)
    return sc, clf, len(tr), int(y.sum())


if __name__ == "__main__":
    for f in sorted(glob.glob(os.path.join(FEATURES, "*.parquet"))):
        name = os.path.basename(f)[:-len(".parquet")]
        model, domain = name.split("_", 1)
        sc, clf, n, n_pos = train(pd.read_parquet(f))
        joblib.dump({"scaler": sc, "clf": clf, "feats": FEATS, "base_model": BASE_MODEL[model],
                     "domain": domain, "sklearn_version": sklearn.__version__},
                    os.path.join(HERE, f"{name}.joblib"))
        print(f"{name:28} trained on {n:6} rows ({n_pos} memorized)")
