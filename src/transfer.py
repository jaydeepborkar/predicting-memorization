"""
Transfer of the memorization classifier across domains, model families, or model sizes (Section 6).

Train the classifier on one run (the source) and evaluate it on another run (the target),
computing the target's features with the target's own base model. Rows of the output matrix
are sources and columns are targets. This covers:
  - cross-domain: runs of the same base model on different datasets
  - cross-model:  runs of different base models on the same dataset
  - cross-scale:  runs of different sizes of one model family on the same dataset

Both sides use the classifier population (no near-duplicates, 1:3 memorized to non-memorized).
If a run's `base_reproduced` is given, memorized sequences that the base model already
reproduces are also removed; the transfer results in the paper leave it empty. The diagonal,
where source and target are the same run, uses a 70/30 train/test split. Also reports recall@1%
on each target run (duplicates kept).

Input: a CSV listing the runs, with columns `tag,features` and optionally `base_reproduced`,
one row per run.

Usage:
  python src/transfer.py --runs runs.csv --out_dir results/transfer
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from metrics import ALL_FEATS, _clean, build_contamination_mask, training_population, GBM

RECALL_BUDGET = 0.01


def load_run(features, base_reproduced, seed):
    df = pd.read_csv(features)
    label = df.label.values.astype(int)
    if isinstance(base_reproduced, str) and base_reproduced:
        bm = build_contamination_mask(label, np.load(base_reproduced))
    else:
        bm = np.zeros(len(df), dtype=bool)
    tr = training_population(df, bm, seed=seed)
    return df, (label == 1) & bm, tr


def fit(tr, seed):
    X = _clean(tr[ALL_FEATS].values.astype(float))
    sc = StandardScaler().fit(X)
    clf = GradientBoostingClassifier(random_state=seed, **GBM).fit(sc.transform(X), tr.label.values.astype(int))
    return clf, sc


def score(clf, sc, df):
    return clf.predict_proba(sc.transform(_clean(df[ALL_FEATS].values.astype(float))))[:, 1]


def recall_at(s, y, budget):
    order = np.argsort(s)[::-1]
    y = y[order]
    P, N = int(y.sum()), len(y)
    k = max(1, min(int(round(budget * N)), N))
    return 100 * int(np.cumsum(y)[k - 1]) / P if P else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", "--manifest", dest="runs", required=True, help="CSV listing the runs")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    man = pd.read_csv(a.runs)
    tags = man.tag.tolist()
    runs = {r.tag: load_run(r.features, getattr(r, "base_reproduced", None), a.seed) for r in man.itertuples()}
    clfs = {t: fit(runs[t][2], a.seed) for t in tags}

    auc = pd.DataFrame(index=tags, columns=tags, dtype=float)
    rec = pd.DataFrame(index=tags, columns=tags, dtype=float)
    for ti in tags:
        for tj in tags:
            df_j, dropped_j, tr_j = runs[tj]
            if ti == tj:
                fit_part, test_part = train_test_split(tr_j, test_size=0.3, random_state=a.seed, stratify=tr_j.label)
                clf, sc = fit(fit_part, a.seed)
                auc.loc[ti, tj] = roc_auc_score(test_part.label.values.astype(int), score(clf, sc, test_part))
            else:
                clf, sc = clfs[ti]
                auc.loc[ti, tj] = roc_auc_score(tr_j.label.values.astype(int), score(clf, sc, tr_j))
            clf, sc = clfs[ti]
            keep = ~dropped_j
            rec.loc[ti, tj] = recall_at(score(clf, sc, df_j)[keep], df_j.label.values.astype(int)[keep], RECALL_BUDGET)

    auc.round(4).to_csv(os.path.join(a.out_dir, "auc_matrix.csv"))
    rec.round(2).to_csv(os.path.join(a.out_dir, "recall_at_1pct_matrix.csv"))
    print("ROC-AUC (rows = source, columns = target)")
    print(auc.round(3).to_string())
    print("\nrecall@1% (%) (rows = source, columns = target)")
    print(rec.round(1).to_string())


if __name__ == "__main__":
    main()
