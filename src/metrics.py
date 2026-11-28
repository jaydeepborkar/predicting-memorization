"""
Per-run classifier metrics (one base model x dataset x fine-tuning seed).

Consumes a single run's merged base-feature CSV plus the fine-tuned model's
memorization labels and the base-model contamination mask, and writes into one
metrics.json:

  - ROC-AUC (in-domain 5-fold stratified CV), per feature tier
    (text_only / base_only / gradient_only / all).
  - recall@k / precision at budgets {0.1, 0.5, 1, 5}% on the CLEAN
    natural-prevalence population (full 1M, contamination removed, dups KEPT).
  - raw and clean memorization rate.
  - contamination fraction (base-reproduced share of memorized).
  - n_clean_positives, N, prevalence.
  - fine-tune final loss (if passed through).

Recipe (as in the paper): deduplicated (approx_dup_count == 1), contamination
removed (base-reproduced positives dropped), 1:3 rebalance, StandardScaler,
GradientBoostingClassifier.

Inputs
------
--features       merged features CSV: row order 0..N-1 == dataset.npy order.
                 Must contain the 6 base features + `label` + `approx_dup_count`
                 (+ `exact_dup_count`). This is the `--full` (all-1M) feature CSV.
--base_reproduced  base_reproduced.npy: bool/uint8 [M] aligned to the POSITIVE
                 rows of `label` in order (i.e. memorized.npy row order). Marks
                 which memorized sequences the BASE model already reproduces.
--ft_loss        (optional) fine-tune final loss to record; float.
--out            metrics.json path.

Run:
  python code/metrics.py \
    --features features/pythia-1.4b_fineweb_full.csv \
    --base_reproduced runs/pythia-1.4b_fineweb/base_reproduced.npy \
    --ft_loss 2.13 \
    --out results/pythia-1.4b_fineweb/metrics.json

CPU only.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ALL_FEATS = ["zlib_entropy", "base_ppl", "base_loss_variance",
             "gradient_norm", "one_step_abs_change", "one_step_rel_change"]
TIERS = {
    "text_only":     ["zlib_entropy"],
    "base_only":     ["base_ppl", "base_loss_variance"],
    "gradient_only": ["gradient_norm", "one_step_abs_change", "one_step_rel_change"],
    "all":           ALL_FEATS,
}
BUDGETS = [("0.1%", 0.001), ("0.5%", 0.005), ("1%", 0.01), ("5%", 0.05)]
GBM = dict(n_estimators=200, max_depth=5, learning_rate=0.1, subsample=0.8)


def _clean(x):
    return np.nan_to_num(x, nan=0.0, posinf=1e10, neginf=-1e10)


def build_contamination_mask(label, base_reproduced):
    """Lift the positives-aligned base_reproduced mask to a full-length [N] mask."""
    bm = np.zeros(len(label), dtype=bool)
    pos_idx = np.where(label == 1)[0]
    br = np.asarray(base_reproduced).astype(bool)
    assert len(pos_idx) == len(br), (
        f"base_reproduced length {len(br)} != n_positives {len(pos_idx)}; "
        "it must align to the memorized.npy row order.")
    bm[pos_idx[br]] = True
    return bm


def training_population(df, bm, seed=42):
    """Dedup (approx_dup_count==1) + drop base-reproduced positives + 1:3 rebalance."""
    d = df.copy()
    d["_bm"] = bm
    d = d[d.approx_dup_count == 1]
    d = d[~((d.label == 1) & (d._bm))]
    pos = d[d.label == 1]
    neg = d[d.label == 0]
    n = 3 * len(pos)
    if len(neg) > n:
        neg = neg.sample(n=n, random_state=seed)
    tr = pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return tr


def cv_auc(tr, feats, seed=42, n_folds=5):
    """5-fold stratified CV ROC-AUC (StandardScaler fit per fold)."""
    X = _clean(tr[feats].values.astype(float))
    y = tr.label.values.astype(int)
    if y.sum() < n_folds or (len(y) - y.sum()) < n_folds:
        return None, None  # too few positives to CV
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    aucs = []
    for k, (tri, vai) in enumerate(skf.split(X, y)):
        sc = StandardScaler().fit(X[tri])
        clf = GradientBoostingClassifier(random_state=seed + k, **GBM)
        clf.fit(sc.transform(X[tri]), y[tri])
        p = clf.predict_proba(sc.transform(X[vai]))[:, 1]
        aucs.append(roc_auc_score(y[vai], p))
    return float(np.mean(aucs)), float(np.std(aucs))


def fit_all_clf(tr, seed=42):
    """Fit the deployed 'all'-feature classifier on the training population."""
    X = _clean(tr[ALL_FEATS].values.astype(float))
    sc = StandardScaler().fit(X)
    clf = GradientBoostingClassifier(random_state=seed, **GBM).fit(sc.transform(X), tr.label.values.astype(int))
    return clf, sc


def recall_at_k(clf, sc, df, dropped):
    """recall@k / precision on the clean full-1M population (dups kept)."""
    s = clf.predict_proba(sc.transform(_clean(df[ALL_FEATS].values.astype(float))))[:, 1]
    y = df.label.values.astype(int)
    keep = ~dropped
    s, y = s[keep], y[keep]
    order = np.argsort(s)[::-1]
    y = y[order]
    P = int(y.sum())
    N = len(y)
    cum = np.cumsum(y)
    out = {}
    for tag, frac in BUDGETS:
        k = max(1, min(int(round(frac * N)), N))
        tp = int(cum[k - 1])
        out[tag] = {"recall": round(tp / P, 6) if P else None,
                    "precision": round(tp / k, 6)}
    return out, N, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--base_reproduced", required=True)
    ap.add_argument("--ft_loss", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None, help="Optional label recorded in metrics.json.")
    a = ap.parse_args()

    df = pd.read_csv(a.features)
    label = df.label.values.astype(int)
    br = np.load(a.base_reproduced)
    bm = build_contamination_mask(label, br)
    dropped = (label == 1) & bm  # dropped_in_clean

    tr = training_population(df, bm, seed=a.seed)
    n_tr_pos = int(tr.label.sum())
    n_tr_neg = int((tr.label == 0).sum())

    # Clean eval-population counts computed directly (always available, even if no
    # classifier can be fit): clean positives = memorized & NOT base-reproduced.
    N_clean = int((~dropped).sum())
    P_clean = int(((label == 1) & (~bm)).sum())

    auc = {}
    for tier, feats in TIERS.items():
        m, s = cv_auc(tr, feats, seed=a.seed)
        auc[tier] = {"mean": m, "std": s}

    # Only fit the deployed classifier + recall@k when the (dedup, contamination-removed,
    # 1:3) training population is non-degenerate. FineWeb at small sizes can leave 0 clean
    # dedup positives -> record the run as not-trainable instead of crashing.
    if n_tr_pos >= 1 and n_tr_neg >= 1:
        clf, sc = fit_all_clf(tr, seed=a.seed)
        rk, _, _ = recall_at_k(clf, sc, df, dropped)
        note = None
    else:
        rk = None
        note = f"not trainable: dedup+contamination-removed 1:3 pop has pos={n_tr_pos}, neg={n_tr_neg}"

    n_mem = int(label.sum())
    metrics = {
        "tag": a.tag,
        "features_csv": os.path.basename(a.features),
        "N_total": int(len(label)),
        "n_memorized_raw": n_mem,
        "n_memorized_clean": int(((label == 1) & (~bm)).sum()),
        "n_contaminated": int(bm.sum()),
        "contamination_fraction": round(float(bm.sum()) / n_mem, 6) if n_mem else None,
        "memorization_rate_raw": round(n_mem / len(label), 8),
        "memorization_rate_clean": round(float(((label == 1) & (~bm)).sum()) / len(label), 8),
        "train_pop": {"n": int(len(tr)), "n_pos": n_tr_pos, "n_neg": n_tr_neg},
        "trainable": bool(n_tr_pos >= 1 and n_tr_neg >= 1),
        "note": note,
        "roc_auc_cv": auc,
        "recall_at_k": rk,
        "recall_eval_pop": {"N_clean": N_clean, "n_clean_positives": P_clean,
                            "prevalence": round(P_clean / N_clean, 8) if N_clean else None},
        "ft_final_loss": a.ft_loss,
        "seed": a.seed,
    }

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
