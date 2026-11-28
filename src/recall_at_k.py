"""
Held-out recall@k and precision@k for one base model x dataset (the deployment metric).

Matches the paper's held-out recall@k setup:
  - Train the classifier on the RUN-1 fine-tune's base features
    (dedup: approx_dup_count==1; contamination removed: drop base-reproduced
    positives; 1:3 rebalanced; 6 no-dup features; StandardScaler; GBM).
  - Score the RUN-2 fine-tune's full 1M base features (a SEPARATE, independent
    fine-tune on disjoint data — NOT the same 1M the classifier trained on).
  - Eval population = Run-2 full 1M with base-reproduced positives removed,
    duplicates KEPT, at natural prevalence.
  - recall@k / precision at budgets {0.1, 0.5, 1, 5, 10}%.

Why a separate run: evaluating recall@k on the same 1M used to train the
classifier is partially in-sample (the trained positives + sampled negatives are
those exact rows). The held-out Run-2 keeps it an honest deployment number.

Inputs (Run-1 = train, Run-2 = eval; both are the model's OWN base features):
  --train_features        run1 merged full-1M features CSV
  --train_base_reproduced run1 base_reproduced.npy (positives-aligned)
  --eval_features         run2 merged full-1M features CSV
  --eval_base_reproduced  run2 base_reproduced.npy (positives-aligned)
  --out                   recall_at_k.json
  --pr_sweep_out          (optional) full precision/recall-vs-budget CSV

Run:
  python code/recall_at_k.py \
    --train_features features/pythia-1.4b_fineweb_seed42_full.csv \
    --train_base_reproduced runs/pythia-1.4b_fineweb_seed42/base_reproduced.npy \
    --eval_features  features/pythia-1.4b_fineweb_run2_full.csv \
    --eval_base_reproduced  runs/pythia-1.4b_fineweb_run2/base_reproduced.npy \
    --tag pythia-1.4b_fineweb \
    --out results/pythia-1.4b_fineweb/recall_at_k.json

CPU only.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

from metrics import (ALL_FEATS, GBM, _clean, build_contamination_mask,
                     training_population)

BUDGETS = [("0.1%", 0.001), ("0.5%", 0.005), ("1%", 0.01), ("5%", 0.05), ("10%", 0.10)]
FINE_BUDGETS = np.unique(np.round(np.logspace(-4, 0, 80), 6))  # 0.01%..100%


def fit_deploy_clf(train_features, train_base_reproduced, seed=42):
    df = pd.read_csv(train_features)
    label = df.label.values.astype(int)
    bm = build_contamination_mask(label, np.load(train_base_reproduced))
    tr = training_population(df, bm, seed=seed)
    X = _clean(tr[ALL_FEATS].values.astype(float))
    sc = StandardScaler().fit(X)
    clf = GradientBoostingClassifier(random_state=seed, **GBM).fit(sc.transform(X), tr.label.values.astype(int))
    return clf, sc, int(tr.label.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_features", required=True)
    ap.add_argument("--train_base_reproduced", required=True)
    ap.add_argument("--eval_features", required=True)
    ap.add_argument("--eval_base_reproduced", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pr_sweep_out", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=42)
    # optional cross-run overlap removal: drop eval (Run-2) sequences whose exact
    # 128-token content also appears in the Run-1 training set, so recall@k is scored
    # only on sequences the classifier never saw. Reports both with and without.
    ap.add_argument("--exclude_overlap", action="store_true")
    ap.add_argument("--train_dataset", default=None, help="Run-1 dataset.npy [N,128] (for overlap)")
    ap.add_argument("--eval_dataset", default=None, help="Run-2 dataset.npy [N,128], row-aligned to eval_features")
    a = ap.parse_args()

    clf, sc, n_train_pos = fit_deploy_clf(a.train_features, a.train_base_reproduced, seed=a.seed)

    ev = pd.read_csv(a.eval_features)
    y = ev.label.values.astype(int)
    bm = build_contamination_mask(y, np.load(a.eval_base_reproduced))
    dropped = (y == 1) & bm  # dropped_in_clean on the eval (Run-2) run

    s = clf.predict_proba(sc.transform(_clean(ev[ALL_FEATS].values.astype(float))))[:, 1]

    # optional: mark eval rows whose exact 128-token sequence also appears in Run-1
    overlap = np.zeros(len(y), dtype=bool)
    overlap_stats = None
    if a.exclude_overlap:
        assert a.train_dataset and a.eval_dataset, "--exclude_overlap needs --train_dataset and --eval_dataset"
        tr_seqs = np.load(a.train_dataset, mmap_mode="r")
        ev_seqs = np.load(a.eval_dataset, mmap_mode="r")
        assert len(ev_seqs) == len(y), f"eval dataset rows {len(ev_seqs)} != eval features {len(y)}"
        train_hashes = set(tr_seqs[i].tobytes() for i in range(len(tr_seqs)))
        overlap = np.fromiter((ev_seqs[i].tobytes() in train_hashes for i in range(len(ev_seqs))),
                              dtype=bool, count=len(ev_seqs))
        clean_pos = (y == 1) & (~dropped)
        overlap_stats = {
            "n_eval_overlap": int(overlap.sum()),
            "overlap_frac_of_eval": round(float(overlap.mean()), 6),
            "n_clean_positives": int(clean_pos.sum()),
            "n_clean_positives_overlap": int((clean_pos & overlap).sum()),
            "overlap_frac_of_clean_positives":
                round(float((clean_pos & overlap).sum() / max(1, int(clean_pos.sum()))), 6),
        }

    def compute_rk(keep):
        ss, yy = s[keep], y[keep]
        order = np.argsort(ss)[::-1]
        yy = yy[order]
        P, N = int(yy.sum()), len(yy)
        cum = np.cumsum(yy)
        rk = {}
        for tag, frac in BUDGETS:
            k = max(1, min(int(round(frac * N)), N))
            tp = int(cum[k - 1])
            rk[tag] = {"recall": round(tp / P, 6) if P else None,
                       "recall_pct": round(100 * tp / P, 2) if P else None,
                       "precision": round(tp / k, 6)}
        return rk, N, P, cum

    rk, N, P, cum = compute_rk(~dropped)

    out = {
        "tag": a.tag,
        "setup": "held-out: train on Run-1, score Run-2 full 1M (natural prevalence, "
                 "contamination removed, duplicates kept)",
        "train_features": os.path.basename(a.train_features),
        "eval_features": os.path.basename(a.eval_features),
        "n_train_positives": n_train_pos,
        "eval_N_clean": N,
        "eval_n_clean_positives": P,
        "eval_prevalence": round(P / N, 8) if N else None,
        "recall_at_k": rk,
        "seed": a.seed,
    }
    if a.exclude_overlap:
        rk2, N2, P2, _ = compute_rk((~dropped) & (~overlap))
        out["overlap"] = overlap_stats
        out["recall_at_k_overlap_removed"] = rk2
        out["eval_N_clean_overlap_removed"] = N2
        out["eval_n_clean_positives_overlap_removed"] = P2

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))

    if a.pr_sweep_out:
        rows = []
        for b in FINE_BUDGETS:
            k = max(1, int(round(b * N)))
            tp = int(cum[k - 1])
            rows.append({"tag": a.tag, "budget": b, "precision": tp / k,
                         "recall": tp / P if P else None})
        pd.DataFrame(rows).to_csv(a.pr_sweep_out, index=False)
        print(f"wrote {a.pr_sweep_out}")
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
