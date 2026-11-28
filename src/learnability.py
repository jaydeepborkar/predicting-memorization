"""
Learning categories for one fine-tuning run (Section 5).

Population: sequences without a near-duplicate (approx_dup_count == 1), after removing the
memorized sequences that the base model already reproduces.

Categories:
  1  starting loss (base-model loss on the continuation) below 0.1
  2  faster drop    for the rest, the percentile of the absolute one-step loss drop among
  3  moderate drop  sequences whose starting loss is within a factor of 1.1 of its own
  4  slower drop    (at most 2,000 of them, evenly subsampled; the 50 closest if fewer than 50)
                    is above 75 (2), between 25 and 75 (3), or below 25 (4).

Usage:
  python src/learnability.py --features RUN/features.csv \
      --base_reproduced RUN/base_reproduced.npy --out RUN/learnability.csv
"""
import argparse
import numpy as np
import pandas as pd

LB = "one_step_loss_before"
THR = 0.1


def population(features_csv, base_reproduced_npy):
    cols = ["label", "approx_dup_count", LB, "one_step_loss_after"]
    ev = pd.read_csv(features_csv, usecols=cols)
    pos = ev.index[ev.label == 1].to_numpy()
    mask = np.load(base_reproduced_npy).astype(bool)
    assert len(mask) == len(pos), "base_reproduced must align with the memorized rows"
    ev = ev.drop(index=pos[mask])
    ev = ev[ev.approx_dup_count == 1].copy()
    ev["row"] = ev.index.values
    ev["abs_drop"] = ev[LB] - ev["one_step_loss_after"]
    return ev


def drop_percentile(drop, loss, ratio=1.10, cap=2000, min_n=50):
    """Percentile of each drop among sequences with starting loss in [loss/ratio, loss*ratio].
    Inputs must be sorted by loss. The sequence itself is excluded."""
    n = len(loss)
    lo = np.searchsorted(loss, loss / ratio, "left")
    hi = np.searchsorted(loss, loss * ratio, "right")
    ln = hi - lo
    small = ln < min_n
    centred = np.clip(np.arange(n) - min_n // 2, 0, n - min_n)
    lo = np.where(small, centred, lo)
    ln = np.where(small, min_n, ln)
    out = np.empty(n)
    for a in range(0, n, 10000):
        idx = np.arange(a, min(n, a + 10000))
        L_ = ln[idx]
        m_ = np.minimum(L_, cap)
        pos = lo[idx][:, None] + (np.arange(cap)[None, :] * L_[:, None] // np.maximum(m_[:, None], 1))
        valid = np.arange(cap)[None, :] < m_[:, None]
        pos = np.where(valid, np.minimum(pos, n - 1), idx[:, None])
        V = drop[pos]
        W = valid & (pos != idx[:, None])
        x = drop[idx][:, None]
        out[idx] = 100 * ((W * (V < x)).sum(1) + 0.5 * (W * (V == x)).sum(1)) / np.maximum(W.sum(1), 1)
    return out


def categories(ev):
    hi = ev[ev[LB] >= THR].sort_values(LB)
    pct = pd.Series(drop_percentile(hi.abs_drop.values, hi[LB].values), index=hi.index)
    ev["drop_percentile"] = pct
    ev["category"] = np.where(ev[LB] < THR, 1,
                     np.where(ev.drop_percentile > 75, 2,
                     np.where(ev.drop_percentile < 25, 4, 3))).astype(int)
    return ev


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True, help="merged features CSV for all sequences of the run")
    p.add_argument("--base_reproduced", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ev = categories(population(a.features, a.base_reproduced))
    ev[["row", "label", LB, "abs_drop", "drop_percentile", "category"]].to_csv(a.out, index=False)
    mem = ev[ev.label == 1]
    shares = (100 * mem.category.value_counts(normalize=True)).reindex([1, 2, 3, 4]).fillna(0).round(1)
    print("share of memorized sequences per category (%):", {int(k): float(v) for k, v in shares.items()})


if __name__ == "__main__":
    main()
