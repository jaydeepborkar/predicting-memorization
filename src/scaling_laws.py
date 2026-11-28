"""
Power-law fits of memorization and its predictability against model size (Section 7).

For each dataset and metric, fits log10(metric) = log10(c) + b * log10(N) by least squares on the
per-size mean over seeds, and reports the exponent b, its 95% t-interval, and R^2 in log space.
It also refits for every combination of one seed per model size and reports the spread of b.

Metrics: the memorization rate (base-reproduced sequences removed, from metrics.py) and
precision@k / recall@k on the held-out run (from recall_at_k.py).

Input: a CSV listing the runs, with columns `dataset,params,seed,metrics_json,recall_json`, one row per
fine-tuning run (params = number of model parameters).

Usage:
  python src/scaling_laws.py --runs runs.csv --budget 1% --out scaling_laws.json
"""
import argparse
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats


def fit(params, values):
    x = np.log10(np.asarray(params, float))
    y = np.log10(np.asarray(values, float))
    n = len(x)
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    sxx = np.sum((x - x.mean()) ** 2)
    se = np.sqrt(np.sum(resid ** 2) / (n - 2) / sxx)
    t = stats.t.ppf(0.975, n - 2)
    r2 = 1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)
    return dict(b=float(b), ci_low=float(b - t * se), ci_high=float(b + t * se), r2=float(r2))


def seed_spread(per_size):
    """per_size: {params: [values over seeds]} -> std of b over all one-seed-per-size combinations."""
    sizes = sorted(per_size)
    bs = [fit(sizes, combo)["b"] for combo in itertools.product(*[per_size[s] for s in sizes])]
    return float(np.std(bs)), len(bs)


def load(man, budget):
    rows = []
    for r in man.itertuples():
        m = json.load(open(r.metrics_json))
        rk = json.load(open(r.recall_json))["recall_at_k"][budget]
        rows += [dict(dataset=r.dataset, params=r.params, seed=r.seed, metric="memorization_rate",
                      value=100 * m["memorization_rate_clean"]),
                 dict(dataset=r.dataset, params=r.params, seed=r.seed, metric=f"precision@{budget}",
                      value=100 * rk["precision"]),
                 dict(dataset=r.dataset, params=r.params, seed=r.seed, metric=f"recall@{budget}",
                      value=rk["recall_pct"])]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", "--manifest", dest="runs", required=True, help="CSV listing the runs")
    ap.add_argument("--budget", default="1%", help="inspection budget for precision/recall, e.g. 1%%")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = load(pd.read_csv(a.runs), a.budget)
    out = {}
    for (ds, metric), g in df.groupby(["dataset", "metric"]):
        means = g.groupby("params").value.mean()
        res = fit(means.index.values, means.values)
        res["seed_std_of_b"], res["n_seed_combinations"] = seed_spread(g.groupby("params").value.apply(list).to_dict())
        out[f"{ds}|{metric}"] = res
        print(f"{ds:10} {metric:20} b = {res['b']:+.2f}  95% CI [{res['ci_low']:+.2f}, {res['ci_high']:+.2f}]  "
              f"R^2 = {res['r2']:.3f}  seed std of b = {res['seed_std_of_b']:.3f}")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
