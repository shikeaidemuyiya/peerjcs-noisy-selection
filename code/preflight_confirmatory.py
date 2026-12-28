# -*- coding: utf-8 -*-
"""Pre-flight feasibility check for the 2,400 confirmatory realizations (NO model fitting).

Freezes the v3 splits for every (dataset, seed) and checks, for each dataset x scenario x seed:
  - CV5 StratifiedKFold on pooled noisy labels can be constructed (each class >= 5 in y_noisy_pool)
  - S9b inner 4-fold on each outer training fold can be constructed (each class >= 4 in y_pool[tr_pos])
  - clean test set class coverage (for AUROC; None is tolerated by run_one.auroc_of, reported only)
Writes results/confirmatory_preflight.json and prints any failure.
"""
import json
import os
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

from config import ROOT, CONFIRMATORY_SCENARIOS, CONFIRMATORY_SEEDS, FROZEN
from noise import realize_noise, _seed

PROC = os.path.join(ROOT, "data", "processed_confirmatory")


def load_y(name):
    z = np.load(os.path.join(PROC, f"{name}.npz"), allow_pickle=True)
    return z["X"], z["y"].astype(np.int64)


def main():
    fz = json.load(open(os.path.join(FROZEN, "confirmatory_datasets_frozen.json"), encoding="utf-8"))
    recs = fz["primary_binary"] + fz["primary_multiclass"]
    report = {"note": "preflight only; no model fitted, no checkpoints written", "failures": [], "per_dataset": {}}
    for rec in recs:
        name = rec["name"]
        X, y = load_y(name)
        K = int(y.max()) + 1
        dset = {"K": K, "min_class_count_total": int(min((y == k).sum() for k in range(K))),
                "min_pool_counts": [], "cv5_fail": 0, "inner_fail": 0, "test_missing_class": 0}
        for seed in CONFIRMATORY_SEEDS:
            for sc in CONFIRMATORY_SCENARIOS:
                nz = realize_noise(name, X, y, seed, sc)
                pooled = nz["pooled"]
                y_pool = nz["y_noisy_pool"]
                y_clean_pool = nz["y_clean_pool"]
                sp = nz["splits"]
                cnt = np.bincount(y_pool, minlength=K)
                cnt_clean = np.bincount(y_clean_pool, minlength=K)
                dset["min_pool_counts"].append(int(min(cnt.min(), cnt_clean.min())))
                # CV5 on pooled noisy labels (run_one.py line 189-190)
                try:
                    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                    folds = list(skf.split(np.zeros(len(pooled)), y_pool))
                except Exception as e:
                    dset["cv5_fail"] += 1
                    report["failures"].append({"dataset": name, "scenario": sc, "seed": seed,
                                               "stage": "cv5", "error": f"{type(e).__name__}: {e}",
                                               "counts_noisy": cnt.tolist(), "counts_clean": cnt_clean.tolist()})
                    continue
                # S9b inner 4-fold on each outer training fold
                for f, (tr_pos, va_pos) in enumerate(folds):
                    rng_inner = np.random.RandomState(_seed("inner", name, seed, sc, f) % (2 ** 31 - 1))
                    y_R = y_pool[tr_pos]
                    try:
                        inner_skf = StratifiedKFold(n_splits=4, shuffle=True,
                                                    random_state=int(rng_inner.randint(0, 2 ** 31 - 1)))
                        list(inner_skf.split(np.zeros(len(tr_pos)), y_R))
                    except Exception as e:
                        dset["inner_fail"] += 1
                        report["failures"].append({"dataset": name, "scenario": sc, "seed": seed,
                                                   "stage": f"inner_fold{f}",
                                                   "error": f"{type(e).__name__}: {e}",
                                                   "counts_noisy": cnt.tolist()})
                        break
                # clean test class coverage
                tcnt = np.bincount(y[sp["test"]], minlength=K)
                if (tcnt == 0).any():
                    dset["test_missing_class"] += 1
        dset["min_pool_count_overall"] = int(min(dset["min_pool_counts"]))
        dset["min_pool_count_median"] = float(np.median(dset["min_pool_counts"]))
        dset["checks"] = len(CONFIRMATORY_SCENARIOS) * len(CONFIRMATORY_SEEDS)
        report["per_dataset"][name] = dset
        print(f"{name:24s} K={K:2d} min_total={dset['min_class_count_total']:3d} "
              f"min_pool={dset['min_pool_count_overall']:3d} cv5_fail={dset['cv5_fail']:3d} "
              f"inner_fail={dset['inner_fail']:3d} test_missing={dset['test_missing_class']:3d}", flush=True)
    out = os.path.join(ROOT, "results", "confirmatory_preflight.json")
    json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("TOTAL_FAILURES:", len(report["failures"]), "->", out, flush=True)


if __name__ == "__main__":
    main()
