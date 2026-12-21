# -*- coding: utf-8 -*-
"""N5 pool-quality check on the n<=1000 pilot dataset (wdbc):
compare v3 split (train 50% / test 20%) vs v1-style clean 60/20 split on clean labels."""
import json
import os
import time
import warnings

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

from config import ROOT, RESULTS, POOL, PILOT_DATASETS
from run_one import load_dataset, build_estimator, proba_full, acc_of
from noise import get_splits

OUT = os.path.join(RESULTS, "pool_quality_small_n.json")


def eval_pool(X, y, train_idx, test_idx, seed, K):
    errs = np.zeros(len(POOL))
    for i, cfg in enumerate(POOL):
        m = build_estimator(cfg, seed, K)
        m.fit(X[train_idx], y[train_idx])
        p = proba_full(m, X[test_idx], K)
        errs[i] = 1.0 - acc_of(p, y[test_idx])
    return errs


def main():
    out = {}
    for name in PILOT_DATASETS:
        if PILOT_DATASETS[name]["n"] > 1000:
            continue
        X, y = load_dataset(name)
        K = int(y.max()) + 1
        res_v3, res_v1 = [], []
        t0 = time.time()
        for seed in (0, 1):
            sp = get_splits(name, y, seed)
            tr = np.concatenate([sp["train"], sp["val"]])
            err_v3 = eval_pool(X, y, tr, sp["test"], seed, K)
            idx = np.arange(len(y))
            tr1, te1 = train_test_split(idx, test_size=0.20, random_state=100 + seed, stratify=y)
            err_v1 = eval_pool(X, y, tr1, te1, seed, K)
            res_v3.append({"seed": seed, "oracle_error": float(err_v3.min()), "mean_error": float(err_v3.mean()),
                           "config": POOL[int(np.argmin(err_v3))]["id"]})
            res_v1.append({"seed": seed, "oracle_error": float(err_v1.min()), "mean_error": float(err_v1.mean()),
                           "config": POOL[int(np.argmin(err_v1))]["id"]})
        o3 = float(np.mean([r["oracle_error"] for r in res_v3]))
        o1 = float(np.mean([r["oracle_error"] for r in res_v1]))
        diff_pp = (o3 - o1) * 100.0
        out[name] = {"n": int(len(y)), "v3_oracle_error": o3, "v1_oracle_error": o1,
                     "diff_pp_v3_minus_v1": diff_pp, "trigger_gt_1pp": bool(diff_pp > 1.0),
                     "per_seed_v3": res_v3, "per_seed_v1": res_v1, "seconds": time.time() - t0}
        print(json.dumps(out[name], ensure_ascii=False), flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
