# -*- coding: utf-8 -*-
"""Worst-case throughput benchmark (n=10,000, d=60, K=5 synthetic stand-in) and C_proj(L) projection."""
import ctypes
import ctypes.wintypes as wt
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.datasets import make_classification

warnings.filterwarnings("ignore")

from config import (ROOT, RESULTS, POOL, pool_for_level, LEVEL_SIZES, fits_per_realization,
                    N_TOTAL_REALIZATIONS, B_MAX_CPU_H, REF_HGB)
from run_one import build_estimator, ref_hgb, proba_full


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def peak_mem_mb():
    try:
        c = PROCESS_MEMORY_COUNTERS()
        c.cb = ctypes.sizeof(c)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / (1024 * 1024)
    except Exception:
        return None


def main():
    t_all = time.time()
    X, y = make_classification(n_samples=10000, n_features=60, n_informative=25, n_redundant=10,
                               n_classes=5, n_clusters_per_class=1, flip_y=0.05, random_state=0)
    X = X.astype(np.float32)
    y = y.astype(np.int64)
    K = 5
    timings = {}
    print("Worst-case synthetic: n=10000 d=60 K=5; timing 39 configs + ref ...", flush=True)
    for cfg in POOL:
        m = build_estimator(cfg, 0, K)
        t0 = time.perf_counter()
        m.fit(X, y)
        dt = time.perf_counter() - t0
        timings[cfg["id"]] = {"family": cfg["family"], "seconds": dt}
        print(f"  {cfg['id']} {cfg['family']:4s} {dt:6.2f}s", flush=True)
        timings[cfg["id"]]["seconds"] = dt
    t0 = time.perf_counter()
    mref = ref_hgb(0)
    mref.fit(X, y)
    t_ref = time.perf_counter() - t0
    print(f"  ref_hgb {t_ref:6.2f}s", flush=True)
    mem = peak_mem_mb()

    # projections
    proj = {}
    for lv in range(5):
        pool = pool_for_level(lv)
        ids = [c["id"] for c in pool]
        xgb_ids = [c["id"] for c in pool if c["family"] == "XGB"]
        sum_c = sum(timings[i]["seconds"] for i in ids)
        s11 = sum(timings[i]["seconds"] for i in xgb_ids) + max(timings[i]["seconds"] for i in xgb_ids)
        per_real = 7 * sum_c + 25 * t_ref + s11
        cpu_h = per_real * N_TOTAL_REALIZATIONS / 3600.0
        proj[lv] = {"level": lv, "n_configs": len(pool), "fits_per_realization": fits_per_realization(len(pool)),
                    "projected_seconds_per_realization": per_real,
                    "projected_cpu_hours_total": cpu_h,
                    "projected_wall_hours_8cores": cpu_h / 8.0,
                    "within_budget": bool(cpu_h <= B_MAX_CPU_H)}
    within = [lv for lv in range(5) if proj[lv]["within_budget"]]
    L_star = min(within) if within else None

    out = {"benchmark": {"n": 10000, "d": 60, "K": 5, "synthetic": "make_classification(n=10000,d=60,n_informative=25,n_redundant=10,K=5,flip_y=0.05,seed=0)",
                         "timings": timings, "t_ref_hgb": t_ref, "peak_mem_mb": mem, "wall_seconds": time.time() - t_all},
           "projection": {str(k): v for k, v in proj.items()},
           "B_max_cpu_h": B_MAX_CPU_H, "L_star": L_star,
           "note": "per-realization CPU seconds = 7*sum_c(t_c) + 25*t_ref + S11(6 XGB ES fits + 1 refit); fits count = 7*n_configs + 32"}
    with open(os.path.join(RESULTS, "throughput_projection.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for lv in range(5):
        p = proj[lv]
        print(f"L{lv}: configs={p['n_configs']:2d} fits/real={p['fits_per_realization']:3d} "
              f"{p['projected_seconds_per_realization']/60:6.1f} CPU-min/real -> {p['projected_cpu_hours_total']:7.1f} CPU-h "
              f"(8-core wall {p['projected_wall_hours_8cores']:5.1f} h) within={p['within_budget']}", flush=True)
    print("L_star =", L_star, "| B_max =", B_MAX_CPU_H, "CPU-h | peak mem MB =", mem, flush=True)


if __name__ == "__main__":
    main()
