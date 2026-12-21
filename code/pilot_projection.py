# -*- coding: utf-8 -*-
"""Projection summary: worst-case benchmark (bench_throughput) + pilot-empirical per-level cost."""
import json
import os

from config import ROOT, RESULTS, POOL, pool_for_level, LEVEL_SIZES, fits_per_realization, N_TOTAL_REALIZATIONS, B_MAX_CPU_H


def main():
    bench = json.load(open(os.path.join(RESULTS, "throughput_projection.json"), encoding="utf-8"))
    calib = json.load(open(os.path.join(RESULTS, "calibration.json"), encoding="utf-8"))
    per_fit = calib["per_fit_seconds"]  # measured on pilot (contended machine), per family
    t_ref = per_fit.get("HGB_ref", per_fit.get("HGB"))
    # pilot-empirical per-realization cost using family mean per-fit seconds
    proj = {}
    for lv in range(5):
        pool = pool_for_level(lv)
        ids = [c["id"] for c in pool]
        sum_c = sum(per_fit[c["family"]] for c in pool)
        xgb = [c for c in pool if c["family"] == "XGB"]
        s11 = len(xgb) * per_fit["XGB"] + per_fit["XGB"]
        per_real = 7 * sum_c + 25 * t_ref + s11
        cpu_h = per_real * N_TOTAL_REALIZATIONS / 3600.0
        proj[lv] = {"level": lv, "n_configs": len(pool), "fits_per_realization": fits_per_realization(len(pool)),
                    "pilot_empirical_seconds_per_realization": per_real,
                    "pilot_empirical_cpu_hours_total": cpu_h,
                    "pilot_empirical_wall_hours_8cores": cpu_h / 8.0,
                    "within_budget_48": bool(cpu_h <= B_MAX_CPU_H)}
    out = {"per_fit_seconds_pilot": per_fit,
           "pilot_empirical_projection": {str(k): v for k, v in proj.items()},
           "worst_case_projection": bench["projection"],
           "worst_case_bench_note": bench["benchmark"],
           "B_max_cpu_h": B_MAX_CPU_H,
           "pilot_total_CPU_wall_hours_32_realizations": calib["wall_seconds"]["sum_h"],
           "pilot_mean_wall_seconds_per_realization": calib["wall_seconds"]["mean"]}
    with open(os.path.join(RESULTS, "projection_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("level | configs | fits/real | pilot-emp sec/real | pilot-emp CPU-h (2400) | worst-case CPU-h (2400) | <=48?")
    for lv in range(5):
        p = proj[lv]
        w = bench["projection"][str(lv)]
        print(f"L{lv} | {p['n_configs']:2d} | {p['fits_per_realization']:3d} | {p['pilot_empirical_seconds_per_realization']:7.0f} | "
              f"{p['pilot_empirical_cpu_hours_total']:7.1f} | {w['projected_cpu_hours_total']:7.1f} | {p['within_budget_48']}/{w['within_budget']}")


if __name__ == "__main__":
    main()
