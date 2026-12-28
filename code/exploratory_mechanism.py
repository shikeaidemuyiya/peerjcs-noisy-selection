# -*- coding: utf-8 -*-
"""Zero-training exploratory mechanism analyses for the IJMLC revision (read-only recomputation
from the frozen confirmatory_realizations.jsonl; no model is refitted, no frozen parameter changed).

Outputs results/exploratory_mechanism.json and exploratory_mechanism_summary.txt:
  - realized pooled flip rate / macro class flip rate / VIR median [IQR] by scenario
  - switch-decision ("改判") analysis for S9, S10, S8, S5 vs S3 (overall and by noise mechanism)
  - CCN vs IDN boundary layers: K=2 vs K>=3, S8/S5/S9/S12 vs S3 (dataset-level mean, median, win share, bootstrap CI)
  - H1 noise harm by K (K=2 vs K>=3)
  - S12 (5% clean reference) crossover vs S3 by scenario (regret and MisSel)
  - retained fractions S13a/S13b; E5 S9 vs S9b; E6 S9/S13a/S13b; E3 n_pool terciles
  - test-set discretisation for eps*=0.01 and per-dataset test size (from frozen splits)
  - E4b (LR/RF transition-matrix base estimators) status check
"""
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import norm

from config import ROOT, RESULTS, FROZEN

JSONL = os.path.join(RESULTS, "confirmatory_realizations.jsonl")
OUT_JSON = os.path.join(RESULTS, "exploratory_mechanism.json")
OUT_TXT = os.path.join(RESULTS, "exploratory_mechanism_summary.txt")
N_BOOT = 10000
SEED = 20261229
EPS_KEY = "0.01"

SCEN = ["N0", "N1_0.1", "N1_0.2", "N1_0.3", "N2_0.1", "N2_0.2", "N2_0.3",
        "N3_0.1", "N3_0.2", "N3_0.3", "N3b_0.2", "N3b_0.3"]
N0 = ["N0"]
HIGH_N1 = ["N1_0.2", "N1_0.3"]
HIGH_N = ["N2_0.2", "N2_0.3", "N3_0.2", "N3_0.3"]
N2_HIGH = ["N2_0.2", "N2_0.3"]
N3_HIGH = ["N3_0.2", "N3_0.3"]


def load():
    return [json.loads(l) for l in open(JSONL, encoding="utf-8") if l.strip()]


def q(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "median": float(np.median(x)),
            "q25": float(np.quantile(x, 0.25)), "q75": float(np.quantile(x, 0.75)),
            "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0}


def boot_ci(d, seed=SEED, n_boot=N_BOOT):
    d = np.asarray(d, float)
    if len(d) == 0:
        return [None, None]
    rng = np.random.RandomState(seed)
    m = d[rng.randint(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.quantile(m, [0.025, 0.975])
    return [float(lo), float(hi)]


def ds_contrast(rows, datasets, sel, subset, metric="regret"):
    """Dataset-level paired difference mean(sel) - mean(S3) within scenario subset."""
    out = {}
    for ds in datasets:
        a = []
        b = []
        for r in rows:
            if r["dataset"] == ds and r["scenario"] in subset:
                def val(s):
                    if metric == "regret":
                        return r["selectors"][s]["regret"]
                    return 1.0 if r["selectors"][s]["misc"][EPS_KEY] else 0.0
                a.append(val(sel)); b.append(val("S3"))
        if a:
            out[ds] = float(np.mean(a) - np.mean(b))
    return out


def summarize_ds(d, seed=SEED):
    keys = list(d.keys())
    arr = np.array([d[k] for k in keys], float)
    return {"n_datasets": int(len(arr)), "mean": float(arr.mean()), "median": float(np.median(arr)),
            "win_share_sel_better": float(np.mean(arr < 0)),
            "prop_negative": float(np.mean(arr < 0)),
            "boot_ci95_mean": boot_ci(arr, seed), "per_dataset": {k: float(d[k]) for k in keys}}


def switch_analysis(rows, datasets, sel, scenarios, seed=SEED):
    """Compare sel vs S3: same-configuration rate, changed cases' regret difference, win share."""
    same = 0
    total = 0
    per_ds = defaultdict(lambda: {"n": 0, "sum_diff": 0.0, "wins": 0, "same": 0, "total": 0})
    for r in rows:
        if r["scenario"] not in scenarios:
            continue
        s3 = r["selectors"]["S3"]; sx = r["selectors"][sel]
        c_same = sx["config"] == s3["config"]
        total += 1
        dsv = per_ds[r["dataset"]]
        dsv["total"] += 1
        if c_same:
            same += 1; dsv["same"] += 1
        else:
            diff = sx["regret"] - s3["regret"]
            dsv["n"] += 1; dsv["sum_diff"] += diff
            dsv["wins"] += int(diff < 0)
    changed = total - same
    per = []
    for ds in datasets:
        v = per_ds[ds]
        per.append((ds, v["n"], v["sum_diff"], v["wins"]))
    ds_idx = {d: i for i, (d, *_ ) in enumerate(per)}
    M_n = np.zeros((N_BOOT, len(datasets)))
    M_s = np.zeros((N_BOOT, len(datasets)))
    M_w = np.zeros((N_BOOT, len(datasets)))
    rng = np.random.RandomState(seed)
    for b in range(N_BOOT):
        idx = rng.randint(0, len(datasets), size=len(datasets))
        for j, k in enumerate(idx):
            _, n, s, w = per[k]
            M_n[b, j] = n; M_s[b, j] = s; M_w[b, j] = w
    tot_n = M_n.sum(axis=1)
    valid = tot_n > 0
    mean_diff = np.where(valid, M_s.sum(axis=1) / np.maximum(tot_n, 1), np.nan)
    win_share = np.where(valid, M_w.sum(axis=1) / np.maximum(tot_n, 1), np.nan)
    all_diffs = []
    for r in rows:
        if r["scenario"] in scenarios and r["selectors"][sel]["config"] != r["selectors"]["S3"]["config"]:
            all_diffs.append(r["selectors"][sel]["regret"] - r["selectors"]["S3"]["regret"])
    return {"sel": sel, "scenarios": scenarios, "n_total": total, "n_same_config": same,
            "same_share": float(same / total), "n_changed": changed,
            "changed_pct": float(100 * changed / total),
            "changed_mean_diff": float(np.mean(all_diffs)) if all_diffs else None,
            "changed_median_diff": float(np.median(all_diffs)) if all_diffs else None,
            "changed_win_share": float(np.mean(np.array(all_diffs) < 0)) if all_diffs else None,
            "boot_ci_mean_diff": [float(np.nanquantile(mean_diff, 0.025)), float(np.nanquantile(mean_diff, 0.975))],
            "boot_ci_win_share": [float(np.nanquantile(win_share, 0.025)), float(np.nanquantile(win_share, 0.975))]}


def main():
    rows = load()
    fz = json.load(open(os.path.join(FROZEN, "confirmatory_datasets_frozen.json"), encoding="utf-8"))
    datasets = [r["name"] for r in fz["primary_binary"]] + [r["name"] for r in fz["primary_multiclass"]]
    Kmap = {r["name"]: int(r["K"]) for r in fz["primary_binary"] + fz["primary_multiclass"]}
    K2 = [d for d in datasets if Kmap[d] == 2]
    Kge3 = [d for d in datasets if Kmap[d] >= 3]
    lines = []

    def P(*a):
        s = " ".join(str(x) for x in a); lines.append(s); print(s, flush=True)

    out = {"note": "post-hoc exploratory / pre-specified exploratory (E3,E5,E6) re-summaries of frozen JSONL; no p-values, effect sizes + bootstrap CIs only"}

    # ---------- 1. scenario diagnostics ----------
    P("=== Scenario diagnostics (nominal eta, realised pooled flip rate, macro class flip rate, VIR median [IQR], retained) ===")
    sc_diag = {}
    nominal = {"N0": 0.0}
    for sc in SCEN[1:]:
        parts = sc.split("_")
        fam = parts[0]; eta = float(parts[1])
        nominal[sc] = eta
    for sc in SCEN:
        sub = [r for r in rows if r["scenario"] == sc]
        vir = np.array([r["em"]["vir"] for r in sub if r["em"]["vir"] is not None], float)
        fr = np.array([r["noise"]["realized_flip_rate_pool"] for r in sub], float)
        d = {"nominal_eta": nominal[sc],
             "realised_pool_flip_rate_mean": float(fr.mean()),
             "macro_flip_rate_true_mean": float(np.mean([r["em"]["eta_true"] for r in sub])),
             "macro_flip_rate_hat_mean": float(np.mean([r["em"]["eta_hat"] for r in sub])),
             "eta_sym_mean": float(np.mean([r["em"]["eta_sym"] for r in sub])),
             "diag_mae_mean": float(np.mean([r["em"]["diag_mae"] for r in sub])),
             "max_abs_err_mean": float(np.mean([r["em"]["max_abs_err"] for r in sub])),
             "fro_rel_err_mean": float(np.mean([r["em"]["fro_rel_err"] for r in sub])),
             "neg_rate_mean": float(np.mean([r["em"]["neg_rate"] for r in sub])),
             "vir_median": float(np.median(vir)), "vir_q25": float(np.quantile(vir, 0.25)),
             "vir_q75": float(np.quantile(vir, 0.75)), "vir_mean": float(vir.mean()),
             "retained_S13a_mean": float(np.mean([r["selectors"]["S13a"]["retained_frac"] for r in sub])),
             "retained_S13b_mean": float(np.mean([r["selectors"]["S13b"]["retained_frac"] for r in sub])),
             "memoriser_S13b_mean": float(np.mean([r["selectors"]["S13b"]["is_memorizer"] for r in sub]))}
        sc_diag[sc] = d
        P(f"{sc:8s} nom={nominal[sc]:.1f} realised={d['realised_pool_flip_rate_mean']:.4f} macro_true={d['macro_flip_rate_true_mean']:.3f} "
          f"hat={d['macro_flip_rate_hat_mean']:.3f} retroS13a={d['retained_S13a_mean']:.3f} retroS13b={d['retained_S13b_mean']:.3f} "
          f"VIR med={d['vir_median']:.2f} [{d['vir_q25']:.2f},{d['vir_q75']:.2f}] mean={d['vir_mean']:.1f}")
    out["scenario_diagnostics"] = sc_diag
    out["retained_ranges"] = {"S13a": [min(v["retained_S13a_mean"] for v in sc_diag.values()), max(v["retained_S13a_mean"] for v in sc_diag.values())],
                              "S13b": [min(v["retained_S13b_mean"] for v in sc_diag.values()), max(v["retained_S13b_mean"] for v in sc_diag.values())]}
    mem = np.array([r["selectors"]["S13b"]["is_memorizer"] for r in rows], float)
    out["memoriser_S13b_scenario_mean_range"] = [min(v["memoriser_S13b_mean"] for v in sc_diag.values()), max(v["memoriser_S13b_mean"] for v in sc_diag.values())]
    P("retained ranges:", out["retained_ranges"], "S13b memoriser mean range:", out["memoriser_S13b_scenario_mean_range"])

    # ---------- 2. switch analysis ----------
    P("\n=== Switch-decision analysis (sel vs S3; changed = different selected configuration) ===")
    sw = {}
    specs = [("S9", SCEN), ("S10", SCEN), ("S8", SCEN), ("S5", SCEN),
             ("S8", N2_HIGH), ("S8", N3_HIGH), ("S5", N2_HIGH), ("S5", N3_HIGH)]
    for i, (sel, scens) in enumerate(specs):
        r = switch_analysis(rows, datasets, sel, scens, seed=SEED + i)
        key = f"{sel}_" + ("all" if scens == SCEN else ("N2high" if scens == N2_HIGH else
                                                  ("N3high" if scens == N3_HIGH else "subset")))
        sw[key] = r
        P(f"{key:12s} same={r['same_share']*100:.1f}% changed={r['n_changed']} ({r['changed_pct']:.1f}%) "
          f"diff mean={r['changed_mean_diff']:+.4f} CI=[{r['boot_ci_mean_diff'][0]:+.4f},{r['boot_ci_mean_diff'][1]:+.4f}] "
          f"med={r['changed_median_diff']:+.4f} win={r['changed_win_share']*100:.1f}% CIwin=[{r['boot_ci_win_share'][0]:.2f},{r['boot_ci_win_share'][1]:.2f}]")
    out["switch_analysis"] = sw

    # ---------- 3. CCN vs IDN / K boundary layers ----------
    P("\n=== Exploratory mechanism layers (dataset-level mean diff vs S3, median, win share, bootstrap CI) ===")
    layers = {}
    subsets = [("N2high_all", N2_HIGH, datasets), ("N2high_K2", N2_HIGH, K2), ("N2high_Kge3", N2_HIGH, Kge3),
               ("N3high_all", N3_HIGH, datasets), ("N3high_K2", N3_HIGH, K2), ("N3high_Kge3", N3_HIGH, Kge3),
               ("high_all", HIGH_N, datasets), ("high_K2", HIGH_N, K2), ("high_Kge3", HIGH_N, Kge3)]
    for sel in ("S8", "S5", "S9", "S12"):
        for name, scens, dss in subsets:
            d = ds_contrast(rows, dss, sel, scens, "regret")
            s = summarize_ds(d, seed=SEED + len(layers) * 17)
            layers[f"{sel}|{name}"] = s
            P(f"{sel:3s} {name:12s} n={s['n_datasets']:2d} mean={s['mean']:+.5f} CI=[{s['boot_ci95_mean'][0]:+.5f},{s['boot_ci95_mean'][1]:+.5f}] "
              f"median={s['median']:+.5f} win={s['win_share_sel_better']*100:.0f}%")
    out["mechanism_layers_regret"] = layers

    # H1 noise harm by K
    P("\n=== H1 noise harm by K (S3 high-noise minus N0, dataset-level regret) ===")
    h1k = {}
    for label, scens in (("high_all", HIGH_N), ("N2high_all", N2_HIGH), ("N3high_all", N3_HIGH)):
        for kname, dss in (("all", datasets), ("K2", K2), ("Kge3", Kge3)):
            d = {}
            for ds in dss:
                a = [r["selectors"]["S3"]["regret"] for r in rows if r["dataset"] == ds and r["scenario"] in scens]
                b = [r["selectors"]["S3"]["regret"] for r in rows if r["dataset"] == ds and r["scenario"] == "N0"]
                if a and b:
                    d[ds] = float(np.mean(a) - np.mean(b))
            s = summarize_ds(d, seed=SEED + 500 + len(h1k) * 13)
            h1k[f"{label}|{kname}"] = s
            P(f"{label:11s} {kname:5s} n={s['n_datasets']:2d} mean={s['mean']:+.5f} CI=[{s['boot_ci95_mean'][0]:+.5f},{s['boot_ci95_mean'][1]:+.5f}] med={s['median']:+.5f}")
    out["h1_noise_harm_by_K"] = h1k

    # ---------- 4. S12 crossover ----------
    P("\n=== S12 (5% clean reference) minus S3 by scenario (dataset-level paired; negative S12 better) ===")
    s12 = {}
    for i, sc in enumerate(SCEN):
        dr = ds_contrast(rows, datasets, "S12", [sc], "regret")
        dm = ds_contrast(rows, datasets, "S12", [sc], "mis")
        sr = summarize_ds(dr, seed=SEED + 700 + i)
        sm = summarize_ds(dm, seed=SEED + 800 + i)
        s12[sc] = {"regret": sr, "mis": sm}
        P(f"{sc:8s} regret diff={sr['mean']:+.4f} CI=[{sr['boot_ci95_mean'][0]:+.4f},{sr['boot_ci95_mean'][1]:+.4f}] win={sr['win_share_sel_better']*100:.0f}% | "
          f"mis diff={sm['mean']:+.3f} CI=[{sm['boot_ci95_mean'][0]:+.3f},{sm['boot_ci95_mean'][1]:+.3f}] win={sm['win_share_sel_better']*100:.0f}%")
    out["S12_crossover"] = s12

    # ---------- 5. E5 S9b, E6 S9/S13a/S13b, E3 n_pool terciles ----------
    P("\n=== E5/E6/E3 summaries (high N2/N3) ===")
    e5 = {}
    for sel in ("S3", "S9", "S9b", "S10", "S13a", "S13b"):
        vals = [r["selectors"][sel]["regret"] for r in rows if r["scenario"] in HIGH_N]
        mis = [1.0 if r["selectors"][sel]["misc"][EPS_KEY] else 0.0 for r in rows if r["scenario"] in HIGH_N]
        e5[sel] = {"regret_mean": float(np.mean(vals)), "mis_mean": float(np.mean(mis))}
        P(f"{sel:4s} high-N2/N3 regret mean={e5[sel]['regret_mean']:.5f} mis={e5[sel]['mis_mean']:.3f}")
    out["E5_E6_highN_means"] = e5
    e6 = {}
    for a, b in (("S13a", "S13b"), ("S9", "S13a"), ("S9", "S13b")):
        d = {}
        for ds in datasets:
            va = [r["selectors"][a]["regret"] for r in rows if r["dataset"] == ds and r["scenario"] in HIGH_N]
            vb = [r["selectors"][b]["regret"] for r in rows if r["dataset"] == ds and r["scenario"] in HIGH_N]
            if va:
                d[ds] = float(np.mean(va) - np.mean(vb))
        s = summarize_ds(d, seed=SEED + 900 + len(e6) * 7)
        e6[f"{a}-{b}"] = s
        P(f"{a}-{b}: mean={s['mean']:+.5f} CI=[{s['boot_ci95_mean'][0]:+.5f},{s['boot_ci95_mean'][1]:+.5f}] med={s['median']:+.5f} win={s['win_share_sel_better']*100:.0f}%")
    out["E6_pairwise"] = e6
    # n_pool terciles
    npool = {ds: float(np.mean([r["n_pool"] for r in rows if r["dataset"] == ds and r["scenario"] in HIGH_N])) for ds in datasets}
    order = sorted(datasets, key=lambda d: npool[d])
    terc = {"low": order[:7], "mid": order[7:14], "high": order[14:]}
    e3_n = {}
    for tname, dss in terc.items():
        d = {}
        for ds in dss:
            a = [r["selectors"]["S3"]["regret"] for r in rows if r["dataset"] == ds and r["scenario"] in HIGH_N]
            b = [r["selectors"]["S3"]["regret"] for r in rows if r["dataset"] == ds and r["scenario"] == "N0"]
            d[ds] = float(np.mean(a) - np.mean(b))
        s = summarize_ds(d, seed=SEED + 1000 + len(e3_n) * 11)
        e3_n[tname] = {"datasets": dss, "n_pool_range": [npool[dss[0]], npool[dss[-1]]], "S3_excess": s}
        P(f"n_pool {tname}: n={s['n_datasets']} S3 excess mean={s['mean']:+.5f} CI=[{s['boot_ci95_mean'][0]:+.5f},{s['boot_ci95_mean'][1]:+.5f}] med={s['median']:+.5f}")
    out["E3_npool_terciles"] = e3_n

    # ---------- 6. test-set discretisation ----------
    P("\n=== Test-set discretisation (frozen splits, seed 0) ===")
    disc = {}
    for ds in datasets:
        p = os.path.join(FROZEN, "splits", f"{ds}_seed0.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True)
            n_test = len(z["test"]) if "test" in z else None
        else:
            n_test = None
        if n_test is None:
            # fall back to splits_sizes recorded in JSONL for seed 0 N0
            r0 = next(r for r in rows if r["dataset"] == ds and r["scenario"] == "N0" and r["seed"] == 0)
            n_test = int(r0["splits_sizes"]["test"])
        disc[ds] = {"n_test": int(n_test), "one_sample_pp": float(100.0 / n_test),
                    "samples_for_1pp": float(0.01 * n_test)}
    nts = [v["n_test"] for v in disc.values()]
    one = [v["one_sample_pp"] for v in disc.values()]
    spp = [v["samples_for_1pp"] for v in disc.values()]
    out["test_discretisation"] = {"per_dataset": disc, "n_test_min": min(nts), "n_test_max": max(nts),
                                  "one_sample_pp_range": [min(one), max(one)],
                                  "samples_for_1pp_range": [min(spp), max(spp)],
                                  "n_datasets_1pp_between_1_and_5_samples": int(sum(1 for x in spp if 1 <= x <= 5))}
    P(f"n_test range {min(nts)}-{max(nts)}; one-sample error {min(one):.2f}-{max(one):.2f}pp; "
      f"0.01*n_test {min(spp):.1f}-{max(spp):.1f} samples; # datasets with 1% within 1-5 samples: "
      f"{out['test_discretisation']['n_datasets_1pp_between_1_and_5_samples']}/20")
    P(f"smallest n_test: " + ", ".join(f"{d}={disc[d]['n_test']}" for d in sorted(disc, key=lambda d: disc[d]['n_test'])[:5]))

    # ---------- 7. E4b status ----------
    out["E4b_status"] = "not computed in the frozen confirmatory pass (no LR/RF transition-matrix sensitivity stored); disclosed as not performed"
    P("\nE4b status:", out["E4b_status"])
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("WROTE", OUT_JSON, OUT_TXT, flush=True)


if __name__ == "__main__":
    main()
