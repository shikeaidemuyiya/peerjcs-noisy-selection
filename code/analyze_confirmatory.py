# -*- coding: utf-8 -*-
"""G4 confirmatory analysis of the 2,400 confirmatory realizations.

Implements the frozen analysis plan (protocol v4, Sections 2, 3.5, 3.7):
  - dataset-level paired contrasts (average over the pre-declared subset of scenarios/seeds within each dataset)
  - Wilcoxon signed-rank (one-sided / two-sided; TOST = max of two one-sided p)
  - BCa bootstrap 95% CI for the mean paired difference (10,000 resamples of datasets, fixed seed)
  - Cliff's delta + bootstrap CI (and paired dominance)
  - Holm step-down within families H1 (6), H2 (3), H3 (6), H4 (4)
  - wild cluster bootstrap (Rademacher, 999 draws) sensitivity
  - descriptive tables (scenario x selector) for all co-primary and secondary outcomes
Outputs: results/confirmatory_analysis.json, results/confirmatory_analysis_summary.txt
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import norm, wilcoxon

from config import ROOT, RESULTS, EPS_GRID, FROZEN

JSONL = os.path.join(RESULTS, "confirmatory_realizations.jsonl")
CALIB = os.path.join(RESULTS, "calibration.json")
OUT_JSON = os.path.join(RESULTS, "confirmatory_analysis.json")
OUT_TXT = os.path.join(RESULTS, "confirmatory_analysis_summary.txt")

SELECTORS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S9b", "S10", "S11", "S12", "S13a", "S13b"]
SCENARIOS = ["N0", "N1_0.1", "N1_0.2", "N1_0.3", "N2_0.1", "N2_0.2", "N2_0.3",
             "N3_0.1", "N3_0.2", "N3_0.3", "N3b_0.2", "N3b_0.3"]
N0 = ["N0"]
HIGH_N1 = ["N1_0.2", "N1_0.3"]
HIGH_N = ["N2_0.2", "N2_0.3", "N3_0.2", "N3_0.3"]
SEEDS = list(range(10))
N_BOOT = 10000
N_WILD = 999
BOOT_SEED = 20261223
ALPHA = 0.05

FAMILIES = {
    "H1": ["H1a_P1", "H1a_P2", "H1b_P1", "H1b_P2", "H1c_P1", "H1c_P2"],
    "H2": ["H2_P1", "H2_P2", "H2_mech"],
    "H3": ["H3a_P1", "H3a_P2", "H3b_P1", "H3b_P2", "H3d_P1", "H3d_P2"],
    "H4": ["H4a_P1", "H4a_P2", "H4b_P1", "H4b_P2"],
}


def load_rows():
    rows = []
    with open(JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_datasets():
    fz = json.load(open(os.path.join(FROZEN, "confirmatory_datasets_frozen.json"), encoding="utf-8"))
    return [r["name"] for r in fz["primary_binary"]] + [r["name"] for r in fz["primary_multiclass"]]


def _metric(r, sel, metric, eps_key):
    s = r["selectors"][sel]
    if metric == "regret":
        return s["regret"]
    if metric == "mis":
        return 1.0 if s["misc"][eps_key] else 0.0
    if metric == "mmp":
        return s["mean_max_prob"]
    if metric == "nll_regret":
        return s["nll_regret"]
    if metric == "ece_regret":
        return s["ece_regret"]
    if metric == "auroc_regret":
        return s["auroc_regret"]
    if metric == "tau_b":
        return s["tau_b"]
    return s.get(metric)


def ds_mean(ridx, datasets, sel, scen_list, metric, eps_key):
    out = {}
    for ds in datasets:
        vs = []
        for sc in scen_list:
            for seed in SEEDS:
                r = ridx.get((ds, sc, seed))
                if r is None:
                    continue
                v = _metric(r, sel, metric, eps_key)
                if v is not None:
                    vs.append(float(v))
        if vs:
            out[ds] = float(np.mean(vs))
    return out


def ds_interaction(ridx, datasets, sel, metric, eps_key):
    """Per dataset: mean over HIGH_N of (sel - S3) minus mean over N0 of (sel - S3)."""
    a = {}
    b = {}
    for ds in datasets:
        vh, v0 = [], []
        for sc in HIGH_N:
            for seed in SEEDS:
                r = ridx.get((ds, sc, seed))
                if r is not None:
                    vh.append(_metric(r, sel, metric, eps_key) - _metric(r, "S3", metric, eps_key))
        for seed in SEEDS:
            r = ridx.get((ds, "N0", seed))
            if r is not None:
                v0.append(_metric(r, sel, metric, eps_key) - _metric(r, "S3", metric, eps_key))
        if vh and v0:
            a[ds] = float(np.mean(vh))
            b[ds] = float(np.mean(v0))
    return a, b


def cliffs_delta(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return None
    diff = a[:, None] - b[None, :]
    return float(np.sign(diff).sum() / (len(a) * len(b)))


def bca_ci(d, n_boot=N_BOOT, seed=BOOT_SEED, alpha=ALPHA):
    d = np.asarray(d, float)
    n = len(d)
    obs = float(d.mean())
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    prop = float(np.mean(boot < obs))
    prop = min(max(prop, 1.0 / (n_boot + 1)), 1.0 - 1.0 / (n_boot + 1))
    z0 = float(norm.ppf(prop))
    jk = np.array([d[np.arange(n) != i].mean() for i in range(n)])
    jbar = jk.mean()
    num = float(np.sum((jbar - jk) ** 3))
    den = 6.0 * (float(np.sum((jbar - jk) ** 2)) ** 1.5)
    acc = num / den if den > 0 else 0.0

    def adj(z):
        return float(norm.cdf(z0 + (z0 + z) / (1.0 - acc * (z0 + z))))

    zl = norm.ppf(alpha / 2.0)
    zu = norm.ppf(1.0 - alpha / 2.0)
    lo = float(np.quantile(boot, min(max(adj(zl), 0.0), 1.0)))
    hi = float(np.quantile(boot, min(max(adj(zu), 0.0), 1.0)))
    return lo, hi, z0, acc


def cliffs_boot_ci(a, b, n_boot=N_BOOT, seed=BOOT_SEED + 7, alpha=ALPHA):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = len(a)
    rng = np.random.RandomState(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.randint(0, n, size=n)
        vals[i] = cliffs_delta(a[j], b[j])
    lo, hi = np.quantile(vals, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


def wilcox_p(d, alt):
    d = np.asarray(d, float)
    if np.all(np.abs(d) < 1e-15):
        return 1.0
    try:
        return float(wilcoxon(d, alternative=alt, zero_method="wilcox", method="approx").pvalue)
    except Exception:
        return 1.0


def tost_p(d, delta):
    return max(wilcox_p(d + delta, "greater"), wilcox_p(d - delta, "less"))


def wild_cluster_p(d, alt, n_boot=N_WILD, seed=BOOT_SEED + 13):
    """Wild cluster bootstrap-t (Rademacher weights, 999 draws), null imposed by centering."""
    d = np.asarray(d, float)
    n = len(d)
    x = d - d.mean()
    rng = np.random.RandomState(seed)
    def tstat(v):
        s = v.std(ddof=1)
        return v.mean() / (s / np.sqrt(len(v))) if s > 0 else 0.0
    t_obs = tstat(d)
    cnt = 0
    for _ in range(n_boot):
        w = rng.choice([-1.0, 1.0], size=n)
        t_star = tstat(x * w)
        if alt == "greater":
            cnt += int(t_star >= t_obs)
        elif alt == "less":
            cnt += int(t_star <= t_obs)
        else:
            cnt += int(abs(t_star) >= abs(t_obs))
    return float((cnt + 1) / (n_boot + 1))


def holm_family(res, tests, alpha=ALPHA):
    ps = np.array([res[t]["p_value"] for t in tests], float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.zeros(m)
    prev = 0.0
    for rank, j in enumerate(order):
        val = min(1.0, (m - rank) * ps[j])
        val = max(val, prev)
        adj[j] = val
        prev = val
    for j, t in enumerate(tests):
        res[t]["p_holm"] = float(adj[j])
        res[t]["reject_holm"] = bool(adj[j] <= alpha)


def build_contrasts(ridx, datasets, eps_key, deq_reg, deq_mis):
    C = {}

    def add(name, family, A, B, alt, metric, delta=None, direction="A>B"):
        common = sorted(set(A) & set(B))
        d = {ds: A[ds] - B[ds] for ds in common}
        C[name] = {"family": family, "A": A, "B": B, "D": d, "alt": alt, "metric": metric,
                   "delta": delta, "direction": direction}

    # H1a: S3 high N2/N3 vs N0 (expect > 0)
    for metric, tag, alt in (("regret", "P1", "greater"), ("mis", "P2", "greater")):
        add(f"H1a_{tag}", "H1", ds_mean(ridx, datasets, "S3", HIGH_N, metric, eps_key),
            ds_mean(ridx, datasets, "S3", N0, metric, eps_key), alt, metric, direction="noisy>N0")
    # H1b: S3 under N1 high vs N0 (TOST)
    for metric, tag, dlt in (("regret", "P1", deq_reg), ("mis", "P2", deq_mis)):
        add(f"H1b_{tag}", "H1", ds_mean(ridx, datasets, "S3", HIGH_N1, metric, eps_key),
            ds_mean(ridx, datasets, "S3", N0, metric, eps_key), "tost", metric, delta=dlt, direction="N1 vs N0")
    # H1c: S3 N2/N3 high vs N1 high (expect > 0)
    for metric, tag in (("regret", "P1"), ("mis", "P2")):
        add(f"H1c_{tag}", "H1", ds_mean(ridx, datasets, "S3", HIGH_N, metric, eps_key),
            ds_mean(ridx, datasets, "S3", HIGH_N1, metric, eps_key), "greater", metric, direction="N2/N3>N1")
    # H2: interaction (S5-S3)_high - (S5-S3)_N0, two-sided
    for metric, tag in (("regret", "P1"), ("mis", "P2"), ("mmp", "mech")):
        A, B = ds_interaction(ridx, datasets, "S5", metric, eps_key)
        add(f"H2_{tag}", "H2", A, B, "two-sided", metric, direction="interaction")
    # H3: S9 / S8 / S13b vs S3 under high N2/N3 (expect < 0)
    for sel, tag in (("S9", "H3a"), ("S8", "H3b"), ("S13b", "H3d")):
        for metric, mt in (("regret", "P1"), ("mis", "P2")):
            add(f"{tag}_{mt}", "H3", ds_mean(ridx, datasets, sel, HIGH_N, metric, eps_key),
                ds_mean(ridx, datasets, "S3", HIGH_N, metric, eps_key), "less", metric,
                direction=f"{sel}<S3")
    # H4a: S4 vs S3 under N1 high (TOST)
    for metric, tag, dlt in (("regret", "P1", deq_reg), ("mis", "P2", deq_mis)):
        add(f"H4a_{tag}", "H4", ds_mean(ridx, datasets, "S4", HIGH_N1, metric, eps_key),
            ds_mean(ridx, datasets, "S3", HIGH_N1, metric, eps_key), "tost", metric, delta=dlt,
            direction="S4 vs S3")
    # H4b: S4 vs S3 under high N2/N3, two-sided
    for metric, tag in (("regret", "P1"), ("mis", "P2")):
        add(f"H4b_{tag}", "H4", ds_mean(ridx, datasets, "S4", HIGH_N, metric, eps_key),
            ds_mean(ridx, datasets, "S3", HIGH_N, metric, eps_key), "two-sided", metric,
            direction="S4 vs S3")
    return C


def analyze_contrast(c, seed_offset=0):
    ds = sorted(c["D"])
    d = np.array([c["D"][k] for k in ds], float)
    a = np.array([c["A"][k] for k in ds], float)
    b = np.array([c["B"][k] for k in ds], float)
    n = len(d)
    mean = float(d.mean())
    median = float(np.median(d))
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    lo, hi, z0, acc = bca_ci(d, seed=BOOT_SEED + seed_offset)
    cd = cliffs_delta(a, b)
    cd_lo, cd_hi = cliffs_boot_ci(a, b, seed=BOOT_SEED + 7 + seed_offset)
    paired_dom = float((np.sign(d).sum()) / n)
    res = {"n_datasets": n, "datasets": ds, "per_dataset": c["D"], "A": c["A"], "B": c["B"],
           "mean": mean, "median": median, "sd": sd, "se": se,
           "bca_ci95": [lo, hi], "bca_z0": z0, "bca_acceleration": acc,
           "cliffs_delta": cd, "cliffs_delta_ci95": [cd_lo, cd_hi],
           "paired_dominance": paired_dom, "alt": c["alt"], "direction": c["direction"]}
    if c["alt"] == "tost":
        delta = c["delta"]
        p_lo = wilcox_p(d + delta, "greater")
        p_hi = wilcox_p(d - delta, "less")
        res.update({"delta": delta, "p_lower": p_lo, "p_upper": p_hi,
                    "p_value": float(max(p_lo, p_hi)),
                    "prop_within_delta": float(np.mean(np.abs(d) < delta))})
        res["wild_p"] = None
    else:
        res["p_value"] = wilcox_p(d, c["alt"])
        res["wild_p"] = wild_cluster_p(d, c["alt"])
    return res


def scenario_selector_table(rows, eps_key, metric):
    tab = {}
    for sc in SCENARIOS:
        sub = [r for r in rows if r["scenario"] == sc]
        row = {}
        for s in SELECTORS:
            vals = [_metric(r, s, metric, eps_key) for r in sub]
            vals = [v for v in vals if v is not None]
            row[s] = float(np.mean(vals)) if vals else None
        tab[sc] = row
    return tab


def main():
    rows = load_rows()
    ridx = {(r["dataset"], r["scenario"], r["seed"]): r for r in rows}
    datasets = load_datasets()
    calib = json.load(open(CALIB, encoding="utf-8"))
    eps_star = float(calib["epsilon_freeze"]["eps_star"])
    eps_key = None
    for k in ("0.005", "0.01", "0.02", "0.03"):
        if abs(float(k) - eps_star) < 1e-12:
            eps_key = k
    assert eps_key == "0.01", f"unexpected frozen eps*: {eps_star}"
    deq_reg = float(calib["delta_eq"]["Delta_eq_regret"])
    deq_mis = float(calib["delta_eq"]["Delta_eq_mis"])
    lines = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        lines.append(s)
        print(s, flush=True)

    P(f"n_rows={len(rows)} datasets={len(datasets)} eps*={eps_star} Delta_eq_regret={deq_reg} Delta_eq_mis={deq_mis}")
    missing = [(ds, sc, sd) for ds in datasets for sc in SCENARIOS for sd in SEEDS if (ds, sc, sd) not in ridx]
    P(f"missing_cells={len(missing)}")

    # ---------- confirmatory contrasts ----------
    C = build_contrasts(ridx, datasets, eps_key, deq_reg, deq_mis)
    order = [t for fam in ("H1", "H2", "H3", "H4") for t in FAMILIES[fam]]
    res = {}
    for i, name in enumerate(order):
        c = C[name]
        res[name] = analyze_contrast(c, seed_offset=i * 100)
        res[name]["family"] = c["family"]
        res[name]["metric"] = c["metric"]
        res[name]["delta"] = c.get("delta")
    for fam, tests in FAMILIES.items():
        holm_family(res, tests, ALPHA)

    P("\n=== Confirmatory tests (dataset-level, N=20; Holm within family, alpha=0.05) ===")
    for fam, tests in FAMILIES.items():
        P(f"--- {fam} ---")
        for t in tests:
            r = res[t]
            P(f"{t:8s} dir={r['direction']:10s} n={r['n_datasets']} mean={r['mean']:+.5f} med={r['median']:+.5f} "
              f"SD={r['sd']:.5f} BCa=[{r['bca_ci95'][0]:+.5f},{r['bca_ci95'][1]:+.5f}] "
              f"cliff={r['cliffs_delta']:+.3f} [{r['cliffs_delta_ci95'][0]:+.3f},{r['cliffs_delta_ci95'][1]:+.3f}] "
              f"p={r['p_value']:.4g} p_holm={r['p_holm']:.4g} reject={r['reject_holm']}"
              + (f" delta={r['delta']} prop_within={r['prop_within_delta']:.2f}" if r['alt'] == 'tost' else
                 f" wild_p={r['wild_p']:.4g}"))

    # ---------- descriptive tables ----------
    def _f(v, nd=4):
        return "NA" if v is None else f"{v:.{nd}f}"

    P("\n=== scenario x selector mean regret (P1) ===")
    tab_regret = scenario_selector_table(rows, eps_key, "regret")
    for sc in SCENARIOS:
        P(f"{sc:8s} " + " ".join(f"{s}:{_f(tab_regret[sc][s])}" for s in SELECTORS))
    P("\n=== scenario x selector MisSel(eps*=0.01) (P2) ===")
    tab_mis = scenario_selector_table(rows, eps_key, "mis")
    for sc in SCENARIOS:
        P(f"{sc:8s} " + " ".join(f"{s}:{_f(tab_mis[sc][s], 2)}" for s in SELECTORS))

    tab_mis_grid = {}
    for k in [str(e) for e in EPS_GRID]:
        tab_mis_grid[k] = scenario_selector_table(rows, k, "mis")

    tab_nll = scenario_selector_table(rows, eps_key, "nll_regret")
    tab_ece = scenario_selector_table(rows, eps_key, "ece_regret")
    tab_auroc = scenario_selector_table(rows, eps_key, "auroc_regret")
    tab_tau = scenario_selector_table(rows, eps_key, "tau_b")
    tab_mmp = scenario_selector_table(rows, eps_key, "mmp")

    P("\n=== scenario x selector mean NLL regret (secondary) ===")
    for sc in SCENARIOS:
        P(f"{sc:8s} " + " ".join(f"{s}:{_f(tab_nll[sc][s])}" for s in SELECTORS))
    P("\n=== scenario x selector mean ECE regret (secondary) ===")
    for sc in SCENARIOS:
        P(f"{sc:8s} " + " ".join(f"{s}:{_f(tab_ece[sc][s])}" for s in SELECTORS))
    P("\n=== scenario x selector mean AUROC regret (secondary) ===")
    for sc in SCENARIOS:
        P(f"{sc:8s} " + " ".join(f"{s}:{_f(tab_auroc[sc][s])}" for s in SELECTORS))

    P("\n=== scenario x selector mean Kendall tau_b ===")
    for sc in SCENARIOS:
        P(f"{sc:8s} " + " ".join(f"{s}:{_f(tab_tau[sc][s], 3)}" for s in SELECTORS))
    P("\n=== scenario x selector mean max predicted probability (mechanism) ===")
    for sc in SCENARIOS:
        P(f"{sc:8s} " + " ".join(f"{s}:{_f(tab_mmp[sc][s], 3)}" for s in SELECTORS))

    # pool oracle
    P("\n=== pool oracle clean test error and pool spread by scenario ===")
    pool = {}
    for sc in SCENARIOS:
        sub = [r for r in rows if r["scenario"] == sc]
        po = float(np.mean([r["pool_oracle"]["test_error"] for r in sub]))
        ps = float(np.mean([np.std([c["test_error"] for c in r["fleet"]]) for r in sub]))
        s3 = float(np.mean([r["selectors"]["S3"]["regret"] for r in sub]))
        s9 = float(np.mean([r["selectors"]["S9"]["regret"] for r in sub]))
        pool[sc] = {"pool_oracle_error_mean": po, "pool_spread_mean_sd": ps,
                    "S3_regret_mean": s3, "S9_regret_mean": s9}
        P(f"{sc:8s} oracle_err={po:.4f} pool_sd={ps:.4f} S3_regret={s3:.4f} S9_regret={s9:.4f}")

    # EM diagnostics
    P("\n=== EM / T_hat diagnostics by scenario ===")
    em_tab = {}
    for sc in SCENARIOS:
        sub = [r for r in rows if r["scenario"] == sc]
        d = {"converged_rate": float(np.mean([r["em"]["converged"] for r in sub])),
             "fallback_rate": float(np.mean([r["em"]["used_fallback_in_S9"] for r in sub])),
             "diag_mae": float(np.mean([r["em"]["diag_mae"] for r in sub])),
             "max_abs_err": float(np.mean([r["em"]["max_abs_err"] for r in sub])),
             "fro_rel_err": float(np.mean([r["em"]["fro_rel_err"] for r in sub])),
             "eta_true": float(np.mean([r["em"]["eta_true"] for r in sub])),
             "eta_hat": float(np.mean([r["em"]["eta_hat"] for r in sub])),
             "eta_sym": float(np.mean([r["em"]["eta_sym"] for r in sub])),
             "neg_rate": float(np.mean([r["em"]["neg_rate"] for r in sub if r["em"]["neg_rate"] is not None]))
             if any(r["em"]["neg_rate"] is not None for r in sub) else None,
             "vir": float(np.mean([r["em"]["vir"] for r in sub if r["em"]["vir"] is not None]))
             if any(r["em"]["vir"] is not None for r in sub) else None}
        em_tab[sc] = d
        P(f"{sc:8s} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items()))

    # family share and memoriser share
    fam_share = {}
    mem_share = {}
    for sc in SCENARIOS:
        sub = [r for r in rows if r["scenario"] == sc]
        fs = {}
        ms = {}
        for s in ("S3", "S4", "S5", "S8", "S9", "S13b"):
            cnt = Counter(r["selectors"][s]["family"] for r in sub)
            fs[s] = dict(cnt)
            ms[s] = float(np.mean([1.0 if r["selectors"][s]["is_memorizer"] else 0.0 for r in sub]))
        fam_share[sc] = fs
        mem_share[sc] = ms
    P("\n=== family share of selected configs (S3/S5/S9) by scenario ===")
    for sc in SCENARIOS:
        P(f"{sc:8s} S3={fam_share[sc]['S3']} S5={fam_share[sc]['S5']} S9={fam_share[sc]['S9']}")
    P("\n=== memoriser share by scenario ===")
    for sc in SCENARIOS:
        P(f"{sc:8s} " + " ".join(f"{s}:{mem_share[sc][s]:.2f}" for s in ("S3", "S4", "S5", "S8", "S9", "S13b")))

    # diagnostics
    backends = Counter(r["selectors"]["S13b"].get("backend") for r in rows)
    fallbacks = int(sum(1 for r in rows if r["selectors"]["S9"].get("used_fallback")))
    em_nonconv = int(sum(1 for r in rows if not r["em"].get("converged")))
    total_fits = int(sum(r["n_fits"] for r in rows))
    wall_sum_h = float(sum(r["wall_seconds"] for r in rows) / 3600.0)
    fit_sum_h = float(sum(sum(r["fit_seconds"].values()) for r in rows) / 3600.0)
    P(f"\nS13b backends: {dict(backends)}; S9 fallback={fallbacks}; EM non-converged={em_nonconv}")
    P(f"total fits={total_fits}; sum(wall_seconds)={wall_sum_h:.2f} h; sum(fit_seconds)={fit_sum_h:.2f} h")

    out = {
        "n_rows": len(rows), "n_datasets": len(datasets), "eps_star": eps_star,
        "Delta_eq_regret": deq_reg, "Delta_eq_mis": deq_mis,
        "subsets": {"HIGH_N": HIGH_N, "HIGH_N1": HIGH_N1, "N0": N0, "seeds": SEEDS},
        "contrasts": res,
        "table_regret": tab_regret, "table_mis": tab_mis, "table_mis_grid": tab_mis_grid,
        "table_nll_regret": tab_nll, "table_ece_regret": tab_ece, "table_auroc_regret": tab_auroc,
        "table_tau_b": tab_tau, "table_mean_max_prob": tab_mmp,
        "pool_oracle": pool, "em": em_tab, "family_share": fam_share, "memoriser_share": mem_share,
        "diagnostics": {"s13b_backends": dict(backends), "s9_fallback": fallbacks,
                        "em_nonconverged": em_nonconv, "total_fits": total_fits,
                        "sum_wall_hours": wall_sum_h, "sum_fit_seconds_hours": fit_sum_h},
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("WROTE", OUT_JSON, OUT_TXT, flush=True)


if __name__ == "__main__":
    main()
