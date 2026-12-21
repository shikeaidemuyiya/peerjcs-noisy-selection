# -*- coding: utf-8 -*-
"""Pilot calibration: Delta_eq, epsilon* (dual diagnostics), power simulation, summary tables."""
import json
import os
import numpy as np
from scipy.stats import wilcoxon

from config import ROOT, RESULTS, EPS_GRID, EPS_NEARTIE_THRESHOLD, SME_P1, SME_P2, PILOT_DATASETS

import sys
RESULTS_JSONL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RESULTS, "pilot_realizations.jsonl")
_PARTIAL = len(sys.argv) > 1
OUT_JSON = os.path.join(RESULTS, "calibration_partial.json" if _PARTIAL else "calibration.json")
OUT_TXT = os.path.join(RESULTS, "calibration_partial.txt" if _PARTIAL else "calibration_summary.txt")

SCEN = ["N0", "N1_0.2", "N2_0.2", "N3b_0.2"]
DATASETS = list(PILOT_DATASETS.keys())
SELECTORS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S9b", "S10", "S11", "S12", "S13a", "S13b"]


def load_rows():
    rows = []
    with open(RESULTS_JSONL, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def idx_rows(rows):
    d = {}
    for r in rows:
        d[(r["dataset"], r["scenario"], r["seed"])] = r
    return d


def ds_contrast(ridx, selA, scenA, selB, scenB, metric, eps_key=None):
    """Per-dataset average over seeds of (A(scenA) - B(scenB)). Returns (values, datasets_present)."""
    vals = {}
    for ds in DATASETS:
        diffs = []
        for seed in (0, 1):
            a = ridx.get((ds, scenA, seed))
            b = ridx.get((ds, scenB, seed))
            if a is None or b is None:
                continue
            va = _metric(a, selA, metric, eps_key)
            vb = _metric(b, selB, metric, eps_key)
            if va is None or vb is None:
                continue
            diffs.append(va - vb)
        if diffs:
            vals[ds] = float(np.mean(diffs))
    return vals


def _metric(r, sel, metric, eps_key=None):
    s = r["selectors"][sel]
    if metric == "regret":
        return s["regret"]
    if metric == "mis":
        return 1.0 if s["misc"][eps_key] else 0.0
    if metric == "mmp":
        return s["mean_max_prob"]
    if metric == "nll":
        return s["test_nll"]
    if metric == "ece":
        return s["test_ece"]
    return s.get(metric)


def sd_of(vals):
    v = np.array(list(vals.values()), dtype=float)
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def clip(x, lo, hi):
    return float(max(lo, min(hi, x)))


# ---------------------------------------------------------------------------
# epsilon* diagnostics
# ---------------------------------------------------------------------------
def epsilon_diagnostics(rows):
    out = {}
    for scen in SCEN:
        sub = [r for r in rows if r["scenario"] == scen]
        regs_pos = []
        for r in sub:
            for s in SELECTORS:
                reg = r["selectors"][s]["regret"]
                if reg is not None and reg > 1e-12:
                    regs_pos.append(reg)
        regs_pos = np.array(regs_pos)
        neartie = {}
        for e in EPS_GRID:
            fracs = []
            for r in sub:
                errs = np.array([c["test_error"] for c in r["fleet"]])
                best = errs.min()
                fracs.append(float(np.mean(errs - best <= e + 1e-12)))
            neartie[str(e)] = float(np.mean(fracs))
        q = {}
        if len(regs_pos) > 0:
            for qq in (10, 25, 50, 75, 90, 95):
                q[str(qq)] = float(np.quantile(regs_pos, qq / 100.0))
        out[scen] = {"n_regret_pos": int(len(regs_pos)), "regret_pos_quantiles": q,
                     "mean_regret_pos": float(regs_pos.mean()) if len(regs_pos) else None,
                     "neartie": neartie,
                     "n_realizations": len(sub),
                     "pool_oracle_error_mean": float(np.mean([r["pool_oracle"]["test_error"] for r in sub])),
                     "pool_spread_mean_sd": float(np.mean([np.std([c["test_error"] for c in r["fleet"]]) for r in sub]))}
    return out


def freeze_epsilon(eps_diag):
    """Apply pre-registered rule on pilot N2 realizations."""
    d = eps_diag["N2_0.2"]
    q75 = d["regret_pos_quantiles"].get("75")
    b_cap = 0.5 * q75 if q75 is not None else None
    grid = EPS_GRID
    cands_a = [e for e in grid if d["neartie"][str(e)] >= EPS_NEARTIE_THRESHOLD]
    both = [e for e in cands_a if b_cap is not None and e <= b_cap + 1e-12]
    if both:
        eps_star = min(both)
        rule = "both (a) and (b) satisfied; smallest grid value"
    else:
        # fallback: prefer satisfying (b), closest to (a)
        cands_b = [e for e in grid if b_cap is not None and e <= b_cap + 1e-12]
        if cands_b:
            eps_star = max(cands_b)
            rule = "fallback: no grid value satisfies both; chose largest satisfying (b), closest to (a)"
        elif cands_a:
            eps_star = min(cands_a)
            rule = "fallback: no grid value satisfies (b); chose smallest satisfying (a)"
        else:
            eps_star = max(grid)
            rule = "fallback: neither condition satisfiable on grid; chose largest grid value"
    return {"eps_star": eps_star, "b_cap_half_Q75": b_cap, "neartie_at_eps_star": d["neartie"][str(eps_star)],
            "candidates_a": cands_a, "rule": rule}


# ---------------------------------------------------------------------------
# Power simulation
# ---------------------------------------------------------------------------
def wilcox_p(d, alt):
    try:
        return float(wilcoxon(d, alternative=alt, zero_method="wilcox", method="approx").pvalue)
    except Exception:
        return 1.0


def tost_p(d, delta):
    p1 = wilcox_p(d + delta, "greater")
    p2 = wilcox_p(d - delta, "less")
    return max(p1, p2)


def holm_reject(pvals, alpha=0.05):
    """Return boolean list of rejections by Holm step-down."""
    m = len(pvals)
    order = np.argsort(pvals)
    rej = [False] * m
    for rank, j in enumerate(order):
        if pvals[j] <= alpha / (m - rank):
            rej[j] = True
        else:
            break
    return rej


def simulate_power(tests, N, n_sim=2000, seed=12345):
    """tests: list of dicts {name, kind: 'less'|'two-sided'|'tost', mu, sd, delta?}.
    Under alternative: directional/two-sided tests have mean mu (effect = -SME for improvement);
    TOST has true mean 0. Returns per-test power: (a) holm within family, (b) unadjusted alpha=.05."""
    rng = np.random.RandomState(seed + int(N))
    m = len(tests)
    rej_holm = np.zeros(m)
    rej_raw = np.zeros(m)
    for sim in range(n_sim):
        pv = []
        for t in tests:
            if t["kind"] == "less":
                d = rng.normal(t["mu"], t["sd"], N)
                pv.append(wilcox_p(d, "less"))
            elif t["kind"] == "two-sided":
                d = rng.normal(t["mu"], t["sd"], N)
                pv.append(wilcox_p(d, "two-sided"))
            else:  # tost
                d = rng.normal(0.0, t["sd"], N)
                pv.append(tost_p(d, t["delta"]))
        hr = holm_reject(pv, 0.05)
        for j in range(m):
            if hr[j]:
                rej_holm[j] += 1
            if pv[j] < 0.05:
                rej_raw[j] += 1
    return {tests[j]["name"]: {"power_holm": float(rej_holm[j] / n_sim), "power_raw05": float(rej_raw[j] / n_sim)}
            for j in range(m)}


def build_tests(ridx, eps_key, delta_eq_regret, delta_eq_mis, mech_effect):
    def sd_for(vals):
        v = list(vals.values())
        return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")

    # contrasts
    c_h1a_p1 = ds_contrast(ridx, "S3", "N2_0.2", "S3", "N0", "regret")
    c_h1a_p2 = ds_contrast(ridx, "S3", "N2_0.2", "S3", "N0", "mis", eps_key)
    c_h1b_p1 = ds_contrast(ridx, "S3", "N1_0.2", "S3", "N0", "regret")
    c_h1b_p2 = ds_contrast(ridx, "S3", "N1_0.2", "S3", "N0", "mis", eps_key)
    c_h1c_p1 = ds_contrast(ridx, "S3", "N2_0.2", "S3", "N1_0.2", "regret")
    c_h1c_p2 = ds_contrast(ridx, "S3", "N2_0.2", "S3", "N1_0.2", "mis", eps_key)
    # H2 interaction: (S5-S3) at N2 minus (S5-S3) at N0
    def interaction(sel, scen, metric, eps_key=None):
        vals = {}
        for ds in DATASETS:
            ds_vals = []
            for seed in (0, 1):
                a = ridx.get((ds, scen, seed))
                b = ridx.get((ds, "N0", seed))
                if a is None or b is None:
                    continue
                ds_vals.append((_metric(a, sel, metric, eps_key) - _metric(a, "S3", metric, eps_key)) -
                               (_metric(b, sel, metric, eps_key) - _metric(b, "S3", metric, eps_key)))
            if ds_vals:
                vals[ds] = float(np.mean(ds_vals))
        return vals
    c_h2_p1 = interaction("S5", "N2_0.2", "regret")
    c_h2_p2 = interaction("S5", "N2_0.2", "mis", eps_key)
    c_h2_mmp = interaction("S5", "N2_0.2", "mmp")
    c_h3a_p1 = ds_contrast(ridx, "S9", "N2_0.2", "S3", "N2_0.2", "regret")
    c_h3a_p2 = ds_contrast(ridx, "S9", "N2_0.2", "S3", "N2_0.2", "mis", eps_key)
    c_h3b_p1 = ds_contrast(ridx, "S8", "N2_0.2", "S3", "N2_0.2", "regret")
    c_h3b_p2 = ds_contrast(ridx, "S8", "N2_0.2", "S3", "N2_0.2", "mis", eps_key)
    c_h3d_p1 = ds_contrast(ridx, "S13b", "N2_0.2", "S3", "N2_0.2", "regret")
    c_h3d_p2 = ds_contrast(ridx, "S13b", "N2_0.2", "S3", "N2_0.2", "mis", eps_key)
    c_h4a_p1 = ds_contrast(ridx, "S4", "N1_0.2", "S3", "N1_0.2", "regret")
    c_h4a_p2 = ds_contrast(ridx, "S4", "N1_0.2", "S3", "N1_0.2", "mis", eps_key)
    c_h4b_p1 = ds_contrast(ridx, "S4", "N2_0.2", "S3", "N2_0.2", "regret")
    c_h4b_p2 = ds_contrast(ridx, "S4", "N2_0.2", "S3", "N2_0.2", "mis", eps_key)

    contrasts = {"H1a_P1": c_h1a_p1, "H1a_P2": c_h1a_p2, "H1b_P1": c_h1b_p1, "H1b_P2": c_h1b_p2,
                 "H1c_P1": c_h1c_p1, "H1c_P2": c_h1c_p2, "H2_P1": c_h2_p1, "H2_P2": c_h2_p2,
                 "H2_mech": c_h2_mmp, "H3a_P1": c_h3a_p1, "H3a_P2": c_h3a_p2, "H3b_P1": c_h3b_p1,
                 "H3b_P2": c_h3b_p2, "H3d_P1": c_h3d_p1, "H3d_P2": c_h3d_p2, "H4a_P1": c_h4a_p1,
                 "H4a_P2": c_h4a_p2, "H4b_P1": c_h4b_p1, "H4b_P2": c_h4b_p2}

    tails = {
        "H1": [
            {"name": "H1a_P1", "kind": "less", "mu": -SME_P1, "sd": sd_for(c_h1a_p1)},
            {"name": "H1a_P2", "kind": "less", "mu": -SME_P2, "sd": sd_for(c_h1a_p2)},
            {"name": "H1b_P1", "kind": "tost", "delta": delta_eq_regret, "sd": sd_for(c_h1b_p1)},
            {"name": "H1b_P2", "kind": "tost", "delta": delta_eq_mis, "sd": sd_for(c_h1b_p2)},
            {"name": "H1c_P1", "kind": "less", "mu": -SME_P1, "sd": sd_for(c_h1c_p1)},
            {"name": "H1c_P2", "kind": "less", "mu": -SME_P2, "sd": sd_for(c_h1c_p2)},
        ],
        "H2": [
            {"name": "H2_P1", "kind": "two-sided", "mu": -SME_P1, "sd": sd_for(c_h2_p1)},
            {"name": "H2_P2", "kind": "two-sided", "mu": -SME_P2, "sd": sd_for(c_h2_p2)},
            {"name": "H2_mech", "kind": "two-sided", "mu": -abs(mech_effect) if mech_effect is not None else -0.01,
             "sd": sd_for(c_h2_mmp)},
        ],
        "H3": [
            {"name": "H3a_P1", "kind": "less", "mu": -SME_P1, "sd": sd_for(c_h3a_p1)},
            {"name": "H3a_P2", "kind": "less", "mu": -SME_P2, "sd": sd_for(c_h3a_p2)},
            {"name": "H3b_P1", "kind": "less", "mu": -SME_P1, "sd": sd_for(c_h3b_p1)},
            {"name": "H3b_P2", "kind": "less", "mu": -SME_P2, "sd": sd_for(c_h3b_p2)},
            {"name": "H3d_P1", "kind": "less", "mu": -SME_P1, "sd": sd_for(c_h3d_p1)},
            {"name": "H3d_P2", "kind": "less", "mu": -SME_P2, "sd": sd_for(c_h3d_p2)},
        ],
        "H4": [
            {"name": "H4a_P1", "kind": "tost", "delta": delta_eq_regret, "sd": sd_for(c_h4a_p1)},
            {"name": "H4a_P2", "kind": "tost", "delta": delta_eq_mis, "sd": sd_for(c_h4a_p2)},
            {"name": "H4b_P1", "kind": "two-sided", "mu": -SME_P1, "sd": sd_for(c_h4b_p1)},
            {"name": "H4b_P2", "kind": "two-sided", "mu": -SME_P2, "sd": sd_for(c_h4b_p2)},
        ],
    }
    return tails, contrasts


def main():
    rows = load_rows()
    ridx = idx_rows(rows)
    lines = []
    def P(*a):
        s = " ".join(str(x) for x in a)
        lines.append(s)
        print(s, flush=True)

    P(f"n_realizations={len(rows)}")
    ds_list = sorted(set((r["dataset"], r["scenario"], r["seed"]) for r in rows))
    P("realizations:", len(ds_list))

    # ---------------- epsilon diagnostics & freeze ----------------
    eps_diag = epsilon_diagnostics(rows)
    eps_freeze = freeze_epsilon(eps_diag)
    eps_key = None
    for k in ("0.005", "0.01", "0.02", "0.03"):
        if abs(float(k) - eps_freeze["eps_star"]) < 1e-12:
            eps_key = k
    P("\n=== epsilon diagnostics ===")
    for scen in SCEN:
        d = eps_diag[scen]
        P(f"{scen}: oracle_err={d['pool_oracle_error_mean']:.4f} pool_sd={d['pool_spread_mean_sd']:.4f} "
          f"n_regret>0={d['n_regret_pos']} q75(regret>0)={d['regret_pos_quantiles'].get('75')} "
          f"neartie={ {k: round(v,3) for k,v in d['neartie'].items()} }")
    P("eps_freeze:", json.dumps(eps_freeze, ensure_ascii=False))

    # ---------------- Delta_eq ----------------
    h1b_p1 = ds_contrast(ridx, "S3", "N1_0.2", "S3", "N0", "regret")
    h1b_p2 = ds_contrast(ridx, "S3", "N1_0.2", "S3", "N0", "mis", eps_key)
    sd_p1 = sd_of(h1b_p1)
    sd_p2 = sd_of(h1b_p2)
    deq_p1 = clip(0.5 * sd_p1, 0.005, 0.02)
    deq_p2 = clip(0.5 * sd_p2, 0.03, 0.10)
    P("\n=== Delta_eq calibration ===")
    P("per-dataset S3_N1 - S3_N0 (P1 regret):", {k: round(v, 4) for k, v in h1b_p1.items()}, "SD=", round(sd_p1, 5))
    P("per-dataset S3_N1 - S3_N0 (P2 MisSel):", {k: round(v, 4) for k, v in h1b_p2.items()}, "SD=", round(sd_p2, 5))
    P(f"Delta_eq_regret = clip(0.5*{sd_p1:.5f},0.005,0.02) = {deq_p1:.4f}")
    P(f"Delta_eq_mis    = clip(0.5*{sd_p2:.5f},0.03,0.10)  = {deq_p2:.4f}")

    # ---------------- summary tables ----------------
    P("\n=== scenario x selector mean regret (pilot, 4 datasets x 2 seeds) ===")
    tab_regret = {}
    tab_mis = {}
    for scen in SCEN:
        sub = [r for r in rows if r["scenario"] == scen]
        if not sub:
            continue
        rowr, rowm = {}, {}
        for s in SELECTORS:
            regs = [r["selectors"][s]["regret"] for r in sub]
            rowr[s] = float(np.mean(regs))
            rowm[s] = float(np.mean([1.0 if r["selectors"][s]["misc"][eps_key] else 0.0 for r in sub]))
        tab_regret[scen] = rowr
        tab_mis[scen] = rowm
        P(f"{scen:8s} " + " ".join(f"{s}:{rowr[s]:.4f}" for s in SELECTORS))
    P("\n=== scenario x selector MisSel(eps*) ===")
    for scen in SCEN:
        if scen in tab_mis:
            P(f"{scen:8s} " + " ".join(f"{s}:{tab_mis[scen][s]:.2f}" for s in SELECTORS))

    P("\n=== pool oracle error and spread by dataset x scenario ===")
    oracle_tab = {}
    for ds in DATASETS:
        for scen in SCEN:
            sub = [r for r in rows if r["dataset"] == ds and r["scenario"] == scen]
            if sub:
                oracle_tab[f"{ds}|{scen}"] = {"oracle_error": float(np.mean([r["pool_oracle"]["test_error"] for r in sub])),
                                             "S3_regret": float(np.mean([r["selectors"]["S3"]["regret"] for r in sub]))}
                P(f"  {ds:14s} {scen:8s} oracle_err={oracle_tab[f'{ds}|{scen}']['oracle_error']:.4f} "
                  f"S3_regret={oracle_tab[f'{ds}|{scen}']['S3_regret']:.4f}")

    P("\n=== EM / T_hat diagnostics by scenario ===")
    em_tab = {}
    for scen in SCEN:
        sub = [r for r in rows if r["scenario"] == scen]
        if not sub:
            continue
        d = {"converged_rate": float(np.mean([r["em"]["converged"] for r in sub])),
             "fallback_rate": float(np.mean([r["em"]["used_fallback_in_S9"] for r in sub])),
             "diag_mae": float(np.mean([r["em"]["diag_mae"] for r in sub])),
             "max_abs_err": float(np.mean([r["em"]["max_abs_err"] for r in sub])),
             "fro_rel_err": float(np.mean([r["em"]["fro_rel_err"] for r in sub])),
             "eta_true": float(np.mean([r["em"]["eta_true"] for r in sub])),
             "eta_hat": float(np.mean([r["em"]["eta_hat"] for r in sub])),
             "eta_sym": float(np.mean([r["em"]["eta_sym"] for r in sub])),
             "neg_rate": float(np.mean([r["em"]["neg_rate"] for r in sub if r["em"]["neg_rate"] is not None])) if any(r["em"]["neg_rate"] is not None for r in sub) else None,
             "vir": float(np.mean([r["em"]["vir"] for r in sub if r["em"]["vir"] is not None])) if any(r["em"]["vir"] is not None for r in sub) else None}
        em_tab[scen] = d
        P(f"{scen:8s} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items()))

    # family share of selected configs by scenario (for S3, S9)
    fam_share = {}
    for scen in SCEN:
        sub = [r for r in rows if r["scenario"] == scen]
        if not sub:
            continue
        fs = {}
        for s in ("S3", "S9", "S13b"):
            cnt = {}
            for r in sub:
                f = r["selectors"][s]["family"]
                cnt[f] = cnt.get(f, 0) + 1
            fs[s] = cnt
        fam_share[scen] = fs

    # chi2 / S13b backend
    backends = [r["selectors"]["S13b"].get("backend") for r in rows]
    P("\nS13b backend counts:", {b: backends.count(b) for b in set(backends)})

    # timing measured
    P("\n=== measured fit time (pilot, contended machine; per-fit seconds by family) ===")
    fam_sec, fam_n = {}, {}
    for r in rows:
        for k, v in r["fit_seconds"].items():
            fam_sec[k] = fam_sec.get(k, 0.0) + v
            fam_n[k] = fam_n.get(k, 0) + r["fit_counts"][k]
    per_fit = {k: fam_sec[k] / max(fam_n[k], 1) for k in fam_sec}
    P({k: round(v, 3) for k, v in per_fit.items()})
    wall = [r["wall_seconds"] for r in rows]
    P(f"wall per realization: mean={np.mean(wall):.0f}s min={np.min(wall):.0f}s max={np.max(wall):.0f}s total CPU-wall sum={np.sum(wall)/3600:.2f}h")

    # ---------------- power ----------------
    mech_effect = None
    if rows:
        ic = ds_contrast(ridx, "S5", "N2_0.2", "S5", "N0", "mmp")
        # interaction via helper in build_tests
        inter = {}
        for ds in DATASETS:
            vs = []
            for seed in (0, 1):
                a, b = ridx.get((ds, "N2_0.2", seed)), ridx.get((ds, "N0", seed))
                if a and b:
                    vs.append((_metric(a, "S5", "mmp") - _metric(a, "S3", "mmp")) - (_metric(b, "S5", "mmp") - _metric(b, "S3", "mmp")))
            if vs:
                inter[ds] = float(np.mean(vs))
        mech_effect = float(np.mean(list(inter.values()))) if inter else None
    tails, contrasts = build_tests(ridx, eps_key, deq_p1, deq_p2, mech_effect)
    power = {}
    P("\n=== pilot contrast SDs (dataset-level, n=4 pilot datasets) ===")
    for k, v in contrasts.items():
        arr = np.array(list(v.values()))
        P(f"  {k:8s} mean={arr.mean():+.4f} sd={arr.std(ddof=1):.4f} vals={ {kk: round(vv,4) for kk,vv in v.items()} }")
    P("\n=== power simulation (2000 sims; family Holm alpha=0.05) ===")
    for fam, tests in tails.items():
        power[fam] = {}
        for N in (20, 22, 24, 26, 28):
            res = simulate_power(tests, N, n_sim=2000, seed=1000 + hash(fam) % 1000)
            power[fam][str(N)] = res
        for t in tests:
            pw = power[fam]["20"][t["name"]]
            pw28 = power[fam]["28"][t["name"]]
            P(f"  {t['name']:8s} sd={t['sd']:.4f} kind={t['kind']:9s} power@N20 holm={pw['power_holm']:.2f} raw={pw['power_raw05']:.2f} | @N28 holm={pw28['power_holm']:.2f}")

    # N recommendation (P2 primary target: H1a_P2, H3a_P2, H3d_P2 min power >= 0.90)
    rec = {}
    targets = ["H1a_P2", "H3a_P2", "H3d_P2"]
    for N in (20, 22, 24, 26, 28):
        pw = {k: power["H1"]["20"][k]["power_holm"] for k in ("H1a_P2",)}
        pw.update({k: power["H3"]["20"][k]["power_holm"] for k in ("H3a_P2", "H3d_P2")})
        p2 = {k: (power["H1"][str(N)][k]["power_holm"] if k.startswith("H1") else power["H3"][str(N)][k]["power_holm"]) for k in targets}
        rec[str(N)] = p2
    P("\nP2 primary-target Holm power by N:", json.dumps(rec))

    out = {"n_realizations": len(rows), "epsilon_diagnostics": eps_diag, "epsilon_freeze": eps_freeze,
           "delta_eq": {"SD_pilot_s3_n1_minus_n0_regret": sd_p1, "SD_pilot_s3_n1_minus_n0_mis": sd_p2,
                        "Delta_eq_regret": deq_p1, "Delta_eq_mis": deq_p2,
                        "per_dataset_regret": h1b_p1, "per_dataset_mis": h1b_p2},
           "contrasts": contrasts, "power": power, "power_targets": rec,
           "table_regret": tab_regret, "table_mis": tab_mis, "pool_oracle": oracle_tab, "em": em_tab,
           "family_share": fam_share, "per_fit_seconds": per_fit, "wall_seconds": {"mean": float(np.mean(wall)), "max": float(np.max(wall)), "sum_h": float(np.sum(wall) / 3600)},
           "mech_effect_pilot": mech_effect, "s13b_backends": {b: backends.count(b) for b in set(backends)}}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
