# -*- coding: utf-8 -*-
"""G4 supportive analyses (protocol v4 Section 3.7 items 2 and 3).

(A) Linear mixed models (supportive only):
    nested random intercepts per protocol: (1|dataset) + (1|dataset:scenario) + realization-level,
    fixed effects as in the hypothesis table, ML fit, LRT for the term of interest, Wald 95% CI.
    Protocol fallback: do NOT re-tune or change structure; if a model fails to converge, is singular,
    hits a variance boundary, or yields anomalous SEs, record a failure note and report descriptively.
    Notes: statsmodels MixedLM cannot specify heteroscedastic selector residuals, and Satterthwaite
    degrees of freedom are not implemented for MixedLM -> normal-approximation CIs are reported,
    both logged as deviations. Dataset-level tests remain the sole confirmatory basis.

(B) Two-part reporting for MisSel (P2 contrasts):
    (i) logistic model for MisSel at realisation level with cluster-robust SE (clustered by dataset);
    (ii) conditional regret model among MisSel = 1: dataset-level conditional mean difference with
         bootstrap 95% CI (10,000 resamples of datasets, fixed seed).
    The two parts are reported separately and never merged into a single p-value narrative.

Outputs: results/confirmatory_supportive.json, results/confirmatory_supportive_summary.txt
"""
import json
import os
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2, norm

from config import ROOT, RESULTS

JSONL = os.path.join(RESULTS, "confirmatory_realizations.jsonl")
OUT_JSON = os.path.join(RESULTS, "confirmatory_supportive.json")
OUT_TXT = os.path.join(RESULTS, "confirmatory_supportive_summary.txt")

EPS_KEY = "0.01"
N0 = ["N0"]
HIGH_N1 = ["N1_0.2", "N1_0.3"]
HIGH_N = ["N2_0.2", "N2_0.3", "N3_0.2", "N3_0.3"]
SEEDS = list(range(10))
N_BOOT = 10000
BOOT_SEED = 20261226
ALPHA = 0.05


def load_rows():
    with open(JSONL, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _metric(r, sel, metric):
    s = r["selectors"][sel]
    if metric == "regret":
        return s["regret"]
    if metric == "mis":
        return 1.0 if s["misc"][EPS_KEY] else 0.0
    if metric == "mmp":
        return s["mean_max_prob"]
    raise KeyError(metric)


def _boot_ci(d, seed, n_boot=N_BOOT):
    d = np.asarray(d, float)
    n = len(d)
    if n == 0:
        return None
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2])
    return [float(lo), float(hi)]


# ---------------------------------------------------------------------------
# LMM
# ---------------------------------------------------------------------------
def _single_df(rows, sel, scen_pred, cond_name, cond_fn, metric):
    rec = []
    for r in rows:
        if scen_pred(r["scenario"]):
            rec.append({"dataset": r["dataset"], "scenario": r["scenario"],
                        "ds_scen": f'{r["dataset"]}|{r["scenario"]}',
                        cond_name: int(cond_fn(r["scenario"])),
                        "y": _metric(r, sel, metric)})
    return pd.DataFrame(rec)


def _pair_df(rows, selA, selB, scen_pred, noisy_fn, metric):
    rec = []
    for r in rows:
        if scen_pred(r["scenario"]):
            for sel in (selA, selB):
                rec.append({"dataset": r["dataset"], "scenario": r["scenario"],
                            "ds_scen": f'{r["dataset"]}|{r["scenario"]}',
                            "real": f'{r["dataset"]}|{r["scenario"]}|{r["seed"]}',
                            "sel": sel, "isA": 1.0 if sel == selA else 0.0,
                            "noisy": int(noisy_fn(r["scenario"])),
                            "y": _metric(r, sel, metric)})
    return pd.DataFrame(rec)


def _fit_mixedlm(df, formula, groups_col, vc_formula):
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try:
            m = smf.mixedlm(formula, df, groups=df[groups_col], vc_formula=vc_formula)
            res = m.fit(reml=False)
        except Exception as e:
            return None, [f"EXC: {type(e).__name__}: {e}"], False, True  # res, warnings, converged, error
        wmsgs = [str(w.message) for w in ws]
    boundary = any("boundary" in m.lower() for m in wmsgs)
    return res, wmsgs, bool(res.converged), (not bool(res.converged)) or boundary


def fit_lmm_spec(rows, spec, metric):
    """spec: dict(kind='single'|'pair'|'interaction', ...)"""
    if spec["kind"] == "single":
        df = _single_df(rows, spec["sel"], spec["pred"], spec["cond"], spec["cond_fn"], metric)
        groups_col = "dataset"
        vc = {"ds_scen": "0+C(ds_scen)"}
        full_formula = f"y ~ {spec['cond']}"
        reduced_formula = "y ~ 1"
        test_term = spec["cond"]
    elif spec["kind"] == "pair":
        df = _pair_df(rows, spec["selA"], spec["selB"], spec["pred"], lambda sc: False, metric)
        groups_col = "real"
        vc = {"dataset": "0+C(dataset)", "ds_scen": "0+C(ds_scen)"}
        full_formula = "y ~ isA"
        reduced_formula = "y ~ 1"
        test_term = "isA"
    elif spec["kind"] == "interaction":
        df = _pair_df(rows, spec["selA"], spec["selB"], spec["pred"], spec["noisy_fn"], metric)
        groups_col = "real"
        vc = {"dataset": "0+C(dataset)", "ds_scen": "0+C(ds_scen)"}
        full_formula = "y ~ isA * noisy"
        reduced_formula = "y ~ isA + noisy"
        test_term = "isA:noisy"
    else:
        raise ValueError(spec["kind"])
    res, wmsgs, conv, bad = _fit_mixedlm(df, full_formula, groups_col, vc)
    out = {"formula": full_formula, "n_obs": int(len(df)), "test_term": test_term,
           "warnings": wmsgs[:6]}
    if res is None:
        out.update({"status": "failed_error", "failure_note": "; ".join(wmsgs[:3])})
        return out
    fe = {k: float(v) for k, v in res.fe_params.items()}
    bse = {k: float(v) for k, v in res.bse.items()}
    anomalous_se = (not all(np.isfinite(v) for v in bse.values())) or any(abs(v) > 1e5 for v in bse.values())
    boundary_warn = any("boundary" in m.lower() for m in wmsgs)
    reasons = []
    if not conv:
        reasons.append("not_converged")
    if boundary_warn:
        reasons.append("boundary_warning")
    if anomalous_se:
        reasons.append("anomalous_se")
    out.update({"status": "ok" if not reasons else "failed_" + "_".join(reasons),
                "failure_note": "; ".join(reasons) if reasons else None,
                "converged": conv, "fe_params": fe, "bse": bse,
                "vcomp": [float(v) for v in np.asarray(res.vcomp).ravel()] if hasattr(res, "vcomp") else None})
    if test_term in fe:
        est = fe[test_term]; se = bse[test_term]
        out["estimate"] = est; out["se"] = se
        out["wald_ci95"] = [est - norm.ppf(0.975) * se, est + norm.ppf(0.975) * se]
    # LRT (full vs reduced)
    res0, wmsgs0, conv0, bad0 = _fit_mixedlm(df, reduced_formula, groups_col, vc)
    if res0 is None:
        out["lrt_p"] = None
        out["lrt_note"] = "reduced model failed: " + "; ".join(wmsgs0[:2])
    else:
        lr = max(0.0, 2.0 * (float(res.llf) - float(res0.llf)))
        out["lrt_stat"] = float(lr)
        out["lrt_p"] = float(chi2.sf(lr, 1))
        out["reduced_converged"] = conv0
        out["reduced_warnings"] = wmsgs0[:3]
    return out


def build_lmm_specs():
    specs = {}
    for metric_tag, metric in (("P1", "regret"), ("P2", "mis")):
        specs[f"H1a_{metric_tag}"] = {"kind": "single", "sel": "S3", "cond": "noisy",
                                     "pred": lambda sc: sc in N0 or sc in HIGH_N,
                                     "cond_fn": lambda sc: sc in HIGH_N, "metric": metric}
        specs[f"H1b_{metric_tag}"] = {"kind": "single", "sel": "S3", "cond": "noisy",
                                     "pred": lambda sc: sc in N0 or sc in HIGH_N1,
                                     "cond_fn": lambda sc: sc in HIGH_N1, "metric": metric}
        specs[f"H1c_{metric_tag}"] = {"kind": "single", "sel": "S3", "cond": "n23",
                                     "pred": lambda sc: sc in HIGH_N or sc in HIGH_N1,
                                     "cond_fn": lambda sc: sc in HIGH_N, "metric": metric}
        for sel, tag in (("S9", "H3a"), ("S8", "H3b"), ("S13b", "H3d")):
            specs[f"{tag}_{metric_tag}"] = {"kind": "pair", "selA": sel, "selB": "S3",
                                            "pred": lambda sc: sc in HIGH_N, "metric": metric}
        specs[f"H4a_{metric_tag}"] = {"kind": "pair", "selA": "S4", "selB": "S3",
                                     "pred": lambda sc: sc in HIGH_N1, "metric": metric}
        specs[f"H4b_{metric_tag}"] = {"kind": "pair", "selA": "S4", "selB": "S3",
                                     "pred": lambda sc: sc in HIGH_N, "metric": metric}
    for tag, metric in (("H2_P1", "regret"), ("H2_P2", "mis"), ("H2_mech", "mmp")):
        specs[tag] = {"kind": "interaction", "selA": "S5", "selB": "S3",
                      "noisy_fn": lambda sc: sc in HIGH_N,
                      "pred": lambda sc: sc == "N0" or sc in HIGH_N, "metric": metric}
    return specs


# ---------------------------------------------------------------------------
# Two-part MisSel models
# ---------------------------------------------------------------------------
def _logit_cluster(df, formula, term):
    try:
        res = smf.glm(formula, data=df, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": df["dataset"].values})
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    out = {"formula": formula, "n_obs": int(len(df)), "term": term}
    if term not in res.params.index:
        out["error"] = f"term {term} not found in {list(res.params.index)}"
        return out
    b = float(res.params[term]); se = float(res.bse[term])
    ci = res.conf_int().loc[term].astype(float).tolist()
    out.update({"coef": b, "se": se, "or": float(np.exp(b)), "or_ci95": [float(np.exp(ci[0])), float(np.exp(ci[1]))],
                "z": float(res.tvalues[term]), "p": float(res.pvalues[term]),
                "params": {k: float(v) for k, v in res.params.items()}})
    return out


def _cond_diff(ds_A, ds_B, seed):
    dss = sorted(set(ds_A) & set(ds_B))
    if not dss:
        return None
    d = np.array([ds_A[k] - ds_B[k] for k in dss], float)
    a = np.array([ds_A[k] for k in dss], float)
    b = np.array([ds_B[k] for k in dss], float)
    ci = _boot_ci(d, seed)
    return {"n_datasets": len(dss), "mean_A": float(a.mean()), "mean_B": float(b.mean()),
            "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
            "boot_ci95": ci, "per_dataset_diff": {k: float(ds_A[k] - ds_B[k]) for k in dss}}


def two_part_spec(rows, name, seed):
    """Return logistic + conditional regret for the P2 contrast."""
    if name in ("H1a_P2", "H1b_P2", "H1c_P2"):
        if name == "H1a_P2":
            pred = lambda sc: sc in N0 or sc in HIGH_N
            cf = lambda sc: sc in HIGH_N
            cond = "noisy"
        elif name == "H1b_P2":
            pred = lambda sc: sc in N0 or sc in HIGH_N1
            cf = lambda sc: sc in HIGH_N1
            cond = "noisy"
        else:
            pred = lambda sc: sc in HIGH_N or sc in HIGH_N1
            cf = lambda sc: sc in HIGH_N
            cond = "n23"
        rec = []
        for r in rows:
            if pred(r["scenario"]):
                s = r["selectors"]["S3"]
                rec.append({"dataset": r["dataset"], "scenario": r["scenario"], "seed": r["seed"],
                            cond: int(cf(r["scenario"])),
                            "mis": 1.0 if s["misc"][EPS_KEY] else 0.0, "regret": s["regret"]})
        df = pd.DataFrame(rec)
        logit = _logit_cluster(df, f"mis ~ {cond}", cond)
        # conditional regret among MisSel=1: arm A (cond=1) vs arm B (cond=0)
        A, B = defaultdict(list), defaultdict(list)
        nA, nB = 0, 0
        for r in rows:
            if pred(r["scenario"]):
                s = r["selectors"]["S3"]
                if s["misc"][EPS_KEY]:
                    if cf(r["scenario"]):
                        A[r["dataset"]].append(s["regret"]); nA += 1
                    else:
                        B[r["dataset"]].append(s["regret"]); nB += 1
        dsA = {k: float(np.mean(v)) for k, v in A.items()}
        dsB = {k: float(np.mean(v)) for k, v in B.items()}
        cond_res = _cond_diff(dsA, dsB, seed)
        if cond_res is not None:
            cond_res.update({"n_mis_A": nA, "n_mis_B": nB, "n_datasets_A": len(A), "n_datasets_B": len(B)})
        return {"logistic": logit, "conditional_regret": cond_res}
    if name == "H2_P2":
        rec = []
        for r in rows:
            if r["scenario"] == "N0" or r["scenario"] in HIGH_N:
                for sel in ("S5", "S3"):
                    s = r["selectors"][sel]
                    rec.append({"dataset": r["dataset"], "scenario": r["scenario"], "sel": sel,
                                "isA": 1.0 if sel == "S5" else 0.0,
                                "noisy": int(r["scenario"] in HIGH_N),
                                "mis": 1.0 if s["misc"][EPS_KEY] else 0.0, "regret": s["regret"]})
        df = pd.DataFrame(rec)
        term = "isA:noisy"
        logit = _logit_cluster(df, "mis ~ isA * noisy", term)
        A, B = defaultdict(list), defaultdict(list)
        for r in rows:
            if r["scenario"] == "N0" or r["scenario"] in HIGH_N:
                vals = []
                for sel in ("S5", "S3"):
                    s = r["selectors"][sel]
                    if s["misc"][EPS_KEY]:
                        vals.append((sel, s["regret"]))
                if len(vals) == 2:
                    diff = vals[0][1] - vals[1][1]  # S5 - S3
                    if r["scenario"] in HIGH_N:
                        A[r["dataset"]].append(diff)
                    else:
                        B[r["dataset"]].append(diff)
        dsA = {k: float(np.mean(v)) for k, v in A.items()}
        dsB = {k: float(np.mean(v)) for k, v in B.items()}
        cond_res = _cond_diff(dsA, dsB, seed)
        if cond_res is not None:
            cond_res.update({"note": "conditional interaction among realisations where both S5 and S3 are MisSel=1",
                             "n_datasets_high": len(A), "n_datasets_N0": len(B)})
        return {"logistic": logit, "conditional_regret": cond_res}
    # selector-pair contrasts: H3a/H3b/H3d/H4a/H4b
    cfg = {"H3a_P2": ("S9", "S3", HIGH_N), "H3b_P2": ("S8", "S3", HIGH_N),
           "H3d_P2": ("S13b", "S3", HIGH_N), "H4a_P2": ("S4", "S3", HIGH_N1),
           "H4b_P2": ("S4", "S3", HIGH_N)}
    selA, selB, scens = cfg[name]
    rec = []
    for r in rows:
        if r["scenario"] in scens:
            for sel in (selA, selB):
                s = r["selectors"][sel]
                rec.append({"dataset": r["dataset"], "scenario": r["scenario"], "sel": sel,
                            "isA": 1.0 if sel == selA else 0.0,
                            "mis": 1.0 if s["misc"][EPS_KEY] else 0.0, "regret": s["regret"]})
    df = pd.DataFrame(rec)
    term = "isA"
    logit = _logit_cluster(df, "mis ~ isA", term)
    A, B = defaultdict(list), defaultdict(list)
    for r in rows:
        if r["scenario"] in scens:
            for sel, store in ((selA, A), (selB, B)):
                s = r["selectors"][sel]
                if s["misc"][EPS_KEY]:
                    store[r["dataset"]].append(s["regret"])
    dsA = {k: float(np.mean(v)) for k, v in A.items()}
    dsB = {k: float(np.mean(v)) for k, v in B.items()}
    cond_res = _cond_diff(dsA, dsB, seed)
    if cond_res is not None:
        cond_res.update({"n_mis_A": int(sum(len(v) for v in A.values())),
                         "n_mis_B": int(sum(len(v) for v in B.values())),
                         "n_datasets_A": len(A), "n_datasets_B": len(B)})
    return {"logistic": logit, "conditional_regret": cond_res}


# ---------------------------------------------------------------------------
# overall two-part descriptive table
# ---------------------------------------------------------------------------
def overall_two_part(rows):
    out = {}
    sels = ["S3", "S4", "S5", "S8", "S9", "S13b"]
    for sc in sorted(set(r["scenario"] for r in rows)):
        sub = [r for r in rows if r["scenario"] == sc]
        d = {}
        for s in sels:
            mis = [r["selectors"][s]["misc"][EPS_KEY] for r in sub]
            regs = [r["selectors"][s]["regret"] for r in sub if r["selectors"][s]["misc"][EPS_KEY]]
            d[s] = {"mis_rate": float(np.mean(mis)), "n_mis": int(sum(mis)),
                    "cond_regret_mean": float(np.mean(regs)) if regs else None,
                    "cond_regret_median": float(np.median(regs)) if regs else None}
        out[sc] = d
    return out


def main():
    rows = load_rows()
    lines = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        lines.append(s)
        print(s, flush=True)

    P(f"n_rows={len(rows)}; supportive analyses only (dataset-level tests remain confirmatory)")

    # ---------------- LMM ----------------
    specs = build_lmm_specs()
    lmm = {}
    P("\n=== Supportive LMM (realisation level; ML; LRT; Wald 95% CI) ===")
    for i, (name, spec) in enumerate(specs.items()):
        r = fit_lmm_spec(rows, spec, spec["metric"])
        lmm[name] = r
        if "estimate" in r:
            P(f"{name:8s} status={r['status']:38s} n={r['n_obs']:5d} est={r['estimate']:+.5f} "
              f"se={r['se']:.5f} CI=[{r['wald_ci95'][0]:+.5f},{r['wald_ci95'][1]:+.5f}] "
              f"LRT={r.get('lrt_stat', float('nan')):.3f} p={r.get('lrt_p') if r.get('lrt_p') is None else format(r['lrt_p'], '.4g')}")
        else:
            P(f"{name:8s} status={r['status']:38s} n={r['n_obs']:5d} note={r.get('failure_note')}")
    ok = [k for k, v in lmm.items() if v["status"] == "ok"]
    failed = [k for k, v in lmm.items() if v["status"] != "ok"]
    P(f"\nLMM status: ok={len(ok)} failed={len(failed)} ({failed})")
    P("Structural notes (logged as deviations): (i) heteroscedastic selector residuals cannot be specified in "
      "statsmodels MixedLM (homoscedastic residual used); (ii) Satterthwaite df not implemented for MixedLM -> "
      "normal-approximation CI reported; (iii) per protocol fallback, failed/boundary/singular models were not "
      "re-tuned or re-specified and are descriptive only; dataset-level Wilcoxon + BCa + wild cluster bootstrap "
      "remain the sole confirmatory basis.")

    # ---------------- Two-part ----------------
    P("\n=== Two-part reporting for MisSel (P2 contrasts) ===")
    p2_names = ["H1a_P2", "H1b_P2", "H1c_P2", "H2_P2", "H3a_P2", "H3b_P2", "H3d_P2", "H4a_P2", "H4b_P2"]
    two_part = {}
    for i, name in enumerate(p2_names):
        tp = two_part_spec(rows, name, BOOT_SEED + 31 * i)
        two_part[name] = tp
        lg = tp["logistic"]
        cr = tp["conditional_regret"]
        if "error" in lg:
            P(f"{name:8s} logistic ERROR {lg['error']}")
        else:
            P(f"{name:8s} logistic: OR={lg['or']:.3f} CI=[{lg['or_ci95'][0]:.3f},{lg['or_ci95'][1]:.3f}] "
              f"coef={lg['coef']:+.3f} se={lg['se']:.3f} p={lg['p']:.4g} n={lg['n_obs']}")
        if cr is not None:
            P(f"          conditional regret (MisSel=1): n_ds={cr['n_datasets']} meanA={cr['mean_A']:.4f} "
              f"meanB={cr['mean_B']:.4f} diff={cr['mean_diff']:+.4f} CI=[{cr['boot_ci95'][0]:+.4f},{cr['boot_ci95'][1]:+.4f}] "
              f"median_diff={cr['median_diff']:+.4f}"
              + (f" n_mis_A={cr.get('n_mis_A')} n_mis_B={cr.get('n_mis_B')}" if "n_mis_A" in cr else ""))
        else:
            P(f"          conditional regret: no overlapping datasets")

    tp_overall = overall_two_part(rows)
    P("\n=== Overall two-part descriptive: MisSel rate | conditional mean/median regret among MisSel=1 ===")
    for sc in sorted(tp_overall):
        P(f"{sc:8s} " + " ".join(
            f"{s}:{tp_overall[sc][s]['mis_rate']:.2f}|"
            f"{(tp_overall[sc][s]['cond_regret_mean'] if tp_overall[sc][s]['cond_regret_mean'] is not None else float('nan')):.4f}"
            for s in ("S3", "S4", "S5", "S8", "S9", "S13b")))

    out = {"note": "supportive analyses only; dataset-level tests in confirmatory_analysis.json are confirmatory",
           "lmm": lmm, "lmm_ok": ok, "lmm_failed": failed,
           "two_part": two_part, "two_part_overall": tp_overall,
           "deviations": [
               "LMM heteroscedastic selector residuals not specifiable in statsmodels MixedLM; homoscedastic residual used descriptively.",
               "LMM Satterthwaite df not implemented for MixedLM; normal-approximation Wald CIs reported.",
               "Failed/boundary/singular LMMs were not re-tuned or re-specified (protocol fallback); descriptive only.",
               "Conditional regret part uses dataset-level conditional mean difference among MisSel=1 with 10,000-resample bootstrap CI (protocol allows conditional mean difference or median/rank regression).",
           ]}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("WROTE", OUT_JSON, OUT_TXT, flush=True)


if __name__ == "__main__":
    main()
