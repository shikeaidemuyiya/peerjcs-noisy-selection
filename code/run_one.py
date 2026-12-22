# -*- coding: utf-8 -*-
"""Run ONE realization (dataset, scenario, seed) and write an atomic checkpoint JSON."""
import json
import os
import sys
import time
import warnings
import zlib

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

from config import (ROOT, CHECKPOINTS, REF_HGB, POOL, EPS_GRID, parse_scenario, pool_for_level, LEVEL_SIZES)
from noise import realize_noise, _seed
from sel_rules import (fit_T_em, fit_T_sym, corrected_risk, corrected_risk_crossfit,
                       corrected_risk_crossfit as _crc, corrected_losses, selection_scores, tau_b)

PROC = os.environ.get("PEERJCS_PROC_DIR", os.path.join(ROOT, "data", "processed"))
DEFAULT_LEVEL = 0


def load_dataset(name):
    z = np.load(os.path.join(PROC, f"{name}.npz"), allow_pickle=True)
    return z["X"], z["y"].astype(np.int64)


def build_estimator(cfg, seed, K):
    fam, p = cfg["family"], dict(cfg["params"])
    if fam == "HGB":
        return HistGradientBoostingClassifier(
            learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"], max_iter=p["max_iter"],
            min_samples_leaf=p["min_samples_leaf"], early_stopping=p["early_stopping"], random_state=seed)
    if fam == "XGB":
        return XGBClassifier(max_depth=p["max_depth"], n_estimators=p["n_estimators"],
                             learning_rate=p["learning_rate"], subsample=p["subsample"],
                             tree_method=p["tree_method"], n_jobs=1, random_state=seed,
                             eval_metric="logloss" if K == 2 else "mlogloss", verbosity=0)
    if fam == "RF":
        return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                      min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                      n_jobs=1, random_state=seed)
    if fam == "kNN":
        return Pipeline([("scale", StandardScaler()),
                         ("m", KNeighborsClassifier(n_neighbors=p["n_neighbors"], n_jobs=1))])
    if fam == "LR":
        return Pipeline([("scale", StandardScaler()),
                         ("m", LogisticRegression(C=p["C"], max_iter=p["max_iter"], random_state=seed))])
    if fam == "MLP":
        return Pipeline([("scale", StandardScaler()),
                         ("m", MLPClassifier(hidden_layer_sizes=p["hidden_layer_sizes"], alpha=p["alpha"],
                                             solver=p["solver"], max_iter=p["max_iter"],
                                             early_stopping=p["early_stopping"], random_state=seed))])
    raise ValueError(fam)


def ref_hgb(seed):
    return HistGradientBoostingClassifier(
        learning_rate=REF_HGB["learning_rate"], max_leaf_nodes=REF_HGB["max_leaf_nodes"],
        max_iter=REF_HGB["max_iter"], min_samples_leaf=REF_HGB["min_samples_leaf"],
        early_stopping=REF_HGB["early_stopping"], random_state=seed)


def proba_full(model, X, K):
    p = model.predict_proba(X)
    if p.shape[1] == K:
        return p
    out = np.zeros((len(X), K), dtype=np.float64)
    cls = np.asarray(getattr(model, "classes_", np.arange(p.shape[1])), dtype=int)
    out[:, cls] = p
    return out


def nll_of(proba, y):
    p = proba[np.arange(len(y)), y]
    return float(-np.mean(np.log(np.clip(p, 1e-12, None))))


def acc_of(proba, y):
    return float(np.mean(proba.argmax(1) == y))


def ece_of(proba, y, n_bins=10):
    conf = proba.max(1)
    pred = proba.argmax(1)
    acc = (pred == y).astype(np.float64)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def auroc_of(proba, y, K):
    try:
        if K == 2:
            return float(roc_auc_score(y, proba[:, 1]))
        return float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))
    except Exception:
        return None


class Clock:
    def __init__(self):
        self.sec = {}
        self.n = {}

    def add(self, fam, dt):
        self.sec[fam] = self.sec.get(fam, 0.0) + dt
        self.n[fam] = self.n.get(fam, 0) + 1


def _py(o):
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return _py(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def run_realization(dataset, scenario, seed, level=DEFAULT_LEVEL, write=True):
    t_start = time.time()
    X, y = load_dataset(dataset)
    n, d = X.shape
    K = int(y.max()) + 1
    pool = pool_for_level(level)
    C = len(pool)
    mech, eta = parse_scenario(scenario)

    nz = realize_noise(dataset, X, y, seed, scenario)
    sp = nz["splits"]
    pooled = nz["pooled"]
    n_pool = len(pooled)
    y_clean_pool = nz["y_clean_pool"]
    y_pool = nz["y_noisy_pool"]
    T_true = nz["T_true"]
    train, val, test, refval = sp["train"], sp["val"], sp["test"], sp["refval"]
    y_train = y[train].copy()
    y_val = y[val].copy()
    y_noisy_pool_all = y.copy()
    y_noisy_pool_all[pooled] = y_pool
    y_train = y_noisy_pool_all[train]
    y_val = y_noisy_pool_all[val]
    y_test = y[test]
    y_ref = y[refval]
    X_test = X[test]
    X_ref = X[refval]

    clock = Clock()
    # ---------------- holdout fits (train -> val, refval) ----------------
    val_acc = np.zeros(C)
    val_nll = np.zeros(C)
    ref_acc = np.zeros(C)
    ref_nll = np.zeros(C)
    for i, cfg in enumerate(pool):
        t0 = time.time()
        m = build_estimator(cfg, seed, K)
        m.fit(X[train], y_train)
        pv = proba_full(m, X[val], K)
        pr = proba_full(m, X_ref, K)
        clock.add(cfg["family"], time.time() - t0)
        val_acc[i] = acc_of(pv, y_val)
        val_nll[i] = nll_of(pv, y_val)
        ref_acc[i] = acc_of(pr, y_ref)
        ref_nll[i] = nll_of(pr, y_ref)

    # ---------------- CV5 on pooled noisy data ----------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(n_pool), y_pool))
    fold_acc = np.zeros((C, 5))
    fold_nll = np.zeros((C, 5))
    oof_proba = np.zeros((C, n_pool, K), dtype=np.float32)
    for f, (tr_pos, va_pos) in enumerate(folds):
        Xtr, ytr = X[pooled[tr_pos]], y_pool[tr_pos]
        Xva = X[pooled[va_pos]]
        yva = y_pool[va_pos]
        for i, cfg in enumerate(pool):
            t0 = time.time()
            m = build_estimator(cfg, seed, K)
            m.fit(Xtr, ytr)
            p = proba_full(m, Xva, K)
            clock.add(cfg["family"], time.time() - t0)
            fold_acc[i, f] = acc_of(p, yva)
            fold_nll[i, f] = nll_of(p, yva)
            oof_proba[i, va_pos, :] = p.astype(np.float32)
    oof_pred = oof_proba.argmax(2).T.astype(np.int64)  # (n_pool, C)

    # ---------------- EM estimator OOF (fixed HGB, pooled 5 folds) ----------------
    Q_ref = np.zeros((n_pool, K), dtype=np.float64)
    for f, (tr_pos, va_pos) in enumerate(folds):
        t0 = time.time()
        m = ref_hgb(seed)
        m.fit(X[pooled[tr_pos]], y_pool[tr_pos])
        p = proba_full(m, X[pooled[va_pos]], K)
        clock.add("HGB_ref", time.time() - t0)
        Q_ref[va_pos, :] = p

    em = fit_T_em(Q_ref, y_pool, K)
    T_hat = em["T"]
    em_fallback = (not em["converged"]) or em["ill_conditioned"]
    em_sym = fit_T_sym(Q_ref, y_pool, K)
    T_sym_est = em_sym["T"]

    # ---------------- S9b: nested double-holdout estimation of T ----------------
    s9b_folds = []
    s9b_diag = []
    for f, (tr_pos, va_pos) in enumerate(folds):
        rng_inner = np.random.RandomState(_seed("inner", dataset, seed, scenario, f) % (2 ** 31 - 1))
        y_R = y_pool[tr_pos]
        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=int(rng_inner.randint(0, 2 ** 31 - 1)))
        Q_in = np.zeros((len(tr_pos), K), dtype=np.float64)
        for itr, iva in inner_skf.split(np.zeros(len(tr_pos)), y_R):
            t0 = time.time()
            m = ref_hgb(seed + 101 * f)
            m.fit(X[pooled[tr_pos[itr]]], y_R[itr])
            p = proba_full(m, X[pooled[tr_pos[iva]]], K)
            clock.add("HGB_ref", time.time() - t0)
            Q_in[iva, :] = p
        em_f = fit_T_em(Q_in, y_R, K)
        T_f = em_f["T"] if (em_f["converged"] and not em_f["ill_conditioned"]) else fit_T_sym(Q_in, y_R, K)["T"]
        s9b_folds.append((va_pos, T_f))
        s9b_diag.append({"fold": f, "converged": bool(em_f["converged"]), "n_iter": int(em_f["n_iter"]),
                         "cond": float(em_f["cond"]) if np.isfinite(em_f["cond"]) else None,
                         "T_f": T_f.tolist()})

    # ---------------- S11 XGB early stopping on noisy val ----------------
    xgb_idx = [i for i, c in enumerate(pool) if c["family"] == "XGB"]
    s11_best = None
    s11_info = []
    for i in xgb_idx:
        cfg = pool[i]
        p = cfg["params"]
        t0 = time.time()
        m = XGBClassifier(max_depth=p["max_depth"], n_estimators=p["n_estimators"],
                          learning_rate=p["learning_rate"], subsample=p["subsample"],
                          tree_method=p["tree_method"], n_jobs=1, random_state=seed,
                          eval_metric="error" if K == 2 else "merror", early_stopping_rounds=20, verbosity=0)
        m.fit(X[train], y_train, eval_set=[(X[val], y_val)], verbose=False)
        pv = proba_full(m, X[val], K)
        clock.add("XGB", time.time() - t0)
        acc = acc_of(pv, y_val)
        bi = int(getattr(m, "best_iteration", p["n_estimators"] - 1))
        s11_info.append({"cfg": cfg["id"], "val_acc": acc, "best_iteration": bi})
        key = (acc, -p["n_estimators"], -p["max_depth"])
        if s11_best is None or key > s11_best[0]:
            s11_best = (key, i, bi, acc)
    s11_idx, s11_best_iter = s11_best[1], s11_best[2]

    # ---------------- pooled refits (all configs) + S11 refit ----------------
    test_error = np.zeros(C)
    test_nll = np.zeros(C)
    test_ece = np.zeros(C)
    test_auroc = np.full(C, np.nan)
    test_mmp = np.zeros(C)
    train_noisy_acc = np.zeros(C)
    oof_acc = np.zeros(C)
    oof_nll = np.zeros(C)
    for i, cfg in enumerate(pool):
        oof_acc[i] = acc_of(oof_proba[i], y_pool)
        oof_nll[i] = nll_of(oof_proba[i], y_pool)
        t0 = time.time()
        m = build_estimator(cfg, seed, K)
        m.fit(X[pooled], y_pool)
        pt = proba_full(m, X_test, K)
        pptr = proba_full(m, X[pooled], K)
        clock.add(cfg["family"], time.time() - t0)
        test_error[i] = 1.0 - acc_of(pt, y_test)
        test_nll[i] = nll_of(pt, y_test)
        test_ece[i] = ece_of(pt, y_test)
        a = auroc_of(pt, y_test, K)
        if a is not None:
            test_auroc[i] = a
        test_mmp[i] = float(pt.max(1).mean())
        train_noisy_acc[i] = acc_of(pptr, y_pool)

    # S11 refit with early-stopped iteration count on pooled data
    cfg11 = pool[s11_idx]
    p11 = dict(cfg11["params"])
    p11["n_estimators"] = max(1, s11_best_iter + 1)
    t0 = time.time()
    m11 = XGBClassifier(max_depth=p11["max_depth"], n_estimators=p11["n_estimators"],
                        learning_rate=p11["learning_rate"], subsample=p11["subsample"],
                        tree_method=p11["tree_method"], n_jobs=1, random_state=seed,
                        eval_metric="logloss" if K == 2 else "mlogloss", verbosity=0)
    m11.fit(X[pooled], y_pool)
    pt11 = proba_full(m11, X_test, K)
    clock.add("XGB", time.time() - t0)
    s11_test = {"error": float(1.0 - acc_of(pt11, y_test)), "nll": nll_of(pt11, y_test),
                "ece": ece_of(pt11, y_test), "auroc": auroc_of(pt11, y_test, K),
                "mmp": float(pt11.max(1).mean()), "config": cfg11["id"], "n_estimators": p11["n_estimators"]}

    # ---------------- selectors ----------------
    sel = selection_scores(pool, val_acc, val_nll, fold_acc, fold_nll, oof_pred, y_pool,
                           em, em_sym, T_true, Q_ref, K, ref_acc, ref_nll,
                           s9b_folds, s11_idx, em_fallback)

    oracle_idx = int(np.argmin(test_error))
    oracle_error = float(test_error[oracle_idx])
    gaps = train_noisy_acc - (1.0 - test_error)
    q75_gap = float(np.quantile(gaps, 0.75))
    min_nll = float(np.nanmin(test_nll))
    min_ece = float(np.nanmin(test_ece))
    max_auroc = float(np.nanmax(test_auroc)) if np.isfinite(test_auroc).any() else None

    # diagnostics for S9 selected config: NegRate & VIR
    idx9 = sel["S9"]["idx"]
    T9 = T_sym_est if em_fallback else T_hat
    try:
        ell_corr, ell_raw = corrected_losses(oof_pred[:, idx9], y_pool, T9)
        neg_rate = float(np.mean(ell_corr < 0))
        vr = float(np.var(ell_raw))
        vir = float(np.var(ell_corr) / vr) if vr > 0 else None
    except Exception:
        neg_rate, vir = None, None

    sel_out = {}
    for sname, info in sel.items():
        idx = info["idx"]
        if sname == "S11":
            te, tn, tece, tau_, tm = s11_test["error"], s11_test["nll"], s11_test["ece"], s11_test["auroc"], s11_test["mmp"]
            gap_sel = None
            gap_pct = None
            is_mem = None
            score = None
        else:
            te = float(test_error[idx])
            tn = float(test_nll[idx])
            tece = float(test_ece[idx])
            tau_ = float(test_auroc[idx]) if np.isfinite(test_auroc[idx]) else None
            tm = float(test_mmp[idx])
            gap_sel = float(gaps[idx])
            gap_pct = float(np.mean(gaps <= gaps[idx]))
            is_mem = bool(gaps[idx] >= q75_gap)
            score = info.get("score")
        rec = {
            "config": pool[idx]["id"], "family": pool[idx]["family"], "test_error": te,
            "regret": float(te - oracle_error), "test_nll": tn, "nll_regret": float(tn - min_nll),
            "test_ece": tece, "ece_regret": float(tece - min_ece),
            "test_auroc": tau_, "auroc_regret": (float(max_auroc - tau_) if (tau_ is not None and max_auroc is not None) else None),
            "tau_b": tau_b(score, test_error) if score is not None else None,
            "mean_max_prob": tm, "gap": gap_sel, "gap_percentile": gap_pct, "is_memorizer": is_mem,
            "misc": {str(e): bool(te - oracle_error > e) for e in EPS_GRID},
        }
        if sname == "S9":
            rec["used_fallback"] = bool(info.get("used_fallback", False))
        if sname in ("S13a", "S13b"):
            rec["retained_frac"] = info.get("retained_frac")
        if sname == "S13b":
            rec["backend"] = info.get("backend")
        sel_out[sname] = rec

    diag_true = np.diag(T_true)
    diag_hat = np.diag(T_hat)
    em_diag = {
        "converged": bool(em["converged"]), "n_iter": int(em["n_iter"]), "cond": float(em["cond"]) if np.isfinite(em["cond"]) else None,
        "ill_conditioned": bool(em["ill_conditioned"]), "used_fallback_in_S9": bool(em_fallback),
        "T_hat": T_hat.tolist(), "T_true": T_true.tolist(),
        "T_sym_eta": em_sym["eta"], "T_sym": T_sym_est.tolist(),
        "diag_mae": float(np.mean(np.abs(diag_hat - diag_true))),
        "max_abs_err": float(np.max(np.abs(T_hat - T_true))),
        "fro_rel_err": float(np.linalg.norm(T_hat - T_true) / max(np.linalg.norm(T_true), 1e-12)),
        "eta_hat": float(np.mean(1.0 - diag_hat)), "eta_true": float(np.mean(1.0 - diag_true)),
        "eta_sym": float(em_sym["eta"]),
        "neg_rate": neg_rate, "vir": vir,
    }

    fleet = []
    for i, cfg in enumerate(pool):
        fleet.append({"config": cfg["id"], "family": cfg["family"], "test_error": float(test_error[i]),
                      "test_nll": float(test_nll[i]), "test_ece": float(test_ece[i]),
                      "test_auroc": float(test_auroc[i]) if np.isfinite(test_auroc[i]) else None,
                      "mean_max_prob": float(test_mmp[i]), "train_noisy_acc": float(train_noisy_acc[i]),
                      "gap": float(gaps[i]), "val_acc": float(val_acc[i]), "val_nll": float(val_nll[i]),
                      "cv_acc_mean": float(fold_acc[i].mean()), "cv_acc_median": float(np.median(fold_acc[i])),
                      "cv_nll_mean": float(fold_nll[i].mean()), "oof_acc": float(oof_acc[i]),
                      "oof_nll": float(oof_nll[i]), "ref_acc": float(ref_acc[i])})
    # per-config per-fold accuracy for paired analyses
    fleet_fold_acc = fold_acc.tolist()

    record = {
        "dataset": dataset, "scenario": scenario, "mech": mech, "eta": eta, "seed": int(seed), "level": int(level),
        "n": int(n), "d": int(d), "K": int(K), "pool_size": int(C), "n_pool": int(n_pool),
        "n_fits": int(sum(clock.n.values())), "fit_seconds": clock.sec, "fit_counts": clock.n,
        "wall_seconds": float(time.time() - t_start),
        "noise": {"realized_flip_rate_pool": nz["realized_flip_rate"], "T_true": T_true.tolist()},
        "em": em_diag, "s9b": {"per_fold": s9b_diag},
        "pool_oracle": {"config": pool[oracle_idx]["id"], "family": pool[oracle_idx]["family"], "test_error": oracle_error},
        "pool_mean_error": float(np.mean(test_error)),
        "fleet": fleet, "fleet_fold_acc": fleet_fold_acc,
        "selectors": sel_out, "s11": {"info": s11_info, "refit": s11_test, "chosen": pool[s11_idx]["id"]},
        "splits_sizes": {k: int(len(v)) for k, v in sp.items()},
    }
    if write:
        out_dir = os.environ.get("PEERJCS_CHECKPOINT_DIR", os.path.join(CHECKPOINTS, "pilot"))
        os.makedirs(out_dir, exist_ok=True)
        fn = os.path.join(out_dir, f"{dataset}__{scenario}__seed{seed}.json")
        tmp = fn + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_py(record), f, ensure_ascii=False)
        os.replace(tmp, fn)
    return record


if __name__ == "__main__":
    ds, scen, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    lvl = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    rec = run_realization(ds, scen, seed, level=lvl)
    print(json.dumps({"dataset": ds, "scenario": scen, "seed": seed, "n_fits": rec["n_fits"],
                      "wall_s": round(rec["wall_seconds"], 1),
                      "oracle_err": rec["pool_oracle"]["test_error"],
                      "S3_regret": rec["selectors"]["S3"]["regret"],
                      "S9_regret": rec["selectors"]["S9"]["regret"]}, ensure_ascii=False))
