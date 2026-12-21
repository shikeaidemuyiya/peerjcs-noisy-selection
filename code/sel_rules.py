# -*- coding: utf-8 -*-
"""Selection rules S1-S13b, constrained EM for T, corrected risks, cleanlab wrapper."""
import numpy as np
from scipy.stats import kendalltau


# ---------------------------------------------------------------------------
# T estimation: constrained EM (S9) and symmetric MLE (S10)
# ---------------------------------------------------------------------------
def _project_T(T, diag_min=0.5):
    K = T.shape[0]
    T = np.clip(np.asarray(T, dtype=np.float64), 0.0, None)
    out = np.empty_like(T)
    for k in range(K):
        row = T[k].copy()
        s = row.sum()
        if not np.isfinite(s) or s <= 0:
            row = np.full(K, 1.0 / K)
        else:
            row = row / s
        if row[k] < diag_min:
            off = row.copy()
            off[k] = 0.0
            os_ = off.sum()
            if os_ > 0:
                off = off * ((1.0 - diag_min) / os_)
            else:
                off = np.full(K, (1.0 - diag_min) / (K - 1))
            off[k] = diag_min
            row = off
        row = np.clip(row, 0.0, None)
        row = row / row.sum()
        out[k] = row
    return out


def _loglik_T(Q, y_tilde, T):
    # sum_i log sum_k T[k, y_i] Q[i, k]
    W = T[:, y_tilde].T * Q
    s = W.sum(1)
    return float(np.sum(np.log(np.clip(s, 1e-300, None))))


def fit_T_em(Q, y_tilde, K, max_iter=500, tol=1e-7, diag_min=0.5, n_starts=(0.1, 0.2, 0.3)):
    """Constrained EM (protocol 5.1): diag>=0.5, multi-start, 500 iter, tol 1e-7."""
    Q = np.asarray(Q, dtype=np.float64)
    Q = Q / np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    y_tilde = np.asarray(y_tilde, dtype=np.int64)
    best = None
    for eta0 in n_starts:
        if K > 1:
            T = np.full((K, K), eta0 / (K - 1))
        else:
            T = np.ones((1, 1))
        np.fill_diagonal(T, 1.0 - eta0)
        T = _project_T(T, diag_min)
        prev_ll = _loglik_T(Q, y_tilde, T)
        converged = False
        it = 0
        for it in range(1, max_iter + 1):
            W = T[:, y_tilde].T * Q  # (n, K)
            s = W.sum(1, keepdims=True)
            s = np.where(s > 0, s, 1e-300)
            gamma = W / s
            denom = gamma.sum(0)
            numer = np.zeros((K, K))
            for j in range(K):
                sel = y_tilde == j
                if sel.any():
                    numer[:, j] = gamma[sel].sum(0)
            T_new = numer / np.clip(denom[:, None], 1e-12, None)
            T_new = _project_T(T_new, diag_min)
            ll = _loglik_T(Q, y_tilde, T_new)
            if abs(ll - prev_ll) < tol * (1.0 + abs(ll)) and np.max(np.abs(T_new - T)) < 1e-5:
                T = T_new
                converged = True
                break
            T = T_new
            prev_ll = ll
        ll_final = _loglik_T(Q, y_tilde, T)
        cand = {"T": T, "loglik": ll_final, "converged": converged, "n_iter": it, "start": eta0}
        if best is None or cand["loglik"] > best["loglik"] + 1e-9:
            best = cand
        elif abs(cand["loglik"] - best["loglik"]) <= 1e-9 and cand["converged"] and not best["converged"]:
            best = cand
    T = best["T"]
    finite = bool(np.all(np.isfinite(T)))
    try:
        cond = float(np.linalg.cond(T)) if finite else float("inf")
    except Exception:
        cond = float("inf")
    best.update({"cond": cond, "finite": finite, "ill_conditioned": (not finite) or cond > 1e4})
    return best


def fit_T_sym(Q, y_tilde, K, grid=None):
    """Symmetric-parameterised MLE over eta (T_kk=1-eta, off=eta/(K-1))."""
    Q = np.asarray(Q, dtype=np.float64)
    Q = Q / np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    y_tilde = np.asarray(y_tilde, dtype=np.int64)
    if grid is None:
        grid = np.linspace(0.0, 0.45, 361)
    a = Q[np.arange(len(y_tilde)), y_tilde]
    b = (Q.sum(1) - a) / (K - 1)
    lls = np.array([np.sum(np.log(np.clip((1 - e) * a + e * b, 1e-300, None))) for e in grid])
    eta = float(grid[int(np.argmax(lls))])
    T = np.full((K, K), eta / (K - 1))
    np.fill_diagonal(T, 1.0 - eta)
    return {"T": T, "eta": eta, "loglik": float(lls.max())}


# ---------------------------------------------------------------------------
# Corrected risk
# ---------------------------------------------------------------------------
def corrected_risk(oof_pred, y_tilde, T):
    """oof_pred: (n, C) int predicted labels; y_tilde: (n,). Returns (C,) corrected risks."""
    W = np.linalg.inv(T)
    rowsum = W.sum(1)
    Wy = W[y_tilde]  # (n, K)
    base = rowsum[y_tilde]
    n, C = oof_pred.shape
    picked = Wy[np.arange(n)[:, None], oof_pred]  # (n, C)
    return base.mean() - picked.mean(0)


def corrected_losses(pred, y_tilde, T):
    W = np.linalg.inv(T)
    rowsum = W.sum(1)
    Wy = W[y_tilde]
    ell_corr = rowsum[y_tilde] - Wy[np.arange(len(y_tilde)), pred]
    ell_raw = (pred != y_tilde).astype(np.float64)
    return ell_corr, ell_raw


def corrected_risk_crossfit(oof_pred, y_tilde, fold_list):
    """S9b: per outer fold f use T^((-f)) estimated only from folds != f."""
    n, C = oof_pred.shape
    acc = np.zeros(C)
    total = 0
    for F, T_f in fold_list:
        W = np.linalg.inv(T_f)
        rowsum = W.sum(1)
        Wy = W[y_tilde[F]]
        base = rowsum[y_tilde[F]]
        picked = Wy[np.arange(len(F))[:, None], oof_pred[F]]
        acc += (base.sum() - picked.sum(0))
        total += len(F)
    return acc / total


# ---------------------------------------------------------------------------
# S13a EM-Prune-Select / S13b CL-Select
# ---------------------------------------------------------------------------
def em_prune_mask(Q_ref, y_tilde, T_hat, K):
    """Per-class top-(1-eta_hat_k) self-confidence retention; eta_hat_k = 1 - T_hat[k,k]."""
    keep = np.zeros(len(y_tilde), dtype=bool)
    for j in range(K):
        idx = np.where(y_tilde == j)[0]
        if len(idx) == 0:
            continue
        eta_j = float(np.clip(1.0 - T_hat[j, j], 0.0, 0.95))
        n_keep = int(np.floor((1.0 - eta_j) * len(idx)))
        n_keep = max(1, min(len(idx), n_keep))
        conf = Q_ref[idx, j]
        order = np.argsort(-conf, kind="stable")
        keep[idx[order[:n_keep]]] = True
    return keep


def cl_reimpl_mask(Q_ref, y_tilde, K):
    """Appendix fallback: confident joint (per-class confidence thresholds) + per-class pruning."""
    Q_ref = np.asarray(Q_ref, dtype=np.float64)
    n = len(y_tilde)
    pred = Q_ref.argmax(1)
    maxp = Q_ref.max(1)
    t = np.array([maxp[(y_tilde == k) & (pred == k)].mean() if np.any((y_tilde == k) & (pred == k)) else 1.0
                  for k in range(K)])
    Cjoint = np.zeros((K, K))  # Cjoint[k, j]: confident count for true k among noisy label j
    for j in range(K):
        idx = np.where(y_tilde == j)[0]
        for i in idx:
            k = pred[i]
            if k != j and maxp[i] >= t[k]:
                Cjoint[k, j] += 1
            elif k == j and maxp[i] >= t[k]:
                Cjoint[k, j] += 1
    keep = np.zeros(n, dtype=bool)
    for j in range(K):
        idx = np.where(y_tilde == j)[0]
        if len(idx) == 0:
            continue
        conf_rate = Cjoint[j, j] / max(Cjoint[:, j].sum(), 1.0)
        conf_rate = float(np.clip(conf_rate, 0.05, 1.0))
        n_keep = max(1, int(np.floor(conf_rate * len(idx))))
        conf = Q_ref[idx, j]
        order = np.argsort(-conf, kind="stable")
        keep[idx[order[:n_keep]]] = True
    return keep


def cl_issue_mask(Q_ref, y_tilde, K):
    """S13b: cleanlab confident-learning pruning with appendix reimplementation fallback."""
    try:
        from cleanlab.filter import find_label_issues
        issues = find_label_issues(labels=np.asarray(y_tilde), pred_probs=np.asarray(Q_ref, dtype=np.float64))
        issues = np.asarray(issues, dtype=bool)
        assert issues.shape == (len(y_tilde),)
        return issues, "cleanlab"
    except Exception as e:  # fallback per protocol 4.3
        keep = cl_reimpl_mask(Q_ref, y_tilde, K)
        return ~keep, f"reimpl_fallback:{type(e).__name__}:{str(e)[:80]}"


# ---------------------------------------------------------------------------
# 1-SE family rule (S7)
# ---------------------------------------------------------------------------
def fam_1se_select(pool, fold_acc):
    """pool: list of config dicts; fold_acc: (C, 5). Returns config index."""
    C = len(pool)
    mean_acc = fold_acc.mean(1)
    se = fold_acc.std(1, ddof=1) / np.sqrt(fold_acc.shape[1])
    fams = {}
    for i, c in enumerate(pool):
        fams.setdefault(c["family"], []).append(i)
    champions = []
    for fam, idxs in fams.items():
        best = max(mean_acc[i] for i in idxs)
        thr = best - se[[i for i in idxs][int(np.argmax([mean_acc[i] for i in idxs]))]]
        eligible = [i for i in idxs if mean_acc[i] >= thr - 1e-12]
        pick = min(eligible, key=lambda i: (pool[i]["complexity"], -mean_acc[i]))
        champions.append(pick)
    # across families: highest mean accuracy (tie: simpler)
    return max(champions, key=lambda i: (mean_acc[i], -len(str(pool[i]["complexity"]))))


# ---------------------------------------------------------------------------
# Selection vector for all selectors
# ---------------------------------------------------------------------------
def selection_scores(pool, val_acc, val_nll, fold_acc, fold_nll, oof_pred, y_tilde,
                     T_hat, T_sym, T_true, Q_ref, K, refval_acc, refval_nll,
                     s9b_folds, s11_choice_idx, em_fallback):
    """Return dict selector -> {idx, score (risk-like, lower=better) or None, extra}."""
    C = len(pool)
    out = {}
    # S1 Holdout-Acc
    out["S1"] = {"idx": int(np.argmax(val_acc)), "score": -val_acc.astype(np.float64)}
    # S2 Holdout-NLL
    out["S2"] = {"idx": int(np.argmin(val_nll)), "score": val_nll.astype(np.float64)}
    # S3 CV5-Acc-mean
    m_acc = fold_acc.mean(1)
    out["S3"] = {"idx": int(np.argmax(m_acc)), "score": -m_acc.astype(np.float64)}
    med_acc = np.median(fold_acc, axis=1)
    out["S4"] = {"idx": int(np.argmax(med_acc)), "score": -med_acc.astype(np.float64)}
    m_nll = fold_nll.mean(1)
    out["S5"] = {"idx": int(np.argmin(m_nll)), "score": m_nll.astype(np.float64)}
    srt = np.sort(fold_nll, axis=1)
    trim_nll = srt[:, 1:-1].mean(1)
    out["S6"] = {"idx": int(np.argmin(trim_nll)), "score": trim_nll.astype(np.float64)}
    out["S7"] = {"idx": int(fam_1se_select(pool, fold_acc)), "score": None}
    # S8 NC-ORACLE (true T)
    r8 = corrected_risk(oof_pred, y_tilde, T_true)
    out["S8"] = {"idx": int(np.argmin(r8)), "score": r8}
    # S9 NC-EST
    if em_fallback:
        r9 = corrected_risk(oof_pred, y_tilde, T_sym["T"])
        out["S9"] = {"idx": int(np.argmin(r9)), "score": r9, "used_fallback": True}
    else:
        r9 = corrected_risk(oof_pred, y_tilde, T_hat["T"])
        out["S9"] = {"idx": int(np.argmin(r9)), "score": r9, "used_fallback": False}
    # S9b NC-EST-Cross
    r9b = corrected_risk_crossfit(oof_pred, y_tilde, s9b_folds)
    out["S9b"] = {"idx": int(np.argmin(r9b)), "score": r9b}
    # S10 NC-EST-SYM
    r10 = corrected_risk(oof_pred, y_tilde, T_sym["T"])
    out["S10"] = {"idx": int(np.argmin(r10)), "score": r10}
    # S11 XGB-ES-NoisyVal
    out["S11"] = {"idx": int(s11_choice_idx), "score": None}
    # S12 Oracle-CleanVal
    out["S12"] = {"idx": int(np.argmax(refval_acc)) if refval_acc is not None else -1,
                  "score": -refval_acc.astype(np.float64) if refval_acc is not None else None}
    # S13a EM-Prune-Select
    keep_a = em_prune_mask(Q_ref, y_tilde, T_hat["T"], K)
    ret_acc = np.mean((oof_pred[keep_a] == y_tilde[keep_a][:, None]).astype(np.float64), axis=0)
    out["S13a"] = {"idx": int(np.argmax(ret_acc)), "score": -ret_acc.astype(np.float64),
                   "retained_frac": float(keep_a.mean())}
    # S13b CL-Select
    issues, cl_backend = cl_issue_mask(Q_ref, y_tilde, K)
    keep_b = ~issues
    ret_acc_b = np.mean((oof_pred[keep_b] == y_tilde[keep_b][:, None]).astype(np.float64), axis=0)
    out["S13b"] = {"idx": int(np.argmax(ret_acc_b)), "score": -ret_acc_b.astype(np.float64),
                   "retained_frac": float(keep_b.mean()), "backend": cl_backend}
    return out


def tau_b(score, test_error):
    if score is None:
        return None
    t = kendalltau(score, test_error)
    return float(t.statistic) if np.isfinite(t.statistic) else None
