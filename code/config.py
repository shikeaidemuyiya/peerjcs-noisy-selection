# -*- coding: utf-8 -*-
"""Frozen configuration for the peerjcs-noisy-selection project (v4-final.1).

All constants follow the pre-registered protocol (ideation files 11/13/15/17).
"""
import os
import json

ROOT = r"D:\trae-workspace\projects\peerjcs-noisy-selection"
DATA_CACHE = r"D:\trae-workspace\data\openml"
CODE = os.path.join(ROOT, "code")
CONFIGS = os.path.join(ROOT, "configs")
FROZEN = os.path.join(ROOT, "data", "frozen")
RESULTS = os.path.join(ROOT, "results")
CHECKPOINTS = os.path.join(ROOT, "checkpoints")
LOGS = os.path.join(ROOT, "logs")
for _d in (FROZEN, os.path.join(FROZEN, "splits"), os.path.join(FROZEN, "noise"), RESULTS, CHECKPOINTS, LOGS):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Pilot datasets (OpenML, verified 2026-12-21 via OpenML API; NOT in the
# confirmatory candidate list). 4 pilot datasets, n in [500, 10000], d <= 60,
# no missing values.
# ---------------------------------------------------------------------------
PILOT_DATASETS = {
    "wdbc": {"openml_id": 1510, "version": 1, "n": 569, "d": 30, "K": 2, "target": "Class"},
    "kc1": {"openml_id": 1067, "version": 1, "n": 2109, "d": 21, "K": 2, "target": "defects"},
    "mfeat_zernike": {"openml_id": 22, "version": 1, "n": 2000, "d": 47, "K": 10, "target": "class"},
    "texture": {"openml_id": 40499, "version": 1, "n": 5500, "d": 40, "K": 11, "target": "Class"},
}

# Confirmatory candidate list (for Appendix A; metadata probed separately)
CONFIRMATORY_CANDIDATES = {
    "binary": {"credit-g": 31, "breast-w": 15, "diabetes": 37, "heart-statlog": 53, "phoneme": 1489,
               "spambase": 44, "wilt": 40983, "hill-valley": 1479, "churn": 40701, "kr-vs-kp": 3},
    "multiclass": {"vehicle": 54, "segment": 36, "satimage": 182, "optdigits": 28, "mfeat-factors": 12,
                   "cmc": 23, "nursery": 26, "texture": 40499, "vowel": 307, "mfeat-zernike": 22},
}

# ---------------------------------------------------------------------------
# Splits (v3): gen 10% / noisy-train 50% / noisy-val 15% / clean-test 20% / clean-refval 5%
# ---------------------------------------------------------------------------
SPLIT_FRACS = {"gen": 0.10, "train": 0.50, "val": 0.15, "test": 0.20, "refval": 0.05}
SPLIT_ORDER = ["gen", "train", "val", "test", "refval"]

# ---------------------------------------------------------------------------
# Model pool L0 (39 configs, 6 families) and pre-declared pruning ladder L0-L4
# ---------------------------------------------------------------------------
REF_HGB = {"learning_rate": 0.1, "max_leaf_nodes": 31, "max_iter": 200, "min_samples_leaf": 20, "early_stopping": False}

FAMILIES = ["HGB", "XGB", "RF", "kNN", "LR", "MLP"]


def build_pool():
    """Return list of config dicts (id c00..c38) for the full L0 pool."""
    pool = []

    def add(family, params, complexity):
        cid = f"c{len(pool):02d}"
        pool.append({"id": cid, "family": family, "params": params, "complexity": complexity})

    # HGB 12: lr{0.05,0.1} x leaves{15,31,63} x iter{100,300}
    for lr in (0.05, 0.1):
        for leaves in (15, 31, 63):
            for it in (100, 300):
                add("HGB", {"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": it,
                            "min_samples_leaf": 20, "early_stopping": False},
                    (it, lr, leaves))
    # XGB 6: depth{2,4,6} x est{100,300}
    for depth in (2, 4, 6):
        for ne in (100, 300):
            add("XGB", {"max_depth": depth, "n_estimators": ne, "learning_rate": 0.1,
                        "subsample": 0.8, "tree_method": "hist", "n_jobs": 1},
                (ne, depth))
    # RF 8: depth{None,10} x leaf{1,5} x max_features{'sqrt',0.5}
    for depth in (None, 10):
        for leaf in (1, 5):
            for mf in ("sqrt", 0.5):
                add("RF", {"n_estimators": 200, "max_depth": depth, "min_samples_leaf": leaf,
                           "max_features": mf, "n_jobs": 1},
                    (999 if depth is None else depth, leaf, 0 if mf == "sqrt" else 1))
    # kNN 5: k{1,3,5,15,31}
    for k in (1, 3, 5, 15, 31):
        add("kNN", {"n_neighbors": k}, (-k,))
    # LR 4: C{0.01,0.1,1,10}
    for C in (0.01, 0.1, 1.0, 10.0):
        add("LR", {"C": C, "max_iter": 2000}, (C,))
    # MLP 4: hidden{(64,),(64,32)} x alpha{1e-3,1e-1}
    for hid in ((64,), (64, 32)):
        for alpha in (1e-3, 1e-1):
            add("MLP", {"hidden_layer_sizes": hid, "alpha": alpha, "solver": "adam",
                        "max_iter": 100, "early_stopping": False},
                (len(hid), -alpha))
    return pool


POOL = build_pool()
assert len(POOL) == 39, len(POOL)


def pool_for_level(level):
    """Pre-declared pruning ladder: L0 39 -> L1 37 -> L2 33 -> L3 28 -> L4 24."""
    lv = int(level)
    out = []
    for c in POOL:
        f, p = c["family"], c["params"]
        if lv >= 1 and f == "MLP" and p["hidden_layer_sizes"] != (64,):
            continue
        if lv >= 2 and f == "HGB" and p["max_leaf_nodes"] == 63:
            continue
        if lv >= 3 and f == "XGB" and p["n_estimators"] != 100:
            continue
        if lv >= 3 and f == "RF" and p["max_depth"] is None and p["min_samples_leaf"] == 1:
            continue
        if lv >= 4 and f == "kNN" and p["n_neighbors"] in (3, 5):
            continue
        if lv >= 4 and f == "LR" and p["C"] in (0.1, 10.0):
            continue
        out.append(c)
    return out


LEVEL_SIZES = {lv: len(pool_for_level(lv)) for lv in range(5)}
assert LEVEL_SIZES == {0: 39, 1: 37, 2: 33, 3: 28, 4: 24}, LEVEL_SIZES


def fits_per_realization(n_configs):
    """Exact fit count per realization for a pool of size n_configs.

    holdout n_configs + CV5 5*n_configs + pooled refits n_configs (pool oracle / selected test eval)
    + EM estimator OOF 5 + S9b inner reference 20 + S11 XGB-ES 6 + S11 refit 1
    = 7*n_configs + 32
    """
    return 7 * n_configs + 32


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
PILOT_SCENARIOS = ["N0", "N1_0.2", "N2_0.2", "N3b_0.2"]
PILOT_SEEDS = [0, 1]
PILOT_ETA = {"N1_0.2": 0.2, "N2_0.2": 0.2, "N3b_0.2": 0.2}

# Confirmatory design (decision record 23 / protocol v4 section 3):
# 20 frozen primary datasets x 12 scenarios x 10 seeds = 2400 realizations, L0 pool (39 configs).
CONFIRMATORY_SCENARIOS = ["N0",
                          "N1_0.1", "N1_0.2", "N1_0.3",
                          "N2_0.1", "N2_0.2", "N2_0.3",
                          "N3_0.1", "N3_0.2", "N3_0.3",
                          "N3b_0.2", "N3b_0.3"]
CONFIRMATORY_SEEDS = list(range(10))
assert len(CONFIRMATORY_SCENARIOS) == 12

# Budget cap (decision record 23, option A): can be overridden by env var
B_MAX_CPU_H = float(os.environ.get("PEERJCS_B_MAX_CPU_H", "750"))
N_TOTAL_REALIZATIONS = 20 * 12 * 10  # 2400 confirmatory realizations

EPS_GRID = [0.005, 0.01, 0.02, 0.03]
EPS_NEARTIE_THRESHOLD = 0.15
SME_P1 = 0.010
SME_P2 = 0.10


def parse_scenario(scen):
    """'N2_0.2' -> ('N2', 0.2); 'N0' -> ('N0', 0.0)."""
    if scen == "N0":
        return "N0", 0.0
    mech, eta = scen.split("_")
    return mech, float(eta)


def dump_json_configs():
    """Write the frozen config snapshots to configs/ (audit trail)."""
    os.makedirs(CONFIGS, exist_ok=True)
    snap = {
        "datasets_pilot.json": PILOT_DATASETS,
        "noise.json": {"pilot_scenarios": PILOT_SCENARIOS, "pilot_seeds": PILOT_SEEDS,
                       "eta": PILOT_ETA,
                       "mechanisms": {
                           "N0": "clean",
                           "N1": "symmetric uniform: flip w.p. eta to uniform among K-1 other classes",
                           "N2": "class-asymmetric: binary 1->2 w.p. eta (2 not flipped); multiclass cyclic c->(c+1)%K w.p. eta",
                           "N3": "instance-dependent with clean gen ref model (HGB fixed config)",
                           "N3b": "instance-dependent with noisy gen ref model (gen labels flipped symmetrically w.p. eta)",
                       },
                       "ref_hgb": REF_HGB},
        "pool.json": {"pool": POOL, "levels": {str(lv): [c["id"] for c in pool_for_level(lv)] for lv in range(5)},
                      "level_sizes": LEVEL_SIZES,
                      "fits_per_realization": {str(lv): fits_per_realization(LEVEL_SIZES[lv]) for lv in range(5)}},
        "selectors.json": {"S1": "Holdout-Acc", "S2": "Holdout-NLL", "S3": "CV5-Acc-mean", "S4": "CV5-Acc-median",
                            "S5": "CV5-NLL-mean", "S6": "CV5-NLL-trim20", "S7": "CV5-Acc-Fam1SE", "S8": "NC-ORACLE",
                            "S9": "NC-EST", "S9b": "NC-EST-Cross", "S10": "NC-EST-SYM", "S11": "XGB-ES-NoisyVal",
                            "S12": "Oracle-CleanVal", "S13a": "EM-Prune-Select", "S13b": "CL-Select"},
        "analysis_plan.json": {"eps_grid": EPS_GRID, "eps_neartie_threshold": EPS_NEARTIE_THRESHOLD,
                               "sme_p1": SME_P1, "sme_p2": SME_P2, "b_max_cpu_h": B_MAX_CPU_H,
                               "n_total_realizations": N_TOTAL_REALIZATIONS,
                               "split_fracs": SPLIT_FRACS,
                               "seed_confirmatory_default_N": 20, "N_max": 28, "seeds": 10},
    }
    for fn, obj in snap.items():
        with open(os.path.join(CONFIGS, fn), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
