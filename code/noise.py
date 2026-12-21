# -*- coding: utf-8 -*-
"""Frozen stratified splits (v3) and noise generators N0/N1/N2/N3/N3b."""
import os
import zlib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from config import FROZEN, SPLIT_FRACS, SPLIT_ORDER, REF_HGB, parse_scenario


def _seed(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) % (2**31 - 1)


def _largest_remainder(n_k, fracs):
    """Allocate n_k items into len(fracs) parts by largest remainder."""
    exact = [n_k * f for f in fracs]
    base = [int(np.floor(e)) for e in exact]
    rem = n_k - sum(base)
    order = np.argsort([-(exact[i] - base[i]) for i in range(len(fracs))])
    for i in order[:rem]:
        base[i] += 1
    return base


def make_splits(y, seed_key):
    """Stratified split on clean labels: gen 10 / train 50 / val 15 / test 20 / refval 5."""
    rng = np.random.RandomState(_seed("split", seed_key))
    fracs = [SPLIT_FRACS[p] for p in SPLIT_ORDER]
    K = int(y.max()) + 1
    parts = {p: [] for p in SPLIT_ORDER}
    for k in range(K):
        idx = np.where(y == k)[0]
        idx = idx[rng.permutation(len(idx))]
        counts = _largest_remainder(len(idx), fracs)
        start = 0
        for p, c in zip(SPLIT_ORDER, counts):
            parts[p].append(idx[start:start + c])
            start += c
    out = {p: np.sort(np.concatenate(v).astype(np.int64)) for p, v in parts.items()}
    assert sum(len(v) for v in out.values()) == len(y)
    return out


def get_splits(dataset, y, seed):
    """Load frozen splits (or create and freeze them)."""
    path = os.path.join(FROZEN, "splits", f"{dataset}_seed{seed}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {p: z[p] for p in SPLIT_ORDER}
    sp = make_splits(y, f"{dataset}|{seed}")
    tmp = path + ".tmp.npz"
    np.savez(tmp, **sp)
    os.replace(tmp, path)
    return sp


def _flip_to_other(y, mask, K, rng):
    """For indices where mask is True, draw a new label uniformly from the other K-1 classes."""
    y_new = y.copy()
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return y_new
    if K == 2:
        y_new[idx] = 1 - y[idx]
    else:
        offs = rng.randint(1, K, size=len(idx))
        y_new[idx] = (y[idx] + offs) % K
    return y_new


def realize_noise(dataset, X, y, seed, scenario):
    """Return dict with splits, clean/noisy pooled labels, T_true, flip info.

    X: (n, d) float32; y: (n,) int clean labels.
    """
    mech, eta = parse_scenario(scenario)
    K = int(y.max()) + 1
    sp = get_splits(dataset, y, seed)
    pooled = np.sort(np.concatenate([sp["train"], sp["val"]]))
    y_clean_pool = y[pooled].copy()
    rng = np.random.RandomState(_seed("noise", dataset, seed, scenario))

    if mech == "N0":
        y_noisy_pool = y_clean_pool.copy()
    elif mech == "N1":
        mask = rng.rand(len(pooled)) < eta
        y_noisy_pool = _flip_to_other(y_clean_pool, mask, K, rng)
    elif mech == "N2":
        if K == 2:
            # class index 0 -> 1 with prob eta; class 1 never flips
            mask = (y_clean_pool == 0) & (rng.rand(len(pooled)) < eta)
        else:
            # cyclic shift c -> (c+1) mod K with prob eta
            mask = rng.rand(len(pooled)) < eta
        y_noisy_pool = _flip_to_other(y_clean_pool, mask, K, rng)
    elif mech in ("N3", "N3b"):
        gen = sp["gen"]
        y_gen = y[gen].copy()
        if mech == "N3b":
            # noisy generator: gen labels flipped symmetrically w.p. eta
            mask_g = rng.rand(len(gen)) < eta
            y_gen = _flip_to_other(y_gen, mask_g, K, rng)
        ref = HistGradientBoostingClassifier(
            learning_rate=REF_HGB["learning_rate"], max_leaf_nodes=REF_HGB["max_leaf_nodes"],
            max_iter=REF_HGB["max_iter"], min_samples_leaf=REF_HGB["min_samples_leaf"],
            early_stopping=REF_HGB["early_stopping"], random_state=_seed("ref", dataset, seed, scenario) % (2**31 - 1))
        ref.fit(X[gen], y_gen)
        proba = ref.predict_proba(X[pooled])
        # map ref.classes_ to 0..K-1 columns
        p_full = np.zeros((len(pooled), K), dtype=np.float64)
        for ci, cls in enumerate(ref.classes_):
            p_full[:, int(cls)] = proba[:, ci]
        p_true = np.clip(p_full[np.arange(len(pooled)), y_clean_pool], 1e-6, 1.0)
        a = 1.0 - p_true
        s = eta / max(a.mean(), 1e-9)
        p_flip = np.clip(s * a, 0.0, 1.0)
        for _ in range(200):
            m = p_flip.mean()
            if abs(m - eta) < 1e-7:
                break
            s *= eta / max(m, 1e-9)
            p_flip = np.clip(s * a, 0.0, 1.0)
        mask = rng.rand(len(pooled)) < p_flip
        y_noisy_pool = _flip_to_other(y_clean_pool, mask, K, rng)
    else:
        raise ValueError(mech)

    # realized transition matrix on pooled data: T_true[k, j] = P(y_noisy=j | y_clean=k)
    T = np.zeros((K, K), dtype=np.float64)
    for k in range(K):
        sel = y_clean_pool == k
        if sel.sum() > 0:
            for j in range(K):
                T[k, j] = np.mean(y_noisy_pool[sel] == j)
    return {"splits": sp, "pooled": pooled, "y_clean_pool": y_clean_pool,
            "y_noisy_pool": y_noisy_pool, "T_true": T, "mech": mech, "eta": eta,
            "realized_flip_rate": float(np.mean(y_noisy_pool != y_clean_pool))}
