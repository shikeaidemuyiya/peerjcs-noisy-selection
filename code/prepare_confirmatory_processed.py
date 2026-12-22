# -*- coding: utf-8 -*-
"""Prepare confirmatory datasets (20 primary, frozen in G1) as processed npz.

Only preprocessing: verify cached parquet SHA256 against the frozen G1 record,
one-hot encode categoricals (OneHotEncoder, handle_unknown='ignore'), encode labels
in sorted class order, assert n / d_used / K / class counts against the frozen record.
NO model fitting and NO noise injection happen here.

Output: data/processed_confirmatory/{name}.npz + {name}.json and
        data/frozen/confirmatory_processed_manifest.json
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from config import ROOT, FROZEN

PROC = os.path.join(ROOT, "data", "processed_confirmatory")
os.makedirs(PROC, exist_ok=True)
FREEZE = os.path.join(FROZEN, "confirmatory_datasets_frozen.json")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_arrays(X, y):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int16).tobytes())
    return h.hexdigest()


def process(rec):
    name, did = rec["name"], rec["openml_id"]
    pq = rec["parquet_path"]
    if not os.path.exists(pq):
        raise FileNotFoundError(pq)
    got = sha256_file(pq)
    if got != rec["parquet_sha256"]:
        raise RuntimeError(f"{name}: parquet sha256 mismatch {got} != {rec['parquet_sha256']}")
    df = pd.read_parquet(pq)
    tgt = rec["target"]
    if tgt not in df.columns:
        cands = [c for c in df.columns if c.lower() == tgt.lower()]
        if not cands:
            raise RuntimeError(f"{name}: target {tgt} not found")
        tgt = cands[0]
    X = df.drop(columns=[tgt]).copy()
    y_raw = df[tgt]
    if X.isna().any().any() or y_raw.isna().any():
        raise RuntimeError(f"{name}: missing values present")
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    parts, names = [], []
    if num_cols:
        parts.append(X[num_cols].to_numpy(dtype=np.float32))
        names += [str(c) for c in num_cols]
    if cat_cols:
        Xc = X[cat_cols].astype(str)
        oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        parts.append(oh.fit_transform(Xc).astype(np.float32))
        names += [f"oh_{c}" for c in oh.get_feature_names_out(cat_cols)]
    Xmat = np.concatenate(parts, axis=1).astype(np.float32) if len(parts) > 1 else parts[0].astype(np.float32)
    classes = np.sort(pd.unique(y_raw))
    y = pd.Categorical(y_raw, categories=classes).codes.astype(np.int16)
    K = len(classes)
    assert int(Xmat.shape[0]) == int(rec["n"]), (name, Xmat.shape, rec["n"])
    assert int(Xmat.shape[1]) == int(rec["d_used_onehot"]), (name, Xmat.shape, rec["d_used_onehot"])
    assert int(K) == int(rec["K"]), (name, K, rec["K"])
    cc = {str(c): int((y == i).sum()) for i, c in enumerate(classes)}
    assert cc == rec["class_counts"], (name, cc, rec["class_counts"])
    out_npz = os.path.join(PROC, f"{name}.npz")
    np.savez_compressed(out_npz, X=Xmat, y=y,
                        feature_names=np.array(names, dtype=object),
                        classes=np.array([str(c) for c in classes], dtype=object))
    meta = {"name": name, "openml_id": did, "kind": rec["kind"], "version": rec["version"],
            "target": tgt, "n": int(Xmat.shape[0]), "d_used": int(Xmat.shape[1]), "K": int(K),
            "class_counts": cc, "parquet_sha256": rec["parquet_sha256"],
            "npz_sha256": sha256_file(out_npz), "arrays_sha256": sha256_arrays(Xmat, y)}
    with open(os.path.join(PROC, f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return meta


def main():
    with open(FREEZE, encoding="utf-8") as f:
        fz = json.load(f)
    recs = fz["primary_binary"] + fz["primary_multiclass"]
    manifest = {"note": "processed confirmatory datasets (preprocessing only; no fitting, no noise)",
                "n_datasets": len(recs), "datasets": []}
    for rec in recs:
        meta = process(rec)
        manifest["datasets"].append(meta)
        print(f"{meta['name']:24s} n={meta['n']:5d} d={meta['d_used']:3d} K={meta['K']:2d} arrays_sha={meta['arrays_sha256'][:16]}", flush=True)
    out = os.path.join(FROZEN, "confirmatory_processed_manifest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print("saved", out, "count=", len(manifest["datasets"]), flush=True)


if __name__ == "__main__":
    main()
