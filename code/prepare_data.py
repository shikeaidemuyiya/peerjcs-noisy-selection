# -*- coding: utf-8 -*-
"""Download and freeze the 4 pilot datasets (OpenML API -> parquet cache -> processed npz)."""
import hashlib
import json
import os
import time
import numpy as np
import pandas as pd
import requests
from sklearn.preprocessing import OneHotEncoder

from config import DATA_CACHE, ROOT, PILOT_DATASETS

HEAD = {"User-Agent": "PeerJCS-NoisySelection-G2/1.0"}
PROC = os.path.join(ROOT, "data", "processed")
os.makedirs(PROC, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(did):
    r = requests.get(f"https://www.openml.org/api/v1/json/data/{did}", headers=HEAD, timeout=30)
    r.raise_for_status()
    d = r.json()["data_set_description"]
    return {"id": did, "name": d.get("name"), "version": d.get("version"),
            "target": d.get("default_target_attribute"), "parquet_url": d.get("parquet_url"),
            "url": d.get("url"), "md5": d.get("md5_checksum")}


def download(did):
    out_dir = os.path.join(DATA_CACHE, str(did))
    os.makedirs(out_dir, exist_ok=True)
    pq = os.path.join(out_dir, f"dataset_{did}.pq")
    d = describe(did)
    if not os.path.exists(pq):
        r = requests.get(d["parquet_url"], headers=HEAD, timeout=120)
        r.raise_for_status()
        tmp = pq + ".part"
        with open(tmp, "wb") as f:
            f.write(r.content)
        os.replace(tmp, pq)
        time.sleep(0.3)
    return d, pq


def main():
    summary = {}
    for name, spec in PILOT_DATASETS.items():
        did = spec["openml_id"]
        d, pq = download(did)
        df = pd.read_parquet(pq)
        tgt = d["target"] or spec["target"]
        tgt = tgt.split(";")[0].strip() if isinstance(tgt, str) else tgt
        if tgt not in df.columns:
            cands = [c for c in df.columns if c.lower() == tgt.lower()]
            if not cands:
                raise RuntimeError(f"{name}: target {tgt} not in {list(df.columns)[:10]}...")
            tgt = cands[0]
        X = df.drop(columns=[tgt]).copy()
        y_raw = df[tgt]
        if X.isna().any().any() or y_raw.isna().any():
            raise RuntimeError(f"{name}: missing values present")
        num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
        cat_cols = [c for c in X.columns if c not in num_cols]
        parts, names = [], []
        if num_cols:
            Xn = X[num_cols].to_numpy(dtype=np.float32)
            parts.append(Xn)
            names += [str(c) for c in num_cols]
        if cat_cols:
            Xc = X[cat_cols].astype(str)
            oh = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            Xo = oh.fit_transform(Xc).astype(np.float32)
            parts.append(Xo)
            names += [f"oh_{c}" for c in oh.get_feature_names_out(cat_cols)]
        Xmat = np.concatenate(parts, axis=1).astype(np.float32) if len(parts) > 1 else parts[0].astype(np.float32)
        classes = np.sort(pd.unique(y_raw))
        y = pd.Categorical(y_raw, categories=classes).codes.astype(np.int16)
        K = len(classes)
        assert Xmat.shape[0] == spec["n"], (name, Xmat.shape, spec["n"])
        np.savez_compressed(os.path.join(PROC, f"{name}.npz"), X=Xmat, y=y,
                            feature_names=np.array(names, dtype=object),
                            classes=np.array([str(c) for c in classes], dtype=object))
        meta = {"name": name, "openml_id": did, "version": d["version"], "target": tgt,
                "parquet_url": d["parquet_url"], "parquet_sha256": sha256(pq),
                "openml_md5": d["md5"], "n": int(Xmat.shape[0]), "d_raw": int(X.shape[1]),
                "d_used": int(Xmat.shape[1]), "K": int(K),
                "num_cols": len(num_cols), "cat_cols": len(cat_cols),
                "class_counts": {str(c): int((y == i).sum()) for i, c in enumerate(classes)}}
        with open(os.path.join(PROC, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        summary[name] = meta
        print(json.dumps(meta, ensure_ascii=False), flush=True)
    with open(os.path.join(ROOT, "data", "pilot_datasets_frozen.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
