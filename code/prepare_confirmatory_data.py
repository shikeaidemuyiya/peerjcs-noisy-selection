# -*- coding: utf-8 -*-
"""G1 data freeze: download confirmatory candidates (20 + 8 backups + secondary), verify inclusion
criteria on the actual data (no missing, d<=60, n in [500,10000], K, categorical cardinality<=20),
record SHA256. NO model fitting is performed here."""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import requests

from config import DATA_CACHE, ROOT, FROZEN

HEAD = {"User-Agent": "PeerJCS-NoisySelection-G1/1.0"}
OUT = os.path.join(FROZEN, "confirmatory_datasets.json")

PRIMARY_BIN = [("credit-g", 31), ("diabetes", 37), ("phoneme", 1489), ("spambase", 44), ("wilt", 40983),
               ("churn", 40701), ("kr-vs-kp", 3), ("qsar-biodeg", 1494), ("banknote-authentication", 1462),
               ("tic-tac-toe", 50)]
PRIMARY_MULTI = [("vehicle", 54), ("segment", 36), ("satimage", 182), ("cmc", 23), ("mfeat-morphological", 18),
                 ("car", 21), ("balance-scale", 11), ("yeast", 181), ("led7", 40678),
                 ("wall-robot-navigation", 1497)]
BACKUP_BIN = [("pc1", 1068), ("ilpd", 1480), ("Australian", 40981), ("twonorm", 1507)]
BACKUP_MULTI = [("synthetic_control", 377), ("wine-quality-red", 40691), ("wine-quality-white", 40498),
                ("analcatdata_dmft", 469)]
SECONDARY = [("steel-plates-fault", 1504), ("monks-problems-1", 333)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_desc(did):
    r = requests.get(f"https://www.openml.org/api/v1/json/data/{did}", headers=HEAD, timeout=30)
    r.raise_for_status()
    d = r.json()["data_set_description"]
    return {"version": d.get("version"), "target": d.get("default_target_attribute"),
            "parquet_url": d.get("parquet_url"), "md5": d.get("md5_checksum"), "name": d.get("name")}


def process(name, did, kind):
    """kind: 'bin' or 'multi'"""
    out_dir = os.path.join(DATA_CACHE, str(did))
    os.makedirs(out_dir, exist_ok=True)
    pq = os.path.join(out_dir, f"dataset_{did}.pq")
    desc = fetch_desc(did)
    if not os.path.exists(pq):
        r = requests.get(desc["parquet_url"], headers=HEAD, timeout=180)
        r.raise_for_status()
        tmp = pq + ".part"
        with open(tmp, "wb") as f:
            f.write(r.content)
        os.replace(tmp, pq)
        time.sleep(0.3)
    df = pd.read_parquet(pq)
    tgt = (desc["target"] or "").split(";")[0].strip()
    if tgt not in df.columns:
        cands = [c for c in df.columns if c.lower() == tgt.lower()]
        if cands:
            tgt = cands[0]
        else:
            tgt = df.columns[-1]
    X = df.drop(columns=[tgt])
    y = df[tgt]
    n = int(len(df))
    d_feat = int(X.shape[1])
    miss = int(X.isna().sum().sum() + y.isna().sum())
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    cat_card = {str(c): int(X[c].astype(str).nunique()) for c in cat_cols}
    max_card = max(cat_card.values()) if cat_card else 0
    classes = pd.unique(y)
    K = int(len(classes))
    ycodes = pd.Categorical(y, categories=np.sort(classes)).codes
    min_count = int(min((ycodes == k).sum() for k in range(K)))
    d_used = len(num_cols) + sum(cat_card.values())
    issues = []
    if miss != 0:
        issues.append(f"missing={miss}")
    if not (500 <= n <= 10000):
        issues.append(f"n={n} out of [500,10000]")
    if d_feat > 60:
        issues.append(f"d_feat={d_feat}>60")
    if kind == "bin" and K != 2:
        issues.append(f"K={K} != 2")
    if kind == "multi" and not (3 <= K <= 10):
        issues.append(f"K={K} not in [3,10]")
    if max_card > 20:
        issues.append(f"max_cat_card={max_card}>20")
    if d_used > 60:
        issues.append(f"d_used_onehot={d_used}>60")
    if min_count < 5:
        issues.append(f"min_class_count={min_count}<5")
    rec = {"name": name, "openml_id": did, "kind": kind, "openml_name": desc["name"], "version": desc["version"],
           "target": tgt, "n": n, "d_feat": d_feat, "d_used_onehot": int(d_used), "K": K,
           "n_num": len(num_cols), "n_cat": len(cat_cols), "max_cat_card": int(max_card),
           "cat_card": cat_card, "missing": miss, "min_class_count": min_count,
           "class_counts": {str(c): int((ycodes == i).sum()) for i, c in enumerate(np.sort(classes))},
           "parquet_path": pq, "parquet_sha256": sha256(pq), "openml_md5": desc["md5"],
           "parquet_url": desc["parquet_url"], "valid": len(issues) == 0, "issues": issues}
    return rec


def main():
    result = {"freeze_date": time.strftime("%Y-%m-%d"), "note": "G1 data freeze; only download + schema/criteria verification; no model was fitted.",
              "primary_binary": [], "primary_multiclass": [], "backups_binary": [], "backups_multiclass": [],
              "secondary": [], "substitutions": []}
    for group, lst, kind in [("primary_binary", PRIMARY_BIN, "bin"), ("primary_multiclass", PRIMARY_MULTI, "multi"),
                             ("backups_binary", BACKUP_BIN, "bin"), ("backups_multiclass", BACKUP_MULTI, "multi"),
                             ("secondary", SECONDARY, "bin")]:
        for name, did in lst:
            try:
                rec = process(name, did, kind)
            except Exception as e:
                rec = {"name": name, "openml_id": did, "kind": kind, "valid": False, "issues": [f"download_error:{type(e).__name__}:{str(e)[:120]}"]}
            result[group].append(rec)
            print(f"{group:20s} {name:24s} id={did:6d} valid={rec.get('valid')} n={rec.get('n')} d={rec.get('d_feat')} "
                  f"K={rec.get('K')} card={rec.get('max_cat_card')} issues={rec.get('issues')}", flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    n_inv = sum(1 for g in ("primary_binary", "primary_multiclass", "backups_binary", "backups_multiclass") for r in result[g] if not r.get("valid"))
    print("saved", OUT, "invalid among 28 candidates:", n_inv, flush=True)


if __name__ == "__main__":
    main()
