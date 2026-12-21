# -*- coding: utf-8 -*-
"""Finalize G1 confirmatory dataset freeze: apply substitution rule after verification."""
import json
import os
import time

from config import FROZEN

cur = json.load(open(os.path.join(FROZEN, "confirmatory_datasets.json"), encoding="utf-8"))
extra = {}
with open(os.path.join(FROZEN, "extra_candidates.json"), encoding="utf-8") as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            extra[r["name"]] = r

by = {}
for g in ("primary_binary", "primary_multiclass", "backups_binary", "backups_multiclass", "secondary"):
    for r in cur[g]:
        by[r["name"]] = r
by.update(extra)

pb = by["page-blocks"]

primary_bin = [by[n] for n in ["diabetes", "phoneme", "spambase", "wilt", "churn", "qsar-biodeg",
                               "banknote-authentication", "tic-tac-toe", "steel-plates-fault", "monks-problems-1"]]
primary_multi = [by[n] for n in ["vehicle", "segment", "satimage", "cmc", "mfeat-morphological", "car",
                                 "balance-scale", "yeast", "led7", "wall-robot-navigation"]]
backups = [by[n] for n in ["pc1", "ilpd", "Australian", "twonorm", "wine-quality-red", "wine-quality-white",
                           "analcatdata_dmft", "page-blocks"]]
excluded = [by[n] for n in ["credit-g", "kr-vs-kp", "synthetic_control", "eucalyptus"]]
for r in excluded:
    r["exclusion_reason"] = "; ".join(r.get("issues", []))
for i, r in enumerate(primary_bin + primary_multi + backups, 1):
    assert r["valid"], (r["name"], r.get("issues"))

out = {
    "freeze_date": time.strftime("%Y-%m-%d"),
    "note": "G1 confirmatory dataset freeze. Only download + schema/criteria verification (no model fitted, no noise injected).",
    "criteria": {"n": "[500, 10000]", "d_feat": "<=60", "d_used_onehot": "<=60", "missing": "0",
                 "binary_K": 2, "multiclass_K": "[3,10]", "max_cat_card": "<=20 (and raw feature-type check)",
                 "min_class_count": ">=5", "source": "OpenML parquet (data_id, version fixed)"},
    "substitutions": [
        "credit-g (31): excluded at freeze check (one-hot dim 61 > 60) -> replaced by steel-plates-fault (1504)",
        "kr-vs-kp (3): excluded at freeze check (one-hot dim 73 > 60) -> replaced by monks-problems-1 (333)",
        "synthetic_control (377): excluded (d_feat=61>60; 600-level symbolic id column) -> replaced by page-blocks (30) as multiclass backup #4",
        "eucalyptus (188): rejected as backup (missing=448; max_cat_card=27; one-hot dim 91)"],
    "primary_binary": primary_bin, "primary_multiclass": primary_multi, "backups": backups, "excluded": excluded,
}
with open(os.path.join(FROZEN, "confirmatory_datasets_frozen.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

print("=== PRIMARY BINARY ===")
for r in primary_bin:
    print(f"| {r['name']} | {r['openml_id']} | {r['version']} | {r['n']} | {r['d_feat']} | {r['d_used_onehot']} | {r['K']} | {r['parquet_sha256']} |")
print("=== PRIMARY MULTICLASS ===")
for r in primary_multi:
    print(f"| {r['name']} | {r['openml_id']} | {r['version']} | {r['n']} | {r['d_feat']} | {r['d_used_onehot']} | {r['K']} | {r['parquet_sha256']} |")
print("=== BACKUPS ===")
for r in backups:
    print(f"| {r['name']} | {r['openml_id']} | {r['version']} | {r['n']} | {r['d_feat']} | {r['d_used_onehot']} | {r['K']} | {r['parquet_sha256']} |")
print("=== EXCLUDED ===")
for r in excluded:
    print(f"| {r['name']} | {r['openml_id']} | {r.get('n')} | {r.get('d_feat')} | {r.get('d_used_onehot')} | {r.get('exclusion_reason')} |")
print("saved confirmatory_datasets_frozen.json")
