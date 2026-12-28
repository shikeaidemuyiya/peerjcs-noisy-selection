# -*- coding: utf-8 -*-
"""Generate SHA-256 manifest for the 200 frozen confirmatory split archives."""
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_MANIFEST = os.path.join(ROOT, "data", "frozen", "confirmatory_processed_manifest.json")
SPLIT_DIR = os.path.join(ROOT, "data", "frozen", "splits")
OUT = os.path.join(ROOT, "data", "frozen", "split_sha256_manifest.json")

with open(PROCESSED_MANIFEST, encoding="utf-8") as f:
    processed = json.load(f)
names = [d["name"] for d in processed["datasets"]]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

datasets = {}
missing = []
for name in names:
    entries = {}
    for seed in range(10):
        fn = f"{name}_seed{seed}.npz"
        path = os.path.join(SPLIT_DIR, fn)
        if not os.path.isfile(path):
            missing.append(fn)
            continue
        entries[f"seed{seed}"] = {
            "file": f"splits/{fn}",
            "sha256": sha256_file(path),
            "bytes": os.path.getsize(path),
        }
    datasets[name] = entries

if missing:
    raise SystemExit("Missing split files: " + ", ".join(missing))

manifest = {
    "description": "SHA-256 hashes of the 200 materialised confirmatory split archives (20 datasets x 10 seeds).",
    "generated_by": "code/build_split_manifest.py",
    "n_datasets": len(names),
    "splits_per_dataset": 10,
    "n_files": sum(len(v) for v in datasets.values()),
    "datasets": datasets,
}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, sort_keys=True)
    f.write("\n")
print(f"wrote {OUT} with {manifest['n_files']} files for {manifest['n_datasets']} datasets")
