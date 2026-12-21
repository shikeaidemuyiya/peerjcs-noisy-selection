# -*- coding: utf-8 -*-
"""Query OpenML API for dataset metadata of pilot + confirmatory candidates."""
import json, sys, time, requests

HEAD = {"User-Agent": "PeerJCS-NoisySelection-G0/1.0"}

def meta(did):
    r = requests.get(f"https://www.openml.org/api/v1/json/data/{did}", headers=HEAD, timeout=30)
    if r.status_code != 200:
        return {"id": did, "error": f"desc {r.status_code}"}
    d = r.json()["data_set_description"]
    r2 = requests.get(f"https://www.openml.org/api/v1/json/data/qualities/{did}", headers=HEAD, timeout=30)
    q = {}
    if r2.status_code == 200:
        try:
            for it in r2.json()["data_qualities"]["quality"]:
                q[it["name"]] = it["value"]
        except Exception:
            q = {}
    return {
        "id": did, "name": d.get("name"), "version": d.get("version"), "format": d.get("format"),
        "n": q.get("NumberOfInstances"), "d": q.get("NumberOfFeatures"),
        "classes": q.get("NumberOfClasses"), "missing": q.get("NumberOfMissingValues"),
        "num_feat": q.get("NumberOfNumericFeatures"), "sym_feat": q.get("NumberOfSymbolicFeatures"),
        "majority": q.get("MajorityClassSize"), "minority": q.get("MinorityClassSize"),
        "file_id": d.get("file_id"), "target": d.get("default_target_attribute"),
        "url": d.get("url"), "parquet_url": d.get("parquet_url"),
        "md5": d.get("md5_checksum"),
    }

if __name__ == "__main__":
    ids = [int(x) for x in sys.argv[1:]]
    out = []
    for did in ids:
        try:
            m = meta(did)
        except Exception as e:
            m = {"id": did, "error": str(e)[:80]}
        out.append(m)
        print(json.dumps(m, ensure_ascii=False), flush=True)
        time.sleep(0.25)
    with open(r"D:\trae-workspace\projects\peerjcs-noisy-selection\data\openml_meta_probe.jsonl", "a", encoding="utf-8") as f:
        for m in out:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
