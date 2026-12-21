# -*- coding: utf-8 -*-
"""G0 supplementary arXiv queries + relevance screening."""
import json, os, re, time, requests

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "raw")
UA = {"User-Agent": "PeerJCS-NoisySelection-G0/1.0 (mailto:peerjcs.audit@example.org)"}

ARXIV_Q = {
    "A1": 'abs:"label noise" AND abs:"model selection"',
    "A2": 'abs:"noisy validation" OR abs:"corrupted validation" OR abs:"noisy validation labels"',
    "A3": 'abs:"label noise" AND abs:"early stopping"',
    "A4": 'abs:"confident learning"',
    "A5": 'abs:"label noise" AND abs:"hyperparameter"',
    "A6": 'abs:"label noise" AND abs:"tabular"',
    "A7": 'abs:"transition matrix" AND abs:"noisy labels"',
    "A8": 'abs:"noisy labels" AND abs:"validation set"',
    "A9": 'abs:"label noise" AND abs:"model selection" AND abs:"validation"',
    "A10": 'abs:"noisy labels" AND abs:"cross-validation"',
}

def arxiv_query(q, max_results=60):
    params = {"search_query": q, "start": 0, "max_results": max_results, "sortBy": "relevance"}
    for attempt in range(3):
        try:
            r = requests.get("http://export.arxiv.org/api/query", params=params, headers=UA, timeout=40)
            if r.status_code == 200:
                break
        except Exception as e:
            print("ERR", e, flush=True)
        time.sleep(3)
    else:
        return None, []
    text = r.text
    items = []
    for m in re.finditer(r"<entry>(.*?)</entry>", text, flags=re.S):
        e = m.group(1)
        def pick(tag):
            mm = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", e, flags=re.S)
            return re.sub(r"\s+", " ", mm.group(1)).strip() if mm else ""
        idm = pick("id")
        items.append({
            "source": "arXiv", "id": idm, "doi": pick("arxiv:doi") or None,
            "title": pick("title"), "year": (pick("published") or "")[:4],
            "venue": "arXiv preprint", "cited_by": None, "abstract": pick("summary"),
            "authors": re.findall(r"<name>(.*?)</name>", e)[:8], "url": idm,
            "arxiv": idm.rsplit("/", 1)[-1] if idm else None,
        })
    return {"url": r.url, "count": len(items), "items": items}, items


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def key(it):
    doi = (it.get("doi") or "").lower().replace("https://doi.org/", "").strip()
    if doi:
        return "doi:" + doi
    if it.get("arxiv"):
        return "arxiv:" + str(it["arxiv"]).split("v")[0].lower()
    return "title:" + norm_title(it.get("title"))


def run_arxiv_supp():
    all_rec = {}
    log = []
    for qid, q in ARXIV_Q.items():
        meta, items = arxiv_query(q)
        if meta is None:
            meta = {"error": "failed"}
            items = []
        with open(os.path.join(RAW, f"X_{qid}_arXiv.json"), "w", encoding="utf-8") as f:
            json.dump({"query": q, "meta": meta, "items": items}, f, ensure_ascii=False, indent=1)
        log.append({"qid": qid, "source": "arXiv", "query": q, "n_items": len(items), "url": meta.get("url")})
        print(qid, q, "->", len(items), flush=True)
        for it in items:
            it["qid"] = qid
            k = key(it)
            if k not in all_rec:
                all_rec[k] = dict(it, hits=[f"{qid}|arXiv"])
            else:
                all_rec[k]["hits"].append(f"{qid}|arXiv")
                if not all_rec[k].get("abstract") and it.get("abstract"):
                    all_rec[k]["abstract"] = it["abstract"]
        time.sleep(3.2)
    with open(os.path.join(RAW, "arxiv_supp_dedup.json"), "w", encoding="utf-8") as f:
        json.dump(list(all_rec.values()), f, ensure_ascii=False, indent=1)
    with open(os.path.join(RAW, "arxiv_supp_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print("arXiv supp unique:", len(all_rec), flush=True)
    return all_rec


# ---------------- relevance screening ----------------
GROUPS = {
    "noisy_validation": ["noisy validation", "corrupted validation", "validation label", "validation set noise",
                          "noisy labels in validation", "validation accuracy", "noisy early stopping",
                          "early stopping", "noisy validation data", "label noise in the validation"],
    "model_selection": ["model selection", "hyperparameter", "hyperparameter tuning", "model choosing",
                         "model choice", "candidate model", "model screening", "selection regret"],
    "label_noise": ["label noise", "noisy labels", "noisy label", "label errors", "mislabeled", "mislabeled samples",
                     "label corruption", "annotation noise", "noise transition", "transition matrix"],
    "tabular": ["tabular", "gradient boosting", "boosted trees", "tree-based", "random forest", "xgboost",
                "tabpfn", "scikit-learn"],
    "validation_selection": ["cross-validation", "holdout", "validation split", "validation set", "model selection criterion",
                              "clean validation", "confident learning", "cleanlab", "label cleaning", "sample selection"],
}


def score_record(rec):
    txt = ((rec.get("title") or "") + " " + (rec.get("abstract") or "")).lower()
    g = {}
    for gname, kws in GROUPS.items():
        g[gname] = sum(1 for k in kws if k in txt)
    # weighted emphasis: hit in title counts double
    title = (rec.get("title") or "").lower()
    gt = {gname: sum(1 for k in kws if k in title) for gname, kws in GROUPS.items()}
    total = 3 * sum(gt.values()) + sum(g.values())
    return total, g, gt


def screen(all_recs, topn=80):
    scored = []
    for rec in all_recs:
        s, g, gt = score_record(rec)
        # substantive relevance: needs label-noise theme AND (model selection OR validation/early stopping) theme
        core = (g["label_noise"] + 2 * gt["label_noise"]) > 0 and (
            (g["model_selection"] + 2 * gt["model_selection"]) > 0 or
            (g["noisy_validation"] + 2 * gt["noisy_validation"]) > 0 or
            (g["validation_selection"] + 2 * gt["validation_selection"]) > 0)
        scored.append((s, core, rec, g, gt))
    scored.sort(key=lambda x: (-x[0], -int(str(x[2].get("year") or "0").strip()[:4] or 0) if str(x[2].get("year") or "0").strip()[:4].isdigit() else 0))
    out = []
    for s, core, rec, g, gt in scored[:topn]:
        out.append({
            "score": s, "core": core, "title": rec.get("title"), "year": rec.get("year"),
            "venue": rec.get("venue"), "doi": rec.get("doi"), "url": rec.get("url"),
            "cited_by": rec.get("cited_by"), "hits": rec.get("hits"),
            "groups": g, "title_groups": gt, "abstract": (rec.get("abstract") or "")[:1200],
            "source": rec.get("source"), "qid": rec.get("qid"), "authors": rec.get("authors"),
        })
    return out


def main():
    import sys
    if "--screen-only" in sys.argv:
        supp = json.load(open(os.path.join(RAW, "arxiv_supp_dedup.json"), encoding="utf-8"))
    else:
        supp = run_arxiv_supp()
    main_recs = json.load(open(os.path.join(RAW, "dedup_all.json"), encoding="utf-8"))
    merged = {}
    for rec in main_recs + (list(supp.values()) if isinstance(supp, dict) else list(supp)):
        k = key(rec)
        if k not in merged:
            merged[k] = rec
        else:
            merged[k].setdefault("hits", [])
            for h in rec.get("hits", []):
                if h not in merged[k]["hits"]:
                    merged[k]["hits"].append(h)
    with open(os.path.join(RAW, "merged_all.json"), "w", encoding="utf-8") as f:
        json.dump(list(merged.values()), f, ensure_ascii=False, indent=1)
    top = screen(list(merged.values()), topn=120)
    with open(os.path.join(RAW, "screening_top.json"), "w", encoding="utf-8") as f:
        json.dump(top, f, ensure_ascii=False, indent=1)
    print("merged:", len(merged))
    for i, t in enumerate(top[:60]):
        print(f"{i+1:3d} s={t['score']:2d} core={int(t['core'])} [{t['year']}] {t['title'][:110]} | {str(t['venue'])[:30]} | {t['hits']}")


if __name__ == "__main__":
    main()
