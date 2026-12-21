# -*- coding: utf-8 -*-
"""G0 alternative sources (no Scopus/WoS subscription): DBLP, OpenAlex title/abstract phrase search,
Europe PMC, Semantic Scholar retry. Merges with previous merged_all.json and screens."""
import json
import os
import re
import time
import urllib.parse
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "raw")
MAILTO = "peerjcs.audit@example.org"
UA = {"User-Agent": f"PeerJCS-NoisySelection-G0alt/1.0 (mailto:{MAILTO})"}


def save(name, obj):
    with open(os.path.join(RAW, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def get(url, params=None, tries=3, sleep=3.0, headers=None):
    for a in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers or UA, timeout=40)
            if r.status_code == 200:
                return r
            print("   HTTP", r.status_code, url[:80], flush=True)
        except Exception as e:
            print("   ERR", type(e).__name__, str(e)[:100], flush=True)
        time.sleep(sleep * (a + 1))
    return None


# ---------------- DBLP ----------------
DBLP_Q = {
    "D1": "noisy validation",
    "D2": "label noise model selection",
    "D3": "noisy labels model selection",
    "D4": "noisy labels hyperparameter",
    "D5": "label noise hyperparameter",
    "D6": "noisy labels cross-validation",
    "D7": "confident learning",
    "D8": "noisy labels tabular",
    "D9": "noise transition matrix",
    "D10": "noisy labels early stopping",
    "D11": "cleanlab",
    "D12": "label noise validation set",
}


def dblp(q):
    r = get("https://dblp.org/search/publ/api", params={"q": q, "format": "json", "h": 100})
    if r is None:
        return None, []
    try:
        js = r.json()
    except Exception:
        return {"error": "json"}, []
    hits = js.get("result", {}).get("hits", {})
    raw = hits.get("hit", [])
    items = []
    for h in raw:
        info = h.get("info", {})
        authors = info.get("authors", {}).get("author", [])
        if isinstance(authors, dict):
            authors = [authors]
        items.append({
            "source": "DBLP", "id": info.get("key"), "doi": info.get("doi"),
            "title": info.get("title"), "year": info.get("year"),
            "venue": info.get("venue"), "cited_by": None,
            "abstract": "", "authors": [a.get("text") for a in authors if isinstance(a, dict)][:8],
            "url": info.get("ee") or info.get("url"), "type": info.get("type"),
        })
    return {"url": r.url, "count": hits.get("@total"), "items": items}, items


# ---------------- OpenAlex title/abstract phrase search ----------------
OA_Q = {
    "T1": '"noisy validation"',
    "T2": '"corrupted validation"',
    "T3": '"validation label noise" OR "noisy validation labels"',
    "T4": '"label noise" AND "model selection"',
    "T5": '"noisy labels" AND "model selection"',
    "T6": '"label noise" AND "hyperparameter"',
    "T7": '"noisy labels" AND "cross-validation"',
    "T8": '"label noise" AND "tabular"',
    "T9": '"confident learning"',
    "T10": '"noise transition matrix"',
    "T11": '"noisy labels" AND "early stopping"',
    "T12": '"label noise" AND "validation set"',
}


def _oa_abstract(inv):
    if not inv:
        return ""
    pos = {}
    for w, idxs in inv.items():
        for i in idxs:
            pos[i] = w
    return " ".join(pos[i] for i in sorted(pos))


def openalex_ta(q):
    params = {"filter": f"title_and_abstract.search:{q}", "per-page": 100, "mailto": MAILTO,
              "sort": "cited_by_count:desc"}
    r = get("https://api.openalex.org/works", params=params)
    if r is None:
        return None, []
    try:
        js = r.json()
    except Exception:
        return {"error": "json"}, []
    items = []
    for w in js.get("results", []):
        items.append({
            "source": "OpenAlexTA", "id": w.get("id"), "doi": w.get("doi"),
            "title": w.get("display_name"), "year": w.get("publication_year"),
            "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
            "cited_by": w.get("cited_by_count"), "abstract": _oa_abstract(w.get("abstract_inverted_index")),
            "authors": [a.get("author", {}).get("display_name") for a in (w.get("authorships") or [])][:8],
            "url": w.get("doi") or w.get("id"),
        })
    return {"url": r.url, "count": js.get("meta", {}).get("count"), "items": items}, items


# ---------------- Europe PMC ----------------
EPMC_Q = {
    "E1": '"noisy validation" AND ("model selection" OR "hyperparameter" OR "early stopping")',
    "E2": '("label noise" OR "noisy labels") AND ("model selection" OR "hyperparameter")',
    "E3": '"confident learning" AND ("label noise" OR "noisy labels")',
}


def epmc(q):
    params = {"query": q, "format": "json", "pageSize": 25, "resultType": "core"}
    r = get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", params=params)
    if r is None:
        return None, []
    try:
        js = r.json()
    except Exception:
        return {"error": "json"}, []
    items = []
    for w in js.get("resultList", {}).get("result", []):
        items.append({
            "source": "EuropePMC", "id": w.get("id"), "doi": w.get("doi"),
            "title": w.get("title"), "year": w.get("pubYear"), "venue": w.get("journalTitle"),
            "cited_by": w.get("citedByCount"), "abstract": re.sub(r"<[^>]+>", " ", w.get("abstractText") or ""),
            "authors": [a.get("fullName") for a in (w.get("authorList", {}) or {}).get("author", [])][:8] if isinstance(w.get("authorList"), dict) else [],
            "url": f"https://doi.org/{w.get('doi')}" if w.get("doi") else w.get("source"),
        })
    return {"url": r.url, "count": js.get("hitCount"), "items": items}, items


# ---------------- Semantic Scholar retry ----------------
S2_Q = {
    "S1": "noisy validation model selection",
    "S2": "noisy validation labels hyperparameter selection",
    "S3": "label noise model selection early stopping validation",
    "S4": "noise transition matrix model selection",
    "S5": "corrupted validation labels model selection",
}


def s2(q):
    r = get("https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": q, "limit": 20,
                    "fields": "title,abstract,year,venue,externalIds,citationCount,authors"},
            tries=2, sleep=12)
    if r is None:
        return None, []
    try:
        js = r.json()
    except Exception:
        return {"error": "json"}, []
    items = []
    for w in js.get("data", []):
        ext = w.get("externalIds") or {}
        doi = ext.get("DOI")
        items.append({
            "source": "SemanticScholarR", "id": w.get("paperId"),
            "doi": ("https://doi.org/" + doi) if doi else None, "title": w.get("title"),
            "year": w.get("year"), "venue": w.get("venue"), "cited_by": w.get("citationCount"),
            "abstract": w.get("abstract") or "", "authors": [a.get("name") for a in (w.get("authors") or [])][:8],
            "url": ("https://doi.org/" + doi) if doi else (ext.get("ArXiv") and "https://arxiv.org/abs/" + ext["ArXiv"]) or w.get("paperId"),
            "arxiv": ext.get("ArXiv"),
        })
    return {"url": r.url, "count": js.get("total"), "items": items}, items


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def key(it):
    doi = (it.get("doi") or "").lower().replace("https://doi.org/", "").strip()
    if doi:
        return "doi:" + doi
    if it.get("arxiv"):
        return "arxiv:" + str(it["arxiv"]).split("v")[0].lower()
    t = norm_title(it.get("title"))
    return "title:" + t if t else "id:" + str(it.get("id"))


def main():
    log = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": []}
    new = {}

    def add(items, tag):
        for it in items:
            it["hits"] = [tag]
            k = key(it)
            if k in new:
                if tag not in new[k]["hits"]:
                    new[k]["hits"].append(tag)
                if not new[k].get("abstract") and it.get("abstract"):
                    new[k]["abstract"] = it["abstract"]
            else:
                new[k] = it

    print("== DBLP ==", flush=True)
    for qid, q in DBLP_Q.items():
        meta, items = dblp(q)
        save(f"ALT_DBLP_{qid}.json", {"query": q, "meta": meta, "items": items})
        log["runs"].append({"qid": qid, "source": "DBLP", "query": q, "count": (meta or {}).get("count"), "n": len(items)})
        print(f"  {qid} {q!r} -> count={ (meta or {}).get('count') } n={len(items)}", flush=True)
        add(items, f"{qid}|DBLP")
        time.sleep(1.2)

    print("== OpenAlex title/abstract ==", flush=True)
    for qid, q in OA_Q.items():
        meta, items = openalex_ta(q)
        save(f"ALT_OA_{qid}.json", {"query": q, "meta": meta, "items": items})
        log["runs"].append({"qid": qid, "source": "OpenAlexTA", "query": q, "count": (meta or {}).get("count"), "n": len(items),
                            "error": (meta or {}).get("error")})
        print(f"  {qid} {q!r} -> count={(meta or {}).get('count')} n={len(items)}", flush=True)
        add(items, f"{qid}|OpenAlexTA")
        time.sleep(0.3)

    print("== Europe PMC ==", flush=True)
    for qid, q in EPMC_Q.items():
        meta, items = epmc(q)
        save(f"ALT_EPMC_{qid}.json", {"query": q, "meta": meta, "items": items})
        log["runs"].append({"qid": qid, "source": "EuropePMC", "query": q, "count": (meta or {}).get("count"), "n": len(items)})
        print(f"  {qid} -> count={(meta or {}).get('count')} n={len(items)}", flush=True)
        add(items, f"{qid}|EuropePMC")
        time.sleep(0.3)

    print("== Semantic Scholar retry ==", flush=True)
    for qid, q in S2_Q.items():
        meta, items = s2(q)
        save(f"ALT_S2_{qid}.json", {"query": q, "meta": meta, "items": items})
        ok = meta is not None and "error" not in (meta or {})
        log["runs"].append({"qid": qid, "source": "SemanticScholarRetry", "query": q, "count": (meta or {}).get("count"),
                            "n": len(items), "ok": ok})
        print(f"  {qid} -> ok={ok} n={len(items)}", flush=True)
        add(items, f"{qid}|S2retry")
        time.sleep(6)

    save("alt_log.json", log)
    save("alt_new_dedup.json", list(new.values()))

    # merge with previous
    prev = json.load(open(os.path.join(RAW, "merged_all.json"), encoding="utf-8"))
    merged = {}
    for rec in prev + list(new.values()):
        k = key(rec)
        if k not in merged:
            merged[k] = rec
        else:
            merged[k].setdefault("hits", [])
            for h in rec.get("hits", []):
                if h not in merged[k]["hits"]:
                    merged[k]["hits"].append(h)
            if not merged[k].get("abstract") and rec.get("abstract"):
                merged[k]["abstract"] = rec["abstract"]
    save("merged_all_v2.json", list(merged.values()))
    print("new unique:", len(new), "| merged total:", len(merged), flush=True)


if __name__ == "__main__":
    main()
