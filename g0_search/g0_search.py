# -*- coding: utf-8 -*-
"""G0 formal novelty search: OpenAlex / Crossref / Semantic Scholar / arXiv.

Fixed queries are recorded verbatim in the output JSON so the search is
reproducible. Raw responses are archived under g0_search/raw/.
"""
import json
import os
import re
import sys
import time
import hashlib
import urllib.parse
import requests

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "raw")
os.makedirs(RAW, exist_ok=True)

MAILTO = "peerjcs.audit@example.org"
UA = f"PeerJCS-NoisySelection-G0/1.0 (mailto:{MAILTO})"
TIMEOUT = 40

QUERIES = {
    "Q1": "noisy validation model selection tabular label noise",
    "Q2": "noisy validation labels hyperparameter selection",
    "Q3": "label noise model selection early stopping validation",
    "Q4": "noise transition matrix model selection",
    "Q5": "corrupted validation labels model selection",
    "Q6": "confident learning label errors model selection",
    "Q7": "clean validation set noisy labels model selection",
    "Q8": "label noise tabular data model selection benchmark",
    "Q9": "T-revision anchor points label noise transition matrix",
    "Q10": "validation accuracy misleading noisy labels hyperparameter tuning",
}

ARXIV_CAT = "(cat:cs.LG OR cat:stat.ML OR cat:cs.AI)"


def save_raw(name, obj):
    p = os.path.join(RAW, name)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    return p


def get(url, params=None, headers=None):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=headers or {"User-Agent": UA}, timeout=TIMEOUT)
            if r.status_code == 200:
                return r
            print("  HTTP", r.status_code, url, flush=True)
        except Exception as e:  # noqa
            print("  ERR", type(e).__name__, str(e)[:120], url, flush=True)
        time.sleep(2 + attempt * 2)
    return None


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


# ---------------- OpenAlex ----------------
def openalex(query):
    url = "https://api.openalex.org/works"
    params = {"search": query, "per-page": 50, "mailto": MAILTO}
    r = get(url, params=params)
    if r is None:
        return None, []
    js = r.json()
    items = []
    for w in js.get("results", []):
        items.append({
            "source": "OpenAlex",
            "id": w.get("id"),
            "doi": w.get("doi"),
            "title": w.get("display_name") or w.get("title"),
            "year": w.get("publication_year"),
            "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
            "cited_by": w.get("cited_by_count"),
            "abstract": _oa_abstract(w.get("abstract_inverted_index")),
            "authors": [a.get("author", {}).get("display_name") for a in (w.get("authorships") or [])][:8],
            "url": w.get("doi") or w.get("id"),
        })
    return {"url": r.url, "count": js.get("meta", {}).get("count"), "items": items}, items


def _oa_abstract(inv):
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


# ---------------- Crossref ----------------
def crossref(query):
    url = "https://api.crossref.org/works"
    params = {"query.bibliographic": query, "rows": 40, "select": "DOI,title,issued,container-title,is-referenced-by-count,abstract,author"}
    r = get(url, params=params, headers={"User-Agent": UA, "mailto": MAILTO})
    if r is None:
        return None, []
    js = r.json()
    items = []
    for w in js.get("message", {}).get("items", []):
        issued = (w.get("issued") or {}).get("date-parts") or [[None]]
        items.append({
            "source": "Crossref",
            "id": w.get("DOI"),
            "doi": "https://doi.org/" + w["DOI"] if w.get("DOI") else None,
            "title": (w.get("title") or [""])[0],
            "year": issued[0][0],
            "venue": (w.get("container-title") or [""])[0],
            "cited_by": w.get("is-referenced-by-count"),
            "abstract": re.sub(r"<[^>]+>", " ", w.get("abstract") or "").strip(),
            "authors": [f"{a.get('given','')} {a.get('family','')}".strip() for a in (w.get("author") or [])][:8],
            "url": "https://doi.org/" + w["DOI"] if w.get("DOI") else None,
        })
    return {"url": r.url, "count": js.get("message", {}).get("total-results"), "items": items}, items


# ---------------- Semantic Scholar ----------------
def s2(query):
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {"query": query, "limit": 40,
              "fields": "title,abstract,year,venue,externalIds,citationCount,authors"}
    r = get(url, params=params)
    if r is None:
        return None, []
    js = r.json()
    items = []
    for w in js.get("data", []):
        ext = w.get("externalIds") or {}
        doi = ext.get("DOI")
        items.append({
            "source": "SemanticScholar",
            "id": w.get("paperId"),
            "doi": ("https://doi.org/" + doi) if doi else None,
            "title": w.get("title"),
            "year": w.get("year"),
            "venue": w.get("venue"),
            "cited_by": w.get("citationCount"),
            "abstract": w.get("abstract") or "",
            "authors": [a.get("name") for a in (w.get("authors") or [])][:8],
            "url": ("https://doi.org/" + doi) if doi else (ext.get("ArXiv") and "https://arxiv.org/abs/" + ext["ArXiv"]) or w.get("paperId"),
            "arxiv": ext.get("ArXiv"),
        })
    return {"url": r.url, "count": js.get("total"), "items": items}, items


# ---------------- arXiv ----------------
def arxiv(query):
    url = "http://export.arxiv.org/api/query"
    q = f'all:"{query}" AND {ARXIV_CAT}' if " " in query else f"all:{query} AND {ARXIV_CAT}"
    # arXiv API phrase search is finicky: use abs/all words joined with AND
    words = [w for w in re.findall(r"[A-Za-z\-]+", query) if len(w) > 2]
    q = " AND ".join(f"all:{w}" for w in words) + f" AND {ARXIV_CAT}"
    params = {"search_query": q, "start": 0, "max_results": 50, "sortBy": "relevance"}
    r = get(url, params=params)
    if r is None:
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
            "source": "arXiv",
            "id": idm,
            "doi": pick("arxiv:doi") or None,
            "title": pick("title"),
            "year": (pick("published") or "")[:4],
            "venue": "arXiv preprint",
            "cited_by": None,
            "abstract": pick("summary"),
            "authors": re.findall(r"<name>(.*?)</name>", e)[:8],
            "url": idm,
            "arxiv": idm.rsplit("/", 1)[-1] if idm else None,
        })
    return {"url": r.url, "count": len(items), "items": items}, items


def main():
    sources = {"OpenAlex": openalex, "Crossref": crossref, "SemanticScholar": s2, "arXiv": arxiv}
    all_records = {}
    log = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "queries": QUERIES, "runs": []}
    for qid, q in QUERIES.items():
        for sname, fn in sources.items():
            print(f"[{qid}] {sname}: {q}", flush=True)
            t0 = time.time()
            meta, items = fn(q)
            elapsed = round(time.time() - t0, 2)
            if meta is None:
                meta = {"error": "request failed"}
                items = []
            save_raw(f"{qid}_{sname}.json", {"query": q, "meta": meta, "items": items})
            log["runs"].append({"qid": qid, "source": sname, "query": q, "count": meta.get("count"),
                                "n_items": len(items), "elapsed": elapsed, "url": meta.get("url"),
                                "error": meta.get("error")})
            print(f"   -> count={meta.get('count')} n={len(items)} ({elapsed}s)", flush=True)
            for it in items:
                it["qid"] = qid
                key = _key(it)
                if key not in all_records:
                    all_records[key] = dict(it, hits=[f"{qid}|{sname}"])
                else:
                    all_records[key]["hits"].append(f"{qid}|{sname}")
                    if not all_records[key].get("abstract") and it.get("abstract"):
                        all_records[key]["abstract"] = it["abstract"]
            if sname == "SemanticScholar":
                time.sleep(1.2)
            time.sleep(0.25)
    save_raw("search_log.json", log)
    save_raw("dedup_all.json", list(all_records.values()))
    print("TOTAL unique:", len(all_records), flush=True)


def _key(it):
    doi = (it.get("doi") or "").lower().replace("https://doi.org/", "").strip()
    if doi:
        return "doi:" + doi
    if it.get("arxiv"):
        return "arxiv:" + str(it["arxiv"]).split("v")[0].lower()
    return "title:" + norm_title(it.get("title"))


if __name__ == "__main__":
    main()
