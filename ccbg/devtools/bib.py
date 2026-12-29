"""`ccbg lint-bib [bibfile]` — verify bibliography entries exist (catches fabricated citations).

Offline checks: duplicate keys, missing author/title/year, keys cited in paper/*.tex|*.md but
absent from the .bib, and unused entries.
Online checks (default; `--offline` to skip): each entry is looked up on
  * arXiv (when an arXiv id appears in eprint/note/url/journal),
  * Crossref by DOI, or else Crossref bibliographic title search,
and the best hit's title similarity + first-author surname are compared.
Results are cached in `.cache/bib_lint.json` so re-runs only query new/changed entries.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ._common import repo_root

ARXIV_RE = re.compile(r"(?:arXiv:|arxiv\.org/(?:abs|pdf)/)\s*(\d{4}\.\d{4,5})(v\d+)?", re.IGNORECASE)
CITE_RE = re.compile(r"\\(?:cite|citep|citet|citealp|citeauthor|citeyear)\*?(?:\[[^\]]*\])*\{([^}]*)\}")
UA = "ccbg-lint-bib/0.1 (research tooling; https://github.com/)"


def parse_bib(text: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    i = 0
    while True:
        m = re.compile(r"@(\w+)\s*\{\s*([^,\s]+)\s*,").search(text, i)
        if not m:
            break
        etype, key = m.group(1).lower(), m.group(2)
        depth, j = 1, m.end()
        while j < len(text) and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        body = text[m.end(): j - 1]
        line = text.count("\n", 0, m.start()) + 1
        fields: Dict[str, str] = {}
        k = 0
        fre = re.compile(r"\s*(\w+)\s*=\s*")
        while k < len(body):
            fm = fre.match(body, k)
            if not fm:
                k += 1
                continue
            name = fm.group(1).lower()
            k = fm.end()
            if k < len(body) and body[k] == "{":
                d, s = 1, k + 1
                k += 1
                while k < len(body) and d:
                    d += {"{": 1, "}": -1}.get(body[k], 0)
                    k += 1
                val = body[s: k - 1]
            elif k < len(body) and body[k] == '"':
                e = body.find('"', k + 1)
                val, k = body[k + 1: e], e + 1
            else:
                e = re.compile(r"[,\n]").search(body, k)
                val = body[k: e.start() if e else len(body)].strip()
                k = e.end() if e else len(body)
            fields[name] = re.sub(r"\s+", " ", val).strip()
        entries.append({"type": etype, "key": key, "line": line, "fields": fields})
        i = j
    return entries


def _words(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"\\[a-zA-Z]+|[{}\\$]", "", s)
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split())


def title_sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _words(a), _words(b)).ratio()


def first_surname(author_field: str) -> str:
    first = author_field.split(" and ")[0].strip()
    sur = first.split(",")[0] if "," in first else (first.split()[-1] if first.split() else "")
    return _words(sur)


def _get(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https hosts
        return resp.read()


def lookup_arxiv(arxiv_id: str) -> Optional[Dict[str, Any]]:
    data = _get(f"https://export.arxiv.org/api/query?id_list={arxiv_id}")
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(data)
    entry = root.find("a:entry", ns)
    if entry is None:
        return None
    title = (entry.findtext("a:title", default="", namespaces=ns) or "").strip()
    if not title or title.lower() == "error":
        return None
    authors = [a.findtext("a:name", default="", namespaces=ns) for a in entry.findall("a:author", ns)]
    return {"source": f"arXiv:{arxiv_id}", "title": re.sub(r"\s+", " ", title), "authors": authors}


def _crossref_item(item: Dict[str, Any], source: str) -> Dict[str, Any]:
    authors = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in item.get("author", [])]
    title = (item.get("title") or [""])[0]
    return {"source": source, "title": title, "authors": authors, "doi": item.get("DOI")}


def lookup_doi(doi: str) -> Optional[Dict[str, Any]]:
    data = json.loads(_get(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"))
    return _crossref_item(data.get("message", {}), f"doi:{doi}")


def search_title(title: str, author: str = "") -> Optional[Dict[str, Any]]:
    q = urllib.parse.urlencode({"query.bibliographic": f"{title} {author}".strip(), "rows": 3})
    data = json.loads(_get(f"https://api.crossref.org/works?{q}"))
    items = data.get("message", {}).get("items", [])
    best = max(items, key=lambda it: title_sim(title, (it.get("title") or [""])[0]), default=None)
    hit = _crossref_item(best, "crossref-search") if best else None
    # arXiv title search as a second opinion for preprints
    try:
        aq = urllib.parse.quote(f'ti:"{_words(title)}"')
        root = ET.fromstring(_get(f"https://export.arxiv.org/api/query?search_query={aq}&max_results=3"))
        ns = {"a": "http://www.w3.org/2005/Atom"}
        for e in root.findall("a:entry", ns):
            t = re.sub(r"\s+", " ", e.findtext("a:title", default="", namespaces=ns) or "")
            if hit is None or title_sim(title, t) > title_sim(title, hit["title"]):
                hit = {"source": "arxiv-search", "title": t, "authors": [a.findtext("a:name", default="", namespaces=ns) for a in e.findall("a:author", ns)]}
    except Exception:  # noqa: BLE001
        pass
    return hit


def verify_entry(e: Dict[str, Any]) -> Dict[str, Any]:
    f = e["fields"]
    title, author = f.get("title", ""), f.get("author", "")
    blob = " ".join(f.get(k, "") for k in ("eprint", "note", "url", "journal", "howpublished"))
    m = ARXIV_RE.search(blob) or (re.match(r"^\d{4}\.\d{4,5}$", f.get("eprint", "")) and re.match(r"(\d{4}\.\d{4,5})", f["eprint"]))
    hit = None
    try:
        if m:
            hit = lookup_arxiv(m.group(1))
        elif f.get("doi"):
            hit = lookup_doi(f["doi"])
        if hit is None and title:
            hit = search_title(title, first_surname(author))
    except Exception as exc:  # noqa: BLE001
        return {"verdict": "ERROR", "detail": f"lookup failed: {exc}"}
    if hit is None:
        return {"verdict": "NOT_FOUND", "detail": "no arXiv/Crossref match"}
    sim = title_sim(title, hit["title"])
    sur = first_surname(author)
    author_ok = bool(sur) and any(sur in _words(a) for a in hit.get("authors", []))
    if sim >= 0.9 and author_ok:
        verdict = "OK"
    elif sim >= 0.9:
        verdict = "AUTHOR_MISMATCH"
    elif sim >= 0.7:
        verdict = "WEAK"
    else:
        verdict = "MISMATCH" if m or f.get("doi") else "NOT_FOUND"
    return {"verdict": verdict, "sim": round(sim, 3), "source": hit["source"], "found_title": hit["title"][:160],
            "found_first_author": (hit.get("authors") or [""])[0]}


def offline_checks(entries: List[Dict[str, Any]], root: Path) -> List[str]:
    out: List[str] = []
    seen: Dict[str, int] = {}
    for e in entries:
        if e["key"] in seen:
            out.append(f"duplicate key {e['key']} (L{seen[e['key']]} and L{e['line']})")
        seen[e["key"]] = e["line"]
        missing = [k for k in ("author", "title", "year") if not e["fields"].get(k)]
        if missing:
            out.append(f"{e['key']} (L{e['line']}): missing {', '.join(missing)}")
    cited: Dict[str, str] = {}
    for p in list((root / "paper").glob("*.tex")) + list((root / "paper").glob("*.md")):
        for m in CITE_RE.finditer(p.read_text(encoding="utf-8", errors="replace")):
            for k in m.group(1).split(","):
                cited.setdefault(k.strip(), p.name)
    for k, src in sorted(cited.items()):
        if k and k not in seen:
            out.append(f"cited but not in bib: {k} ({src})")
    unused = sorted(set(seen) - set(cited))
    if unused and cited:
        out.append(f"unused entries ({len(unused)}): {', '.join(unused[:12])}")
    return out


def cmd_lint_bib(args) -> int:
    root = repo_root()
    bib = Path(args.bib) if args.bib else root / "paper" / "references.bib"
    if not bib.is_absolute():
        bib = root / bib
    entries = parse_bib(bib.read_text(encoding="utf-8"))
    print(f"{bib.relative_to(root) if bib.is_relative_to(root) else bib}: {len(entries)} entries")
    problems = offline_checks(entries, root)
    for p in problems:
        print(f"  [structure] {p}")
    rc = 1 if any(p.startswith(("duplicate", "cited but")) for p in problems) else 0
    if args.offline:
        return rc
    cache_path = root / ".cache" / "bib_lint.json"
    cache: Dict[str, Any] = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    keys = set(args.keys.split(",")) if args.keys else None
    counts: Dict[str, int] = {}
    for e in entries:
        if keys and e["key"] not in keys:
            continue
        sig = hashlib.sha1(json.dumps(e["fields"], sort_keys=True).encode()).hexdigest()[:12]
        ck = f"{e['key']}:{sig}"
        if ck in cache and not args.refresh:
            res = cache[ck]
        else:
            res = verify_entry(e)
            if res["verdict"] != "ERROR":
                cache[ck] = res
            time.sleep(args.delay)
        counts[res["verdict"]] = counts.get(res["verdict"], 0) + 1
        if res["verdict"] != "OK" or args.verbose:
            extra = f" sim={res.get('sim')} via {res.get('source')}: \"{res.get('found_title', '')}\" ({res.get('found_first_author', '')})" if "sim" in res else f" {res.get('detail', '')}"
            print(f"  [{res['verdict']}] {e['key']} (L{e['line']}): \"{e['fields'].get('title', '')[:90]}\"{extra}")
        if res["verdict"] in ("MISMATCH", "NOT_FOUND", "AUTHOR_MISMATCH"):
            rc = 1
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=1))
    print("summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if rc:
        print("Fix or justify every NOT_FOUND/MISMATCH before citing (WEAK = check by hand).")
    return rc
