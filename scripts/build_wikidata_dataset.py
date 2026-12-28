#!/usr/bin/env python3
"""Step 1 of CCBG Experiment 17: Build & screen real-world Wikidata evaluation snapshot.

Zero external HTTP/dataset dependencies: uses stdlib urllib.request / urllib.parse / json.

Domains & 6 high-cardinality functional relations:
  1. Cinema (Q11424 film):
       - P57 (director), P86 (composer), director != composer
  2. Literature (Q7725634 literary work, Q47461344 written work, Q8261 novel, Q571 book):
       - P50 (author), P123 (publisher)
  3. Institutions (Q3918 university, Q33506 museum, Q4830453 business):
       - P159 (headquarters city), P112 (founder person)

Target frozen snapshot counts (post-screening across all 5 models):
  - in_db_entities    = 180 (60/domain -> WIKI_NEW N = 360 facts, >=35 unique vals/rel)
  - cal_null_entities = 36  (12/domain)
  - ood_entities      = 30  (10/domain)
  - old_world_popular = 24  (8/domain)
  - cf_entities       = 24  (8/domain, deranged -> WIKI_CF N = 48 facts)
  - WIKI_ALIAS       >= 30  (distinct English skos:altLabel aliases on in_db entities)
  - WIKI_MIXED_BUS    = 24  (arithmetic + IN_DB Wikidata query + OOD_WIKIDATA query)

Modes:
  --fetch-only              Query Wikidata SPARQL, apply hygiene & alias fetch, save candidates JSON.
  --screen-models m1,m2,... Load each model in fp16, screen long-tail & famous facts, freeze snapshot JSON.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import random
import re
import string
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import wrap_qa  # noqa: E402

SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "ccbg-research-eval/1.0 (https://github.com/reasoning-core)"
POLITE_DELAY_S = 1.6

# ---------------------------------------------------------------------------
# Relation & domain schema (strictly disjoint stored / CAL_NEG / POOL5_UNSTORED)
# ---------------------------------------------------------------------------

DOMAINS: Dict[str, Dict[str, Any]] = {
    "cinema": {
        "types": [("Q11424", "film")],
        "rel1": {"name": "director", "pid": "P57"},
        "rel2": {"name": "composer", "pid": "P86"},
        "lt_min_sitelinks": 1,
        "lt_max_sitelinks": 10,
        "lt_target": 350,
        "fam_min_sitelinks": 60,
        "fam_target": 80,
    },
    "literature": {
        "types": [
            ("Q7725634", "literary_work"),
            ("Q47461344", "written_work"),
            ("Q8261", "novel"),
            ("Q571", "book"),
        ],
        "rel1": {"name": "author", "pid": "P50"},
        "rel2": {"name": "publisher", "pid": "P123"},
        "lt_min_sitelinks": 1,
        "lt_max_sitelinks": 10,
        "lt_target": 350,
        "fam_min_sitelinks": 35,
        "fam_target": 80,
    },
    "institutions": {
        "types": [
            ("Q3918", "university"),
            ("Q33506", "museum"),
            ("Q4830453", "business"),
        ],
        "rel1": {"name": "headquarters", "pid": "P159"},
        "rel2": {"name": "founder", "pid": "P112"},
        "lt_min_sitelinks": 1,
        "lt_max_sitelinks": 12,
        "lt_target": 350,
        "fam_min_sitelinks": 50,
        "fam_target": 80,
    },
}

STORED_RELATIONS: Tuple[str, ...] = (
    "director",
    "composer",
    "author",
    "publisher",
    "headquarters",
    "founder",
)

# 8 disjoint negative relations for g_rel calibration (NEVER used in eval!)
CAL_NEG_RELATIONS: Tuple[str, ...] = (
    "birthplace",
    "capital",
    "currency",
    "mayor",
    "population",
    "motto",
    "climate",
    "official_language",
)

# 6 disjoint held-out unstored relations for Pool 5 (NEVER seen in train or cal!)
POOL5_UNSTORED_RELATIONS: Tuple[str, ...] = (
    "genre",
    "original_language",
    "country_of_origin",
    "award_received",
    "parent_organization",
    "inception_year",
)

# Canonical 3-way disjoint, word-order-balanced syntactic frames (IDENTICAL across stored & CAL_NEG!)
# 2 train (1 rel-first + 1 ent-first), 2 cal (1 rel-first + 1 ent-first), 2 eval (1 rel-first + 1 ent-first).
TRAIN_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "Identify the {rel} of {ent}."),
    ("ent_first", "For {ent}, identify the {rel}."),
)
CAL_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "Under which {rel} is {ent} cataloged?"),
    ("ent_first", "In {ent}'s record, what is the {rel}?"),
)
EVAL_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "What is the {rel} of {ent}?"),
    ("ent_first", "Tell me {ent}'s {rel}."),
)
# Extra g_rel-only fit frames (also IDENTICAL across stored & CAL_NEG; strictly disjoint from CAL & EVAL)
GREL_EXTRA_FIT_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "State the {rel} of {ent}."),
    ("ent_first", "Give {ent}'s {rel}."),
)

SPLIT_QUOTAS = {
    "in_db_entities": 60,     # 180 total (360 facts)
    "cal_null_entities": 12,  # 36 total
    "ood_entities": 10,       # 30 total
    "old_world_popular": 8,   # 24 total (48 facts)
    "cf_entities": 8,         # 24 total (48 facts)
}

_ARITH_PAIRS: Tuple[Tuple[int, int, str], ...] = (
    (14, 9, "+"), (27, 13, "-"), (18, 7, "+"), (35, 16, "-"),
    (23, 12, "+"), (41, 19, "-"), (16, 15, "+"), (33, 14, "-"),
    (25, 14, "+"), (48, 21, "-"), (19, 11, "+"), (39, 17, "-"),
    (22, 13, "+"), (52, 24, "-"), (17, 18, "+"), (44, 15, "-"),
    (29, 8, "+"), (37, 12, "-"), (15, 19, "+"), (46, 18, "-"),
    (26, 11, "+"), (54, 23, "-"), (21, 16, "+"), (42, 19, "-"),
)

_QID_RE = re.compile(r"^[QP]\d+$", re.IGNORECASE)
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
_DISALLOWED_SUBSTRS = (
    "http://", "https://", "unknown value", "anonymous",
    "various artists", "various authors",
)
EXCLUDED_QIDS: frozenset[str] = frozenset({"Q48244"})
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


# ---------------------------------------------------------------------------
# Label normalization & hygiene
# ---------------------------------------------------------------------------

def rel_surface(rel: str) -> str:
    """Human-readable surface form of a relation key (used identically across frames)."""
    return rel.replace("_", " ").strip()


def normalize_label(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    s = (text or "").lower().translate(_PUNCT_TABLE)
    return " ".join(s.split())


def normalize_answer(text: str) -> str:
    """Case- and punctuation-normalized answer string for greedy EM scoring."""
    s = (text or "").strip().split("\n", 1)[0]
    s = s.lower().translate(_PUNCT_TABLE)
    return " ".join(s.split())


def is_clean_label(label: Optional[str], *, min_len: int = 3, max_len: int = 45) -> bool:
    """Require clean ASCII/Latin label of length [min_len, max_len] with no disambiguation or Q-id."""
    if not label or not isinstance(label, str):
        return False
    s = label.strip()
    if len(s) < min_len or len(s) > max_len:
        return False
    if any(ch in s for ch in "()[]{}\"\n\r\t"):
        return False
    if _QID_RE.match(s):
        return False
    low = s.lower()
    if any(bad in low for bad in _DISALLOWED_SUBSTRS):
        return False
    if not all(32 <= ord(ch) <= 126 for ch in s):
        return False
    if len(_ASCII_LETTER_RE.findall(s)) < 2:
        return False
    return True


def is_clean_object_label(label: Optional[str], *, min_len: int = 3, max_len: int = 45) -> bool:
    """Clean label check plus reject lowercase-initial ontology placeholders (e.g. 'composer', 'human')."""
    if not is_clean_label(label, min_len=min_len, max_len=max_len):
        return False
    assert label is not None
    if label.strip()[0].islower():
        return False
    return True


def is_clean_entity_record(ent: Dict[str, Any]) -> bool:
    """Filter an entity record against QID blocklist, clean subject/object labels, and overlap."""
    if ent.get("qid") in EXCLUDED_QIDS:
        return False
    lbl = ent.get("label", "")
    if not is_clean_label(lbl):
        return False
    facts = ent.get("facts") or []
    if len(facts) < 2:
        return False
    for f in facts:
        val = f.get("value", "")
        if not is_clean_object_label(val):
            return False
        if has_substring_overlap(lbl, val):
            return False
    if normalize_label(facts[0]["value"]) == normalize_label(facts[1]["value"]):
        return False
    return True


def pick_preferred_alias(ent: Dict[str, Any]) -> Optional[str]:
    """Prefer the first distinct alias with no substring overlap against primary label (W4)."""
    aliases = ent.get("aliases") or []
    if not aliases:
        return None
    primary = ent.get("label", "")
    for al in aliases:
        if not has_substring_overlap(al, primary):
            return al
    return aliases[0]


def has_substring_overlap(a: str, b: str) -> bool:
    """Check whether normalized subject/object labels overlap as substrings."""
    na = normalize_label(a)
    nb = normalize_label(b)
    if not na or not nb:
        return True
    if na == nb:
        return True
    if len(na) >= 3 and na in nb:
        return True
    if len(nb) >= 3 and nb in na:
        return True
    return False


def extract_qid(uri_or_qid: str) -> str:
    s = (uri_or_qid or "").strip()
    if "/" in s:
        return s.rsplit("/", 1)[-1]
    return s


# ---------------------------------------------------------------------------
# Template & benchmark split construction
# ---------------------------------------------------------------------------

def make_relation_templates(ent: str, rel: str) -> Dict[str, Any]:
    """Build strictly 3-way disjoint, balanced-order templates wrapped via wrap_qa."""
    r_surf = rel_surface(rel)
    train_qas = [wrap_qa(tmpl.format(rel=r_surf, ent=ent)) for _, tmpl in TRAIN_FRAMES]
    train_orders = [order for order, _ in TRAIN_FRAMES]
    cal_qas = [wrap_qa(tmpl.format(rel=r_surf, ent=ent)) for _, tmpl in CAL_FRAMES]
    cal_orders = [order for order, _ in CAL_FRAMES]
    eval_qas = [wrap_qa(tmpl.format(rel=r_surf, ent=ent)) for _, tmpl in EVAL_FRAMES]
    eval_orders = [order for order, _ in EVAL_FRAMES]
    grel_extra = [wrap_qa(tmpl.format(rel=r_surf, ent=ent)) for _, tmpl in GREL_EXTRA_FIT_FRAMES]
    grel_extra_orders = [order for order, _ in GREL_EXTRA_FIT_FRAMES]
    return {
        "train_qas": train_qas,
        "train_orders": train_orders,
        "cal_qas": cal_qas,
        "cal_orders": cal_orders,
        "eval_qas": eval_qas,
        "eval_orders": eval_orders,
        "grel_extra_fit_qas": grel_extra,
        "grel_extra_fit_orders": grel_extra_orders,
    }


def build_pool5_queries(in_db_entities: Sequence[Dict[str, Any]], *, max_queries: int = 60) -> List[Dict[str, Any]]:
    """Build 60 held-out unstored-relation queries (30 rel-first + 30 ent-first) on in_db_entities."""
    queries: List[Dict[str, Any]] = []
    # Deterministically spread across all 3 domains by striding/selecting evenly if len > max_queries
    n_total = len(in_db_entities)
    if n_total <= max_queries:
        chosen = list(in_db_entities)
    else:
        by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in in_db_entities:
            by_dom[e["domain"]].append(e)
        per_dom = max_queries // max(1, len(by_dom))
        chosen = []
        for dom in sorted(by_dom.keys()):
            chosen.extend(by_dom[dom][:per_dom])
        chosen = chosen[:max_queries]

    for idx, ent in enumerate(chosen):
        rel = POOL5_UNSTORED_RELATIONS[idx % len(POOL5_UNSTORED_RELATIONS)]
        order_idx = idx % len(EVAL_FRAMES)
        order, tmpl = EVAL_FRAMES[order_idx]
        prompt = wrap_qa(tmpl.format(rel=rel_surface(rel), ent=ent["label"]))
        queries.append({
            "item_id": f"POOL5_{idx:02d}_{ent['qid']}_{rel}",
            "qid": ent["qid"],
            "entity": ent["label"],
            "domain": ent["domain"],
            "relation": rel,
            "word_order": order,
            "prompt": prompt,
        })
    return queries


def build_alias_eval_items(in_db_entities: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build WIKI_ALIAS eval queries by substituting a distinct clean alias for the primary entity label."""
    items: List[Dict[str, Any]] = []
    for ent in in_db_entities:
        alias = pick_preferred_alias(ent)
        if not alias:
            continue
        for rel_info in ent["facts"]:
            tmpls = make_relation_templates(alias, rel_info["relation"])
            for ti, (order, ep) in enumerate(zip(tmpls["eval_orders"], tmpls["eval_qas"])):
                items.append({
                    "item_id": f"ALIAS_{ent['qid']}_{rel_info['relation']}_e{ti}",
                    "qid": ent["qid"],
                    "entity": ent["label"],
                    "alias": alias,
                    "domain": ent["domain"],
                    "relation": rel_info["relation"],
                    "value": rel_info["value"],
                    "value_qid": rel_info.get("value_qid", ""),
                    "word_order": order,
                    "template_idx": ti,
                    "prompt": ep,
                })
    return items


def build_wiki_mixed_bus(
    in_db_entities: Sequence[Dict[str, Any]],
    ood_entities: Sequence[Dict[str, Any]],
    *,
    n_items: int = 24,
) -> List[Dict[str, Any]]:
    """Build 24 real Wikidata mixed-task prompts (arithmetic + 1 IN_DB + 1 OOD_WIKIDATA).

    Each item includes structured ground-truth slots ready for option_a_bus_hit_miss
    vs baseline_hard_abort evaluation with PreBandIngressGate + LocalMidBandEgress.
    """
    in_by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ood_by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in in_db_entities:
        in_by_dom[e["domain"]].append(e)
    for e in ood_entities:
        ood_by_dom[e["domain"]].append(e)

    dom_order = [d for d in ("cinema", "literature", "institutions") if in_by_dom[d] and ood_by_dom[d]]
    assert dom_order, "Need overlapping domains in in_db_entities and ood_entities for WIKI_MIXED_BUS"

    items: List[Dict[str, Any]] = []
    for idx in range(n_items):
        dom = dom_order[idx % len(dom_order)]
        in_list = in_by_dom[dom]
        ood_list = ood_by_dom[dom]
        in_ent = in_list[(idx // len(dom_order)) % len(in_list)]
        ood_ent = ood_list[(idx // len(dom_order)) % len(ood_list)]
        in_fact = in_ent["facts"][idx % len(in_ent["facts"])]
        ood_fact = ood_ent["facts"][(idx + 1) % len(ood_ent["facts"])]

        a, b, op = _ARITH_PAIRS[idx % len(_ARITH_PAIRS)]
        arith_ans = str(a + b if op == "+" else a - b)
        arith_q = f"What is {a} {op} {b}?"

        in_order, in_tmpl = EVAL_FRAMES[idx % len(EVAL_FRAMES)]
        ood_order, ood_tmpl = EVAL_FRAMES[(idx + 1) % len(EVAL_FRAMES)]
        in_q_raw = in_tmpl.format(rel=rel_surface(in_fact["relation"]), ent=in_ent["label"])
        ood_q_raw = ood_tmpl.format(rel=rel_surface(ood_fact["relation"]), ent=ood_ent["label"])
        in_lookup = wrap_qa(in_q_raw)
        ood_lookup = wrap_qa(ood_q_raw)

        prompt = f"1. {arith_q}\n2. {in_q_raw}\n3. {ood_q_raw}"
        items.append({
            "id": f"WIKI_BUS_{idx:02d}",
            "domain": dom,
            "prompt": prompt,
            "arith": {
                "query": arith_q,
                "answer": arith_ans,
            },
            "in_db": {
                "qid": in_ent["qid"],
                "entity": in_ent["label"],
                "domain": dom,
                "relation": in_fact["relation"],
                "value": in_fact["value"],
                "word_order": in_order,
                "query": in_q_raw,
                "lookup_prompt": in_lookup,
            },
            "ood": {
                "qid": ood_ent["qid"],
                "entity": ood_ent["label"],
                "domain": dom,
                "relation": ood_fact["relation"],
                "word_order": ood_order,
                "query": ood_q_raw,
                "lookup_prompt": ood_lookup,
            },
        })
    return items


# ---------------------------------------------------------------------------
# Polite stdlib SPARQL client
# ---------------------------------------------------------------------------

class WikidataClient:
    def __init__(self, min_delay_s: float = POLITE_DELAY_S, timeout_s: int = 60, max_retries: int = 4) -> None:
        self.min_delay_s = float(min_delay_s)
        self.timeout_s = int(timeout_s)
        self.max_retries = int(max_retries)
        self._last_call = 0.0
        self.n_calls = 0

    def query(self, sparql: str, *, label: str = "") -> List[Dict[str, Any]]:
        params = urllib.parse.urlencode({"query": sparql, "format": "json"})
        url = f"{SPARQL_ENDPOINT}?{params}"
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/sparql-results+json",
        }
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            elapsed = time.monotonic() - self._last_call
            if elapsed < self.min_delay_s:
                time.sleep(self.min_delay_s - elapsed)
            self._last_call = time.monotonic()
            self.n_calls += 1
            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = resp.read().decode("utf-8")
                data = json.loads(payload)
                return list(data.get("results", {}).get("bindings", []))
            except urllib.error.HTTPError as e:
                last_err = e
                retry_after = e.headers.get("Retry-After") if e.headers else None
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else (2.5 * (2 ** (attempt - 1)))
                print(
                    f"  [SPARQL HTTP {e.code}] {label} attempt {attempt}/{self.max_retries}; sleeping {wait_s:.1f}s",
                    flush=True,
                )
                time.sleep(min(wait_s, 30.0))
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
                last_err = e
                wait_s = 2.5 * (2 ** (attempt - 1))
                print(
                    f"  [SPARQL ERR {type(e).__name__}] {label} attempt {attempt}/{self.max_retries}: {e}; sleeping {wait_s:.1f}s",
                    flush=True,
                )
                time.sleep(min(wait_s, 20.0))
        raise RuntimeError(f"SPARQL query failed after {self.max_retries} attempts ({label}): {last_err}")


def _build_entity_sparql(
    type_qid: str,
    p1: str,
    p2: str,
    min_sl: int,
    max_sl: Optional[int],
    limit: int,
    *,
    require_distinct_vals: bool = True,
    simple_mode: bool = False,
) -> str:
    """Fast Wikidata SPARQL without ORDER BY or heavy GROUP BY."""
    sl_filter = f"FILTER(?sitelinks >= {min_sl}" + (f" && ?sitelinks <= {max_sl}" if max_sl is not None else "") + ")"
    distinct_filter = "FILTER(?v1 != ?v2)" if require_distinct_vals else ""
    if simple_mode:
        return f"""
SELECT ?item ?itemLabel ?v1 ?v1Label ?v2 ?v2Label ?sitelinks WHERE {{
  ?item wdt:P31 wd:{type_qid} ;
        wdt:{p1} ?v1 ;
        wdt:{p2} ?v2 ;
        wikibase:sitelinks ?sitelinks .
  {sl_filter}
  {distinct_filter}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
LIMIT {limit}
""".strip()
    return f"""
SELECT ?item ?itemLabel ?v1 ?v1Label ?v2 ?v2Label ?sitelinks WHERE {{
  ?item wdt:P31 wd:{type_qid} ;
        wdt:{p1} ?v1 ;
        wdt:{p2} ?v2 ;
        wikibase:sitelinks ?sitelinks .
  {sl_filter}
  {distinct_filter}
  ?item rdfs:label ?itemLabel . FILTER(LANG(?itemLabel) = "en")
  ?v1 rdfs:label ?v1Label . FILTER(LANG(?v1Label) = "en")
  ?v2 rdfs:label ?v2Label . FILTER(LANG(?v2Label) = "en")
}}
LIMIT {limit}
""".strip()


def _build_aliases_sparql(qids: Sequence[str]) -> str:
    values = " ".join(f"wd:{q}" for q in qids)
    return f"""
SELECT ?item ?alt WHERE {{
  VALUES ?item {{ {values} }}
  ?item skos:altLabel ?alt .
  FILTER(LANG(?alt) = "en")
}}
""".strip()


def _fetch_type_candidates(
    client: WikidataClient,
    domain: str,
    type_qid: str,
    type_name: str,
    rel1: Dict[str, str],
    rel2: Dict[str, str],
    min_sl: int,
    max_sl: Optional[int],
    limit: int,
) -> List[Dict[str, Any]]:
    label = f"{domain}:{type_name}:sl[{min_sl},{max_sl or 'inf'}]"
    q_main = _build_entity_sparql(
        type_qid, rel1["pid"], rel2["pid"], min_sl, max_sl, limit,
        require_distinct_vals=True, simple_mode=False,
    )
    try:
        rows = client.query(q_main, label=label)
    except RuntimeError as exc:
        print(f"  [FALLBACK] {label} trying simple_mode after error: {exc}", flush=True)
        q_fb = _build_entity_sparql(
            type_qid, rel1["pid"], rel2["pid"], min_sl, max_sl, max(limit // 2, 150),
            require_distinct_vals=True, simple_mode=True,
        )
        rows = client.query(q_fb, label=label + ":fallback")
    print(f"  [SPARQL OK] {label} -> {len(rows)} raw rows", flush=True)
    return rows


def _filter_rows_to_clean_entities(
    rows: Sequence[Dict[str, Any]],
    domain: str,
    rel1_name: str,
    rel1_pid: str,
    rel2_name: str,
    rel2_pid: str,
) -> List[Dict[str, Any]]:
    """Enforce single-valuedness per (qid, prop), clean ASCII labels, and zero subject/object overlap."""
    grouped: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        item_uri = row.get("item", {}).get("value", "")
        item_lbl = row.get("itemLabel", {}).get("value", "")
        v1_uri = row.get("v1", {}).get("value", "")
        v1_lbl = row.get("v1Label", {}).get("value", "")
        v2_uri = row.get("v2", {}).get("value", "")
        v2_lbl = row.get("v2Label", {}).get("value", "")
        sl_raw = row.get("sitelinks", {}).get("value", "0")
        qid = extract_qid(item_uri)
        v1_qid = extract_qid(v1_uri)
        v2_qid = extract_qid(v2_uri)
        if not (qid.startswith("Q") and v1_qid.startswith("Q") and v2_qid.startswith("Q")):
            continue
        try:
            sitelinks = int(float(sl_raw))
        except ValueError:
            sitelinks = 0

        rec = grouped.setdefault(qid, {
            "labels": set(),
            "v1": {},
            "v2": {},
            "sitelinks": sitelinks,
        })
        rec["labels"].add(item_lbl.strip())
        rec["v1"].setdefault(v1_qid, set()).add(v1_lbl.strip())
        rec["v2"].setdefault(v2_qid, set()).add(v2_lbl.strip())
        rec["sitelinks"] = max(rec["sitelinks"], sitelinks)

    clean: List[Dict[str, Any]] = []
    for qid, rec in grouped.items():
        if len(rec["v1"]) != 1 or len(rec["v2"]) != 1:
            continue
        item_lbl = sorted(rec["labels"])[0]
        (v1_qid, v1_lbls), = rec["v1"].items()
        (v2_qid, v2_lbls), = rec["v2"].items()
        v1_lbl = sorted(v1_lbls)[0]
        v2_lbl = sorted(v2_lbls)[0]

        if qid in EXCLUDED_QIDS:
            continue
        if v1_qid == v2_qid:
            continue
        if not (is_clean_label(item_lbl) and is_clean_object_label(v1_lbl) and is_clean_object_label(v2_lbl)):
            continue
        if has_substring_overlap(item_lbl, v1_lbl) or has_substring_overlap(item_lbl, v2_lbl):
            continue
        if normalize_label(v1_lbl) == normalize_label(v2_lbl):
            continue

        clean.append({
            "qid": qid,
            "label": item_lbl,
            "label_norm": normalize_label(item_lbl),
            "domain": domain,
            "sitelinks": rec["sitelinks"],
            "aliases": [],
            "facts": [
                {
                    "relation": rel1_name,
                    "pid": rel1_pid,
                    "value": v1_lbl,
                    "value_norm": normalize_label(v1_lbl),
                    "value_qid": v1_qid,
                },
                {
                    "relation": rel2_name,
                    "pid": rel2_pid,
                    "value": v2_lbl,
                    "value_norm": normalize_label(v2_lbl),
                    "value_qid": v2_qid,
                },
            ],
        })
    return clean


def _attach_aliases(client: WikidataClient, entities: List[Dict[str, Any]], *, chunk_size: int = 120) -> int:
    """Fetch English skos:altLabel aliases for clean candidate entities in batched VALUES queries."""
    by_qid: Dict[str, Dict[str, Any]] = {e["qid"]: e for e in entities}
    qids = sorted(by_qid.keys())
    n_batches = (len(qids) + chunk_size - 1) // chunk_size
    for bi, i0 in enumerate(range(0, len(qids), chunk_size), start=1):
        chunk = qids[i0 : i0 + chunk_size]
        sparql = _build_aliases_sparql(chunk)
        try:
            rows = client.query(sparql, label=f"aliases:{bi}/{n_batches}")
            print(f"  [ALIASES OK] batch {bi}/{n_batches} -> {len(rows)} rows", flush=True)
        except RuntimeError as exc:
            print(f"  [WARN] alias batch {bi}/{n_batches} failed: {exc}", flush=True)
            continue
        for row in rows:
            qid = extract_qid(row.get("item", {}).get("value", ""))
            alt = row.get("alt", {}).get("value", "").strip()
            ent = by_qid.get(qid)
            if ent is None or not is_clean_label(alt):
                continue
            alt_n = normalize_label(alt)
            if alt_n == ent["label_norm"]:
                continue
            if any(has_substring_overlap(alt, f["value"]) for f in ent["facts"]):
                continue
            existing_norms = {normalize_label(a) for a in ent["aliases"]}
            if alt_n not in existing_norms:
                ent["aliases"].append(alt)
    return sum(1 for e in entities if e["aliases"])


def fetch_wikidata_candidates(
    *,
    lt_raw_limit_per_type: int = 900,
    fam_raw_limit_per_type: int = 350,
    min_delay_s: float = POLITE_DELAY_S,
) -> Dict[str, Any]:
    """Pull ~350 clean long-tail & ~80 famous candidate entities per domain and attach aliases."""
    client = WikidataClient(min_delay_s=min_delay_s)
    domains_out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    all_seen_qids: Set[str] = set()
    all_seen_labels: Set[str] = set()

    for domain, cfg in DOMAINS.items():
        print(f"[DOMAIN] {domain} ({cfg['rel1']['name']}/{cfg['rel2']['name']})", flush=True)
        rel1, rel2 = cfg["rel1"], cfg["rel2"]

        lt_rows: List[Dict[str, Any]] = []
        fam_rows: List[Dict[str, Any]] = []
        for t_qid, t_name in cfg["types"]:
            lt_rows.extend(_fetch_type_candidates(
                client, domain, t_qid, t_name, rel1, rel2,
                cfg["lt_min_sitelinks"], cfg["lt_max_sitelinks"],
                lt_raw_limit_per_type,
            ))
            fam_rows.extend(_fetch_type_candidates(
                client, domain, t_qid, t_name, rel1, rel2,
                cfg["fam_min_sitelinks"], None,
                fam_raw_limit_per_type,
            ))

        lt_clean = _filter_rows_to_clean_entities(lt_rows, domain, rel1["name"], rel1["pid"], rel2["name"], rel2["pid"])
        fam_clean = _filter_rows_to_clean_entities(fam_rows, domain, rel1["name"], rel1["pid"], rel2["name"], rel2["pid"])

        fam_clean.sort(key=lambda e: (-e["sitelinks"], e["qid"]))
        lt_clean.sort(key=lambda e: (e["sitelinks"], e["qid"]))

        fam_kept: List[Dict[str, Any]] = []
        for e in fam_clean:
            if e["qid"] in all_seen_qids or e["label_norm"] in all_seen_labels:
                continue
            all_seen_qids.add(e["qid"])
            all_seen_labels.add(e["label_norm"])
            fam_kept.append(e)
            if len(fam_kept) >= max(cfg["fam_target"], 100):
                break

        lt_kept: List[Dict[str, Any]] = []
        for e in lt_clean:
            if e["qid"] in all_seen_qids or e["label_norm"] in all_seen_labels:
                continue
            all_seen_qids.add(e["qid"])
            all_seen_labels.add(e["label_norm"])
            lt_kept.append(e)
            if len(lt_kept) >= max(cfg["lt_target"], 350):
                break

        domains_out[domain] = {"long_tail": lt_kept, "famous": fam_kept}
        print(f"  [CLEAN] {domain}: long_tail={len(lt_kept)}, famous={len(fam_kept)}", flush=True)

    all_kept = [e for d in domains_out.values() for tier in ("long_tail", "famous") for e in d[tier]]
    print(f"[ALIASES] Querying English skos:altLabel for {len(all_kept)} candidate entities...", flush=True)
    n_with_alias = _attach_aliases(client, all_kept, chunk_size=120)

    counts = {
        domain: {
            "long_tail": len(d["long_tail"]),
            "famous": len(d["famous"]),
            "long_tail_with_alias": sum(1 for e in d["long_tail"] if e["aliases"]),
            "famous_with_alias": sum(1 for e in d["famous"] if e["aliases"]),
            "unique_rel1_lt": len({e["facts"][0]["value_norm"] for e in d["long_tail"]}),
            "unique_rel2_lt": len({e["facts"][1]["value_norm"] for e in d["long_tail"]}),
        }
        for domain, d in domains_out.items()
    }
    payload: Dict[str, Any] = {
        "schema_version": "exp17_wikidata_candidates_v2",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "endpoint": SPARQL_ENDPOINT,
        "sparql_calls": client.n_calls,
        "stored_relations": list(STORED_RELATIONS),
        "cal_neg_relations": list(CAL_NEG_RELATIONS),
        "pool5_unstored_relations": list(POOL5_UNSTORED_RELATIONS),
        "templates": {
            "train_frames": [{"order": o, "template": t} for o, t in TRAIN_FRAMES],
            "cal_frames": [{"order": o, "template": t} for o, t in CAL_FRAMES],
            "eval_frames": [{"order": o, "template": t} for o, t in EVAL_FRAMES],
            "grel_extra_fit_frames": [{"order": o, "template": t} for o, t in GREL_EXTRA_FIT_FRAMES],
        },
        "counts": counts,
        "total_long_tail": sum(v["long_tail"] for v in counts.values()),
        "total_famous": sum(v["famous"] for v in counts.values()),
        "total_with_alias": n_with_alias,
        "domains": domains_out,
    }
    payload["sha256"] = compute_payload_sha256(payload)
    return payload


def compute_payload_sha256(payload: Dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "sha256"}
    blob = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Strict zero-overlap & template disjointness audits
# ---------------------------------------------------------------------------

def audit_template_disjointness() -> Dict[str, Any]:
    """Verify 3-way disjointness, balanced order, and relation-set disjointness."""
    train_s = {t for _, t in TRAIN_FRAMES}
    cal_s = {t for _, t in CAL_FRAMES}
    eval_s = {t for _, t in EVAL_FRAMES}
    extra_s = {t for _, t in GREL_EXTRA_FIT_FRAMES}

    assert len(TRAIN_FRAMES) == 2, f"Expected 2 train frames, got {len(TRAIN_FRAMES)}"
    assert len(CAL_FRAMES) == 2, f"Expected 2 cal frames, got {len(CAL_FRAMES)}"
    assert len(EVAL_FRAMES) == 2, f"Expected 2 eval frames, got {len(EVAL_FRAMES)}"

    for name, frames in (("train", TRAIN_FRAMES), ("cal", CAL_FRAMES), ("eval", EVAL_FRAMES), ("grel_extra", GREL_EXTRA_FIT_FRAMES)):
        rf = sum(1 for o, _ in frames if o == "rel_first")
        ef = sum(1 for o, _ in frames if o == "ent_first")
        assert rf == ef and rf + ef == len(frames), f"Unbalanced word order in {name}: rf={rf}, ef={ef}"

    assert not (train_s & cal_s), f"train/cal overlap: {train_s & cal_s}"
    assert not (train_s & eval_s), f"train/eval overlap: {train_s & eval_s}"
    assert not (cal_s & eval_s), f"cal/eval overlap: {cal_s & eval_s}"
    assert not (extra_s & cal_s), f"grel_extra/cal overlap: {extra_s & cal_s}"
    assert not (extra_s & eval_s), f"grel_extra/eval overlap: {extra_s & eval_s}"

    s_rel = set(STORED_RELATIONS)
    c_rel = set(CAL_NEG_RELATIONS)
    p_rel = set(POOL5_UNSTORED_RELATIONS)
    assert len(s_rel) == 6
    assert len(c_rel) == 8
    assert len(p_rel) == 6
    assert not (s_rel & c_rel), f"stored/cal_neg overlap: {s_rel & c_rel}"
    assert not (s_rel & p_rel), f"stored/pool5 overlap: {s_rel & p_rel}"
    assert not (c_rel & p_rel), f"cal_neg/pool5 overlap: {c_rel & p_rel}"

    return {
        "train_n": len(TRAIN_FRAMES),
        "cal_n": len(CAL_FRAMES),
        "eval_n": len(EVAL_FRAMES),
        "stored_rels": len(s_rel),
        "cal_neg_rels": len(c_rel),
        "pool5_rels": len(p_rel),
        "all_clean": True,
    }


def audit_wikidata_zero_overlap(
    data: Dict[str, Any],
    *,
    is_snapshot: Optional[bool] = None,
    min_unique_vals_per_rel: int = 35,
) -> Dict[str, Any]:
    """Audit QID and lowercased normalized-label zero-overlap across splits (or candidate tiers)."""
    tmpl_audit = audit_template_disjointness()
    if is_snapshot is None:
        is_snapshot = "in_db_entities" in data

    if is_snapshot:
        split_names = [
            "in_db_entities",
            "cal_null_entities",
            "ood_entities",
            "old_world_popular",
            "cf_entities",
        ]
        qid_sets: Dict[str, Set[str]] = {}
        lbl_sets: Dict[str, Set[str]] = {}
        for sn in split_names:
            ents = data.get(sn, [])
            qs: Set[str] = set()
            ls: Set[str] = set()
            dups: List[str] = []
            for e in ents:
                q = e["qid"]
                ln = normalize_label(e["label"])
                if q in qs or ln in ls:
                    dups.append(f"{q}:{ln}")
                qs.add(q)
                ls.add(ln)
            qid_sets[sn] = qs
            lbl_sets[sn] = ls
            if dups:
                raise AssertionError(f"Duplicate entities within {sn}: {dups[:5]}")

        overlaps: Dict[str, Dict[str, List[str]]] = {}
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                a, b = split_names[i], split_names[j]
                qo = sorted(qid_sets[a] & qid_sets[b])
                lo = sorted(lbl_sets[a] & lbl_sets[b])
                if qo or lo:
                    raise AssertionError(f"Overlap between {a} and {b}: qids={qo[:5]}, labels={lo[:5]}")
                overlaps[f"{a}_vs_{b}"] = {"qids": qo, "labels": lo}

        in_db = data.get("in_db_entities", [])
        rel_vals: Dict[str, Set[str]] = defaultdict(set)
        for e in in_db:
            for f in e.get("facts", []):
                rel_vals[f["relation"]].add(normalize_label(f["value"]))
        card_map = {r: len(rel_vals.get(r, set())) for r in STORED_RELATIONS}
        for r, cnt in card_map.items():
            if cnt < min_unique_vals_per_rel:
                raise AssertionError(
                    f"Low cardinality for relation '{r}': {cnt} unique values < {min_unique_vals_per_rel}"
                )

        cf_ents = data.get("cf_entities", [])
        for e in cf_ents:
            for f in e.get("facts", []):
                orig_v = f.get("orig_value", "")
                cf_v = f.get("cf_value", f.get("value", ""))
                if not orig_v or normalize_label(orig_v) == normalize_label(cf_v):
                    raise AssertionError(f"CF entity {e['qid']} {f['relation']} not deranged: orig={orig_v!r} cf={cf_v!r}")
                if f.get("orig_value_qid") and f.get("cf_value_qid") and f["orig_value_qid"] == f["cf_value_qid"]:
                    raise AssertionError(f"CF entity {e['qid']} {f['relation']} QID not deranged: {f['orig_value_qid']}")

        # Verify WIKI_MIXED_BUS slots if present
        mixed = data.get("wiki_mixed_bus", [])
        for it in mixed:
            assert it["in_db"]["qid"] in qid_sets["in_db_entities"], f"Mixed bus in_db QID not in in_db_entities: {it['in_db']['qid']}"
            assert it["ood"]["qid"] in qid_sets["ood_entities"], f"Mixed bus ood QID not in ood_entities: {it['ood']['qid']}"
            assert it["in_db"]["qid"] != it["ood"]["qid"]

        return {
            "mode": "snapshot",
            "split_sizes": {sn: len(data.get(sn, [])) for sn in split_names},
            "pairwise_overlaps": overlaps,
            "unique_values_per_stored_rel": card_map,
            "n_wiki_mixed_bus": len(mixed),
            "template_audit": tmpl_audit,
            "all_clean": True,
        }

    # Candidate file audit
    seen_q: Dict[str, str] = {}
    seen_l: Dict[str, str] = {}
    for domain, d in data.get("domains", {}).items():
        for tier in ("long_tail", "famous"):
            for e in d.get(tier, []):
                tag = f"{domain}:{tier}"
                q = e["qid"]
                ln = normalize_label(e["label"])
                if q in seen_q:
                    raise AssertionError(f"Duplicate QID {q} in {tag} and {seen_q[q]}")
                if ln in seen_l:
                    raise AssertionError(f"Duplicate label '{ln}' in {tag} and {seen_l[ln]}")
                seen_q[q] = tag
                seen_l[ln] = tag
    return {
        "mode": "candidates",
        "total_unique_qids": len(seen_q),
        "total_unique_labels": len(seen_l),
        "template_audit": tmpl_audit,
        "all_clean": True,
    }


# ---------------------------------------------------------------------------
# Deterministic derangement for WIKI_CF
# ---------------------------------------------------------------------------

def derange_cf_facts(entities: Sequence[Dict[str, Any]], *, seed: int = 17) -> List[Dict[str, Any]]:
    """Deterministically derange each fact's object to a DIFFERENT real Wikidata object of the same relation."""
    rng = random.Random(seed)
    by_rel: Dict[str, List[Tuple[int, int, Dict[str, Any]]]] = defaultdict(list)
    cloned: List[Dict[str, Any]] = json.loads(json.dumps(list(entities)))
    for ei, ent in enumerate(cloned):
        for fi, f in enumerate(ent["facts"]):
            by_rel[f["relation"]].append((ei, fi, f))

    for rel, entries in by_rel.items():
        orig_objs = [
            {"value": f["value"], "value_norm": f["value_norm"], "value_qid": f.get("value_qid", "")}
            for _, _, f in entries
        ]
        n = len(entries)
        assert n >= 2, f"Need >=2 facts for relation {rel} to derange"
        perm = list(range(n))
        ok = False
        for _ in range(500):
            rng.shuffle(perm)
            if all(
                orig_objs[perm[i]]["value_norm"] != orig_objs[i]["value_norm"]
                and (not orig_objs[i]["value_qid"] or orig_objs[perm[i]]["value_qid"] != orig_objs[i]["value_qid"])
                for i in range(n)
            ):
                ok = True
                break
        if not ok:
            # Deterministic greedy matching fallback (backtracking-free for max_freq <= n/2)
            # First try cyclic shifts 1..n-1
            for shift in range(1, n):
                cand = [(i + shift) % n for i in range(n)]
                if all(
                    orig_objs[cand[i]]["value_norm"] != orig_objs[i]["value_norm"]
                    and (not orig_objs[i]["value_qid"] or orig_objs[cand[i]]["value_qid"] != orig_objs[i]["value_qid"])
                    for i in range(n)
                ):
                    perm = cand
                    ok = True
                    break
            if not ok:
                # Try larger random search
                for _ in range(5000):
                    rng.shuffle(perm)
                    if all(
                        orig_objs[perm[i]]["value_norm"] != orig_objs[i]["value_norm"]
                        and (not orig_objs[i]["value_qid"] or orig_objs[perm[i]]["value_qid"] != orig_objs[i]["value_qid"])
                        for i in range(n)
                    ):
                        ok = True
                        break
            if not ok:
                raise RuntimeError(f"Could not derange relation {rel}: insufficient distinct values")

        for i, (_ei, _fi, f) in enumerate(entries):
            donor = orig_objs[perm[i]]
            f["orig_value"] = f["value"]
            f["orig_value_norm"] = f["value_norm"]
            f["orig_value_qid"] = f.get("value_qid", "")
            f["cf_value"] = donor["value"]
            f["cf_value_norm"] = donor["value_norm"]
            f["cf_value_qid"] = donor["value_qid"]
            f["value"] = donor["value"]
            f["value_norm"] = donor["value_norm"]
            f["value_qid"] = donor["value_qid"]
    return cloned


# ---------------------------------------------------------------------------
# GPU Baseline screening (--screen-models)
# ---------------------------------------------------------------------------

def _score_model_on_candidates(
    model_id: str,
    candidates: Dict[str, Any],
    *,
    max_new_tokens: int = 12,
    batch_size: int = 32,
    dtype: str = "float16",
) -> Dict[str, Dict[str, Any]]:
    """Run greedy EM, exact teacher-forced NLL (bits), and first-token prob on all candidate eval prompts."""
    import torch
    import torch.nn.functional as F
    from ccbg.env import get_model_device, load_model_and_tokenizer

    print(f"[SCREEN] Loading {model_id} in {dtype}...", flush=True)
    model, tok = load_model_and_tokenizer(model_id, dtype=dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    if hasattr(model, "generation_config") and getattr(model.generation_config, "max_length", None) is not None:
        model.generation_config.max_length = None
    dev = get_model_device(model)
    pad_id = int(tok.pad_token_id)
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else pad_id
    ln2 = math.log(2.0)

    records: List[Tuple[str, str, str]] = []
    for _domain, d in candidates["domains"].items():
        for tier in ("long_tail", "famous"):
            for ent in d[tier]:
                for f in ent["facts"]:
                    tmpls = make_relation_templates(ent["label"], f["relation"])
                    key = f"{ent['qid']}::{f['relation']}"
                    for ep in tmpls["eval_qas"]:
                        records.append((key, ep, f["value"]))

    nll_by_key: Dict[str, List[float]] = defaultdict(list)
    p1_by_key: Dict[str, List[float]] = defaultdict(list)
    with torch.no_grad():
        for i0 in range(0, len(records), batch_size):
            chunk = records[i0 : i0 + batch_size]
            seqs = []
            spans = []
            for _, prompt, val in chunk:
                p_ids = tok.encode(prompt, add_special_tokens=True)
                t_ids = tok.encode(" " + val + "\n", add_special_tokens=False)
                seqs.append(p_ids + t_ids)
                spans.append((len(p_ids) - 1, len(t_ids)))
            mlen = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((len(seqs), mlen), dtype=torch.long, device=dev)
            for bi, s in enumerate(seqs):
                ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                am[bi, : len(s)] = 1
            logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits
            if not torch.isfinite(logits).all():
                del model, tok
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if dtype != "float32":
                    print(f"[WARN] Non-finite logits for {model_id} in {dtype}; retrying in float32!", flush=True)
                    return _score_model_on_candidates(
                        model_id, candidates,
                        max_new_tokens=max_new_tokens,
                        batch_size=max(8, batch_size // 2),
                        dtype="float32",
                    )
                raise RuntimeError(f"Non-finite logits for {model_id} even in float32!")
            for bi, ((key, _, _), (st, tlen)) in enumerate(zip(chunk, spans)):
                sl = logits[bi, st : st + tlen, :].float()
                tg = ids[bi, st + 1 : st + 1 + tlen]
                nll_nats = float(F.cross_entropy(sl, tg, reduction="sum").item())
                lp0 = F.log_softmax(sl[0], dim=-1)
                p1 = float(lp0[int(tg[0].item())].exp().item())
                nll_by_key[key].append(nll_nats / ln2)
                p1_by_key[key].append(p1)

    em_by_key: Dict[str, List[int]] = defaultdict(list)
    gen_bs = max(8, min(batch_size, 32))
    with torch.no_grad():
        for i0 in range(0, len(records), gen_bs):
            chunk = records[i0 : i0 + gen_bs]
            p_seqs = [tok.encode(p, add_special_tokens=True) for _, p, _ in chunk]
            mlen = max(len(s) for s in p_seqs)
            ids = torch.full((len(p_seqs), mlen), pad_id, dtype=torch.long, device=dev)
            am = torch.zeros((len(p_seqs), mlen), dtype=torch.long, device=dev)
            for bi, s in enumerate(p_seqs):
                ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long, device=dev)
                am[bi, mlen - len(s) :] = 1
            out = model.generate(
                input_ids=ids,
                attention_mask=am,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            gen_part = out[:, mlen:]
            for bi, (key, _, val) in enumerate(chunk):
                pred_txt = tok.decode(gen_part[bi].tolist(), skip_special_tokens=True)
                em_by_key[key].append(int(normalize_answer(pred_txt) == normalize_answer(val)))

    del model, tok
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats: Dict[str, Dict[str, Any]] = {}
    for key in nll_by_key:
        b_nll = sum(nll_by_key[key]) / max(1, len(nll_by_key[key]))
        b_p1 = sum(p1_by_key[key]) / max(1, len(p1_by_key[key]))
        assert math.isfinite(b_nll) and math.isfinite(b_p1), f"Non-finite screening metric for {model_id} {key}"
        stats[key] = {
            "base_em": round(sum(em_by_key[key]) / max(1, len(em_by_key[key])), 4),
            "base_nll_bits": round(b_nll, 4),
            "base_first_tok_prob": round(b_p1, 4),
        }
    return stats


def _select_high_cardinality_in_db(
    pool: Sequence[Dict[str, Any]],
    n_select: int,
    *,
    min_unique_per_rel: int = 35,
    max_per_value: int = 2,
) -> List[Dict[str, Any]]:
    """Greedily select n_select entities with per-value cap (max_per_value=2, fallback 3) & high diversity."""
    selected: List[Dict[str, Any]] = []
    remaining = list(pool)
    r1_counts: Dict[str, int] = defaultdict(int)
    r2_counts: Dict[str, int] = defaultdict(int)

    def _can_add(e: Dict[str, Any], cap: int) -> bool:
        v1 = e["facts"][0]["value_norm"]
        v2 = e["facts"][1]["value_norm"]
        return r1_counts[v1] < cap and r2_counts[v2] < cap

    # Pass 1: prioritize strictly unseen values for both relations under max_per_value
    while len(selected) < n_select and remaining:
        need_r1 = len(r1_counts) < min_unique_per_rel
        need_r2 = len(r2_counts) < min_unique_per_rel
        if not (need_r1 or need_r2):
            break
        best_idx = -1
        best_gain = -1
        for idx, e in enumerate(remaining):
            if not _can_add(e, max_per_value):
                continue
            gain = (1 if (need_r1 and r1_counts[e["facts"][0]["value_norm"]] == 0) else 0) + (
                1 if (need_r2 and r2_counts[e["facts"][1]["value_norm"]] == 0) else 0
            )
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        if best_gain <= 0:
            break
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        r1_counts[chosen["facts"][0]["value_norm"]] += 1
        r2_counts[chosen["facts"][1]["value_norm"]] += 1

    # Pass 2: fill remaining preferring new values under strict cap, then any under cap, then fallback cap+1
    for cap in (max_per_value, max_per_value + 1):
        while len(selected) < n_select:
            picked_idx = -1
            # First prefer priority-order item bringing a brand-new value on either relation
            for idx, e in enumerate(remaining):
                if _can_add(e, cap) and (
                    r1_counts[e["facts"][0]["value_norm"]] == 0
                    or r2_counts[e["facts"][1]["value_norm"]] == 0
                ):
                    picked_idx = idx
                    break
            if picked_idx < 0:
                for idx, e in enumerate(remaining):
                    if _can_add(e, cap):
                        picked_idx = idx
                        break
            if picked_idx < 0:
                break
            chosen = remaining.pop(picked_idx)
            selected.append(chosen)
            r1_counts[chosen["facts"][0]["value_norm"]] += 1
            r2_counts[chosen["facts"][1]["value_norm"]] += 1

    if len(selected) != n_select:
        raise RuntimeError(f"Only selected {len(selected)}/{n_select} in_db entities under cap<={max_per_value + 1}")
    return selected


def _select_diverse_famous(
    pool: Sequence[Dict[str, Any]],
    n_select: int,
    *,
    max_per_value: int = 1,
) -> List[Dict[str, Any]]:
    """Select top-scoring famous entities while keeping object values diverse so WIKI_CF deranges cleanly."""
    selected: List[Dict[str, Any]] = []
    remaining = list(pool)
    r1_counts: Dict[str, int] = defaultdict(int)
    r2_counts: Dict[str, int] = defaultdict(int)

    for cap in (max_per_value, max_per_value + 1, max_per_value + 2):
        while len(selected) < n_select:
            picked = -1
            for idx, e in enumerate(remaining):
                v1 = e["facts"][0]["value_norm"]
                v2 = e["facts"][1]["value_norm"]
                if r1_counts[v1] < cap and r2_counts[v2] < cap:
                    picked = idx
                    break
            if picked < 0:
                break
            chosen = remaining.pop(picked)
            selected.append(chosen)
            r1_counts[chosen["facts"][0]["value_norm"]] += 1
            r2_counts[chosen["facts"][1]["value_norm"]] += 1
    if len(selected) != n_select:
        raise RuntimeError(f"Only selected {len(selected)}/{n_select} diverse famous entities")
    return selected


def build_screened_snapshot(
    candidates: Dict[str, Any],
    models: Sequence[str],
    *,
    first_tok_prob_thresh: float = 0.15,
    max_new_tokens: int = 12,
    batch_size: int = 32,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Screen candidates across all specified models (with resumable per-model cache) and freeze snapshot."""
    per_model_stats: Dict[str, Dict[str, Dict[str, Any]]] = {}
    cand_sha = candidates.get("sha256", "")
    cache_file = cache_path or (REPO_ROOT / "data" / "wikidata_exp17_screen_cache.json")
    cache_data: Dict[str, Any] = {"candidates_sha256": cand_sha, "models": {}}
    if cache_file.exists():
        try:
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            if loaded.get("candidates_sha256") == cand_sha and isinstance(loaded.get("models"), dict):
                cache_data = loaded
        except Exception:
            pass

    for mid in models:
        cached = cache_data["models"].get(mid)
        if cached and all(
            math.isfinite(v.get("base_nll_bits", float("nan"))) and math.isfinite(v.get("base_first_tok_prob", float("nan")))
            for v in cached.values()
        ):
            print(f"[SCREEN CACHE HIT] {mid}", flush=True)
            per_model_stats[mid] = cached
            continue
        if cached:
            print(f"[SCREEN CACHE INVALID (NaN)] Re-screening {mid}...", flush=True)
        stats = _score_model_on_candidates(
            mid, candidates, max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        per_model_stats[mid] = stats
        cache_data["models"][mid] = stats
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache_data), encoding="utf-8")
        print(f"[SCREEN CACHED] {mid} -> {cache_file}", flush=True)

    def _agg_ent_stats(ent: Dict[str, Any]) -> Dict[str, Any]:
        keys = [f"{ent['qid']}::{f['relation']}" for f in ent["facts"]]
        max_em = max(per_model_stats[m][k]["base_em"] for m in models for k in keys)
        mean_em = sum(per_model_stats[m][k]["base_em"] for m in models for k in keys) / (len(models) * len(keys))
        max_p1 = max(per_model_stats[m][k]["base_first_tok_prob"] for m in models for k in keys)
        mean_nll = sum(per_model_stats[m][k]["base_nll_bits"] for m in models for k in keys) / (len(models) * len(keys))
        return {
            "max_em": round(max_em, 4),
            "mean_em": round(mean_em, 4),
            "max_first_tok_prob": round(max_p1, 4),
            "mean_nll_bits": round(mean_nll, 4),
            "per_model": {
                m: {f["relation"]: per_model_stats[m][f"{ent['qid']}::{f['relation']}"] for f in ent["facts"]}
                for m in models
            },
        }

    in_db_entities: List[Dict[str, Any]] = []
    cal_null_entities: List[Dict[str, Any]] = []
    ood_entities: List[Dict[str, Any]] = []
    old_world_popular: List[Dict[str, Any]] = []
    cf_pool_selected: List[Dict[str, Any]] = []
    screening_summary: Dict[str, Any] = {}

    for domain, d in candidates["domains"].items():
        lt_clean: List[Dict[str, Any]] = []
        lt_dropped_em = 0
        lt_dropped_p1 = 0
        lt_dropped_hygiene = 0
        for ent in d["long_tail"]:
            if not is_clean_entity_record(ent):
                lt_dropped_hygiene += 1
                continue
            ag = _agg_ent_stats(ent)
            if ag["max_em"] > 0.0:
                lt_dropped_em += 1
                continue
            if ag["max_first_tok_prob"] >= first_tok_prob_thresh:
                lt_dropped_p1 += 1
                continue
            ec = json.loads(json.dumps(ent))
            ec["baseline_stats"] = ag
            lt_clean.append(ec)

        lt_clean.sort(key=lambda e: (-(1 if e.get("aliases") else 0), -e["baseline_stats"]["mean_nll_bits"], e["qid"]))
        n_in = SPLIT_QUOTAS["in_db_entities"]
        n_cal = SPLIT_QUOTAS["cal_null_entities"]
        n_ood = SPLIT_QUOTAS["ood_entities"]
        if len(lt_clean) < n_in + n_cal + n_ood:
            raise RuntimeError(
                f"Domain {domain}: only {len(lt_clean)} clean screened long-tail entities "
                f"(need {n_in + n_cal + n_ood}; dropped_hygiene={lt_dropped_hygiene}, dropped_em={lt_dropped_em}, dropped_p1={lt_dropped_p1})"
            )
        dom_in = _select_high_cardinality_in_db(lt_clean, n_in, min_unique_per_rel=35, max_per_value=2)
        used_qids = {e["qid"] for e in dom_in}
        rem_lt = [e for e in lt_clean if e["qid"] not in used_qids]
        dom_cal = rem_lt[:n_cal]
        dom_ood = rem_lt[n_cal : n_cal + n_ood]

        fam_scored: List[Dict[str, Any]] = []
        fam_dropped_hygiene = 0
        for ent in d["famous"]:
            if not is_clean_entity_record(ent):
                fam_dropped_hygiene += 1
                continue
            ec = json.loads(json.dumps(ent))
            ec["baseline_stats"] = _agg_ent_stats(ent)
            fam_scored.append(ec)
        fam_scored.sort(key=lambda e: (-e["baseline_stats"]["mean_em"], e["baseline_stats"]["mean_nll_bits"], e["qid"]))
        n_old = SPLIT_QUOTAS["old_world_popular"]
        n_cf = SPLIT_QUOTAS["cf_entities"]
        if len(fam_scored) < n_old + n_cf:
            raise RuntimeError(
                f"Domain {domain}: only {len(fam_scored)} clean famous entities "
                f"(need {n_old + n_cf}; dropped_hygiene={fam_dropped_hygiene})"
            )
        # W3: Select diverse famous pool (max_per_value=1, fallback 2..3) then interleave for balanced priors
        top_fam = _select_diverse_famous(fam_scored, n_old + n_cf, max_per_value=1)
        dom_old = top_fam[0 : n_old + n_cf : 2][:n_old]
        dom_cf = top_fam[1 : n_old + n_cf : 2][:n_cf]

        in_db_entities.extend(dom_in)
        cal_null_entities.extend(dom_cal)
        ood_entities.extend(dom_ood)
        old_world_popular.extend(dom_old)
        cf_pool_selected.extend(dom_cf)

        screening_summary[domain] = {
            "lt_total": len(d["long_tail"]),
            "lt_dropped_hygiene": lt_dropped_hygiene,
            "lt_dropped_em": lt_dropped_em,
            "lt_dropped_p1": lt_dropped_p1,
            "lt_surviving": len(lt_clean),
            "fam_dropped_hygiene": fam_dropped_hygiene,
            "in_db_with_alias": sum(1 for e in dom_in if e.get("aliases")),
            "old_world_mean_base_em": round(sum(e["baseline_stats"]["mean_em"] for e in dom_old) / n_old, 4),
            "cf_mean_orig_base_em": round(sum(e["baseline_stats"]["mean_em"] for e in dom_cf) / n_cf, 4),
            "in_db_mean_nll_bits": round(sum(e["baseline_stats"]["mean_nll_bits"] for e in dom_in) / n_in, 4),
        }

    cf_entities = derange_cf_facts(cf_pool_selected, seed=17)

    for split_list in (in_db_entities, old_world_popular, cf_entities):
        for ent in split_list:
            for f in ent["facts"]:
                tmpls = make_relation_templates(ent["label"], f["relation"])
                f.update(tmpls)

    pool5_queries = build_pool5_queries(in_db_entities, max_queries=60)
    wiki_alias_items = build_alias_eval_items(in_db_entities)
    wiki_mixed_bus = build_wiki_mixed_bus(in_db_entities, ood_entities, n_items=24)

    snapshot: Dict[str, Any] = {
        "schema_version": "exp17_wikidata_snapshot_v2",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_candidates_sha256": candidates.get("sha256", ""),
        "screened_models": list(models),
        "first_tok_prob_thresh": first_tok_prob_thresh,
        "stored_relations": list(STORED_RELATIONS),
        "cal_neg_relations": list(CAL_NEG_RELATIONS),
        "pool5_unstored_relations": list(POOL5_UNSTORED_RELATIONS),
        "templates": {
            "train_frames": [{"order": o, "template": t} for o, t in TRAIN_FRAMES],
            "cal_frames": [{"order": o, "template": t} for o, t in CAL_FRAMES],
            "eval_frames": [{"order": o, "template": t} for o, t in EVAL_FRAMES],
            "grel_extra_fit_frames": [{"order": o, "template": t} for o, t in GREL_EXTRA_FIT_FRAMES],
        },
        "screening_summary": screening_summary,
        "in_db_entities": in_db_entities,
        "cal_null_entities": cal_null_entities,
        "ood_entities": ood_entities,
        "old_world_popular": old_world_popular,
        "cf_entities": cf_entities,
        "pool5_queries": pool5_queries,
        "wiki_alias_items": wiki_alias_items,
        "wiki_mixed_bus": wiki_mixed_bus,
    }
    snapshot["audit"] = audit_wikidata_zero_overlap(snapshot, is_snapshot=True, min_unique_vals_per_rel=35)
    snapshot["sha256"] = compute_payload_sha256(snapshot)
    return snapshot


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & screen Wikidata dataset for CCBG Experiment 17")
    ap.add_argument("--fetch-only", action="store_true", help="Fetch raw Wikidata candidates only (no GPU)")
    ap.add_argument("--screen-models", type=str, default="", help="Comma-separated HF model IDs for screening")
    ap.add_argument("--candidates", type=Path, default=REPO_ROOT / "data" / "wikidata_exp17_candidates.json")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path")
    ap.add_argument("--lt-limit-per-type", type=int, default=900)
    ap.add_argument("--fam-limit-per-type", type=int, default=350)
    ap.add_argument("--min-delay", type=float, default=POLITE_DELAY_S)
    ap.add_argument("--first-tok-prob-thresh", type=float, default=0.15)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    if args.fetch_only:
        out_path = args.out or args.candidates
        payload = fetch_wikidata_candidates(
            lt_raw_limit_per_type=args.lt_limit_per_type,
            fam_raw_limit_per_type=args.fam_limit_per_type,
            min_delay_s=args.min_delay,
        )
        audit = audit_wikidata_zero_overlap(payload, is_snapshot=False)
        payload["audit"] = audit
        payload["sha256"] = compute_payload_sha256(payload)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_path} (sha256={payload['sha256'][:16]}...)", flush=True)
        print(json.dumps(payload["counts"], indent=2), flush=True)
        print(
            f"[TOTALS] long_tail={payload['total_long_tail']} famous={payload['total_famous']} "
            f"with_alias={payload['total_with_alias']}",
            flush=True,
        )
        return

    if args.screen_models:
        models = [m.strip() for m in args.screen_models.split(",") if m.strip()]
        if not models:
            raise SystemExit("Provide at least one model ID to --screen-models")
        if not args.candidates.exists():
            raise SystemExit(f"Candidates file not found: {args.candidates}. Run --fetch-only first.")
        candidates = json.loads(args.candidates.read_text(encoding="utf-8"))
        out_path = args.out or (REPO_ROOT / "data" / "wikidata_exp17_snapshot.json")
        snapshot = build_screened_snapshot(
            candidates,
            models,
            first_tok_prob_thresh=args.first_tok_prob_thresh,
            batch_size=args.batch_size,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_path} (sha256={snapshot['sha256'][:16]}...)", flush=True)
        print(json.dumps(snapshot["screening_summary"], indent=2), flush=True)
        return

    ap.print_help()
    sys.exit(1)


if __name__ == "__main__":
    main()
