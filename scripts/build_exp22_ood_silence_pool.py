#!/usr/bin/env python3
"""Phase 0 Offline Builder for Exp 22 OOD-Silence Training Pools.

Generates two strictly audited, frozen sidecar JSON files WITHOUT modifying
`data/wikidata_exp17_snapshot.json`:
  1. `data/wikidata_exp22_ood_silence_pool.json` (180 long-tail disjoint entities,
     60/domain, 1-to-1 quantile-matched to `in_db_entities`).
  2. `data/wikidata_exp22_famous_ood_silence_pool.json` (36 or 48 disjoint famous
     entities, 12-16/domain, for `WIKI_CF` popularity-matched control, SHOULD_FIX-2).

Uses local cached candidates and 5-model screening cache (zero network calls).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.ood_silence import (
    _extract_content_tokens,
    _has_substring_overlap,
    _normalize_label,
    audit_ood_silence_zero_overlap,
    match_ood_silence_distribution,
)

DEFAULT_SNAPSHOT = ROOT / "data" / "wikidata_exp17_snapshot.json"
DEFAULT_CANDIDATES = Path("/home/tadej/workspace/reasoning-core-wikidata-eval/data/wikidata_exp17_candidates.json")
DEFAULT_SCREEN_CACHE = Path("/home/tadej/workspace/reasoning-core-wikidata-eval/data/wikidata_exp17_screen_cache.json")
DEFAULT_OUT_LT = ROOT / "data" / "wikidata_exp22_ood_silence_pool.json"
DEFAULT_OUT_FAMOUS = ROOT / "data" / "wikidata_exp22_famous_ood_silence_pool.json"

SNAPSHOT_SPLITS = (
    "in_db_entities",
    "cal_null_entities",
    "ood_entities",
    "old_world_popular",
    "cf_entities",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _entity_names(ent: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    if ent.get("label"):
        out.append(str(ent["label"]))
    for al in ent.get("aliases") or ():
        if al:
            out.append(str(al))
    return out


def _build_snapshot_guards(snapshot: Dict[str, Any]) -> Tuple[Set[str], Set[str], Set[str]]:
    snap_qids: Set[str] = set()
    snap_names: Set[str] = set()
    in_db_df: Counter[str] = Counter()

    for sp in SNAPSHOT_SPLITS:
        for ent in snapshot.get(sp) or ():
            q = str(ent.get("qid") or "").strip()
            if q:
                snap_qids.add(q)
            ent_toks: Set[str] = set()
            for nm in _entity_names(ent):
                nnm = _normalize_label(nm)
                if nnm:
                    snap_names.add(nnm)
                    if sp == "in_db_entities":
                        ent_toks |= _extract_content_tokens(nm)
            if sp == "in_db_entities":
                for tk in ent_toks:
                    in_db_df[tk] += 1

    for it in snapshot.get("wiki_alias_items") or ():
        if isinstance(it, dict):
            for k in ("alias", "entity", "label"):
                v = it.get(k)
                if v:
                    nnm = _normalize_label(str(v))
                    if nnm:
                        snap_names.add(nnm)

    rare_in_db_tokens = {tk for tk, df in in_db_df.items() if df <= 2}
    return snap_qids, snap_names, rare_in_db_tokens


def _extract_passed_qids_from_screen_cache(screen_cache: Dict[str, Any]) -> Set[str]:
    """Return QIDs passing 5-model `base_em == 0.0` and `base_first_tok_prob < 0.15` screening.

    Handles `wikidata_exp17_screen_cache.json` format:
      `screen_cache["models"][model_id]["QID::rel"] = {"base_em": ..., "base_first_tok_prob": ...}`
    """
    models_map = screen_cache.get("models") or {}
    if not models_map:
        return set()
    passed_sets: List[Set[str]] = []
    for _mname, entries in models_map.items():
        if not isinstance(entries, dict):
            continue
        by_qid: Dict[str, List[bool]] = {}
        for key, rec in entries.items():
            if not isinstance(rec, dict):
                continue
            qid = str(key).split("::", 1)[0]
            em = float(rec.get("base_em", 0.0))
            p1 = float(rec.get("base_first_tok_prob", 0.0))
            by_qid.setdefault(qid, []).append(em == 0.0 and p1 < 0.15)
        ok_qids = {qid for qid, flags in by_qid.items() if flags and all(flags)}
        if ok_qids:
            passed_sets.append(ok_qids)
    if not passed_sets:
        return set()
    out = set(passed_sets[0])
    for s in passed_sets[1:]:
        out &= s
    return out


def _flatten_candidates(raw: Dict[str, Any], tier: str) -> List[Dict[str, Any]]:
    """Support common `wikidata_exp17_candidates.json` schemas (`long_tail`/`famous` dicts or lists)."""
    out: List[Dict[str, Any]] = []
    if tier in raw and isinstance(raw[tier], dict):
        for dom, items in raw[tier].items():
            if isinstance(items, list):
                for ent in items:
                    rec = dict(ent)
                    rec.setdefault("domain", dom)
                    out.append(rec)
    elif tier in raw and isinstance(raw[tier], list):
        for ent in raw[tier]:
            out.append(dict(ent))
    elif "domains" in raw and isinstance(raw["domains"], dict):
        for dom, dblk in raw["domains"].items():
            if isinstance(dblk, dict) and tier in dblk and isinstance(dblk[tier], list):
                for ent in dblk[tier]:
                    rec = dict(ent)
                    rec.setdefault("domain", dom)
                    out.append(rec)
    return out


def _is_clean_basic(ent: Dict[str, Any]) -> bool:
    lbl = str(ent.get("label") or "").strip()
    if not lbl or len(lbl) < 3 or len(lbl) > 80:
        return False
    # Exclude QID-only labels
    if lbl.startswith("Q") and lbl[1:].isdigit():
        return False
    return True


def _filter_strict_clean(
    raw_list: List[Dict[str, Any]],
    snap_qids: Set[str],
    snap_names: Set[str],
    rare_in_db_tokens: Set[str],
    *,
    allowed_qids: Set[str] | None = None,
    min_sitelinks: int | None = None,
    max_sitelinks: int | None = None,
    exclude_qids: Set[str] | None = None,
    exclude_names: Set[str] | None = None,
) -> List[Dict[str, Any]]:
    guard_names_sorted = sorted(snap_names | (exclude_names or set()))
    seen_q: Set[str] = set()
    seen_lbl: Set[str] = set()
    out: List[Dict[str, Any]] = []
    for ent in raw_list:
        if not _is_clean_basic(ent):
            continue
        qid = str(ent.get("qid") or "").strip()
        if not qid or qid in snap_qids or qid in seen_q:
            continue
        if exclude_qids and qid in exclude_qids:
            continue
        if allowed_qids is not None and qid not in allowed_qids:
            continue
        sl = ent.get("sitelinks")
        if sl is not None:
            sl_i = int(sl)
            if min_sitelinks is not None and sl_i < min_sitelinks:
                continue
            if max_sitelinks is not None and sl_i > max_sitelinks:
                continue
        lbl = str(ent.get("label") or "").strip()
        nlbl = _normalize_label(lbl)
        if not nlbl or nlbl in seen_lbl:
            continue
        names = [_normalize_label(nm) for nm in _entity_names(ent) if _normalize_label(nm)]
        if any(nm in snap_names for nm in names):
            continue
        if exclude_names and any(nm in exclude_names for nm in names):
            continue
        # Substring overlap guard against ALL 5 snapshot splits + wiki_alias_items (SHOULD_FIX-3)
        sub_bad = False
        for x in names:
            for y in guard_names_sorted:
                if _has_substring_overlap(x, y):
                    sub_bad = True
                    break
            if sub_bad:
                break
        if sub_bad:
            continue
        # Rare content-token collision guard vs in_db_entities
        rare_bad = False
        for nm in _entity_names(ent):
            if _extract_content_tokens(nm) & rare_in_db_tokens:
                rare_bad = True
                break
        if rare_bad:
            continue
        seen_q.add(qid)
        seen_lbl.add(nlbl)
        out.append(ent)
    return out


def _dedup_pool_internal(selected: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Already unique by QID and normalized label from _filter_strict_clean
    return selected


def _load_tokenizer(model_id: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def _compute_dist_stats(selected: List[Dict[str, Any]], ref_ents: List[Dict[str, Any]], tok: Any) -> Dict[str, Any]:
    from ccbg.ood_silence import _ks_pvalue

    def _f(es: List[Dict[str, Any]]):
        ws = [len(str(e["label"]).split()) for e in es]
        cs = [len(str(e["label"])) for e in es]
        ts = [len(tok.encode(str(e["label"]), add_special_tokens=False)) for e in es]
        th = float(np.mean([str(e["label"]).lower().startswith("the ") for e in es])) if es else 0.0
        return ws, cs, ts, th

    rw, rc, rt, rth = _f(ref_ents)
    sw, sc, st, sth = _f(selected)
    cks, ckp = _ks_pvalue(rc, sc)
    tks, tkp = _ks_pvalue(rt, st)
    return {
        "n_selected": len(selected),
        "n_ref": len(ref_ents),
        "in_mean_words": float(np.mean(rw)),
        "sil_mean_words": float(np.mean(sw)),
        "abs_diff_words": abs(float(np.mean(sw)) - float(np.mean(rw))),
        "in_mean_chars": float(np.mean(rc)),
        "sil_mean_chars": float(np.mean(sc)),
        "abs_diff_chars": abs(float(np.mean(sc)) - float(np.mean(rc))),
        "in_mean_toks": float(np.mean(rt)),
        "sil_mean_toks": float(np.mean(st)),
        "abs_diff_toks": abs(float(np.mean(st)) - float(np.mean(rt))),
        "in_std_toks": float(np.std(rt)),
        "sil_std_toks": float(np.std(st)),
        "abs_diff_std_toks": abs(float(np.std(st)) - float(np.std(rt))),
        "in_starts_the_frac": rth,
        "sil_starts_the_frac": sth,
        "abs_diff_starts_the_frac": abs(sth - rth),
        "char_ks_stat": cks,
        "char_ks_pvalue": ckp,
        "tok_ks_stat": tks,
        "tok_ks_pvalue": tkp,
    }


def _check_json_finite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not np.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_json_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_json_finite(v, f"{path}[{i}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    ap.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    ap.add_argument("--screen-cache", type=Path, default=DEFAULT_SCREEN_CACHE)
    ap.add_argument("--out-lt", type=Path, default=DEFAULT_OUT_LT)
    ap.add_argument("--out-famous", type=Path, default=DEFAULT_OUT_FAMOUS)
    ap.add_argument("--target-per-domain", type=int, default=60)
    ap.add_argument("--famous-per-domain", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    snapshot = json.loads(args.snapshot.read_text())
    candidates_raw = json.loads(args.candidates.read_text())
    screen_cache = json.loads(args.screen_cache.read_text()) if args.screen_cache.exists() else {}

    cand_payload_sha = str(candidates_raw.get("sha256") or "")
    cand_file_sha = _sha256_file(args.candidates)
    snap_payload_sha = str(snapshot.get("sha256") or "")
    snap_cand_sha = str(snapshot.get("source_candidates_sha256") or "")
    screen_cand_sha = str(screen_cache.get("candidates_sha256") or "")
    print(f"Snapshot sha256={snap_payload_sha[:16]}... source_candidates_sha256={snap_cand_sha[:16]}...")
    print(f"Candidates payload sha256={cand_payload_sha[:16]}... screen_cache={screen_cand_sha[:16]}...")
    if snap_cand_sha:
        assert (cand_payload_sha == snap_cand_sha) or (cand_file_sha == snap_cand_sha), (
            f"Candidates SHA mismatch: payload={cand_payload_sha} file={cand_file_sha} vs snapshot {snap_cand_sha}"
        )
    if screen_cand_sha and snap_cand_sha:
        assert screen_cand_sha == snap_cand_sha, (
            f"Screen cache candidates_sha256 mismatch: {screen_cand_sha} vs {snap_cand_sha}"
        )

    snap_qids, snap_names, rare_in_db_tokens = _build_snapshot_guards(snapshot)

    # Extract 5-model screened QIDs for long-tail pool
    passed_qids = _extract_passed_qids_from_screen_cache(screen_cache)
    print(f"Candidates top-level keys: {list(candidates_raw.keys())}")
    print(f"Screen cache 5-model passed QIDs: {len(passed_qids)}")

    raw_lt = _flatten_candidates(candidates_raw, "long_tail")
    if not raw_lt and "long_tail_candidates" in candidates_raw:
        raw_lt = _flatten_candidates(candidates_raw, "long_tail_candidates")
    if not raw_lt:
        # Try inspecting dicts with entity records
        for k, v in candidates_raw.items():
            if "long" in k.lower() or "lt" in k.lower():
                raw_lt.extend(_flatten_candidates({k: v}, k))

    raw_famous = _flatten_candidates(candidates_raw, "famous")
    if not raw_famous and "famous_candidates" in candidates_raw:
        raw_famous = _flatten_candidates(candidates_raw, "famous_candidates")
    if not raw_famous:
        for k, v in candidates_raw.items():
            if "fam" in k.lower() or "pop" in k.lower():
                raw_famous.extend(_flatten_candidates({k: v}, k))

    print(f"Flattened raw_lt={len(raw_lt)} (domains={dict(Counter(e.get('domain') for e in raw_lt))})")
    print(f"Flattened raw_famous={len(raw_famous)} (domains={dict(Counter(e.get('domain') for e in raw_famous))})")

    # Fallback if screen_cache schema differed: check if screening flag is on entity dicts
    eff_allowed = passed_qids if len(passed_qids) >= args.target_per_domain * 3 else None
    if eff_allowed is None and screen_cache:
        print(f"Screen cache keys: {list(screen_cache.keys())[:10]}")
        # Also inspect one entry from screen_cache to handle schema cleanly
        for k in list(screen_cache.keys()):
            if k in ("candidates_sha256", "timestamp", "meta"):
                continue
            v = screen_cache[k]
            if isinstance(v, dict):
                sub_k = next(iter(v.keys()), None)
                if sub_k is not None:
                    print(f"  screen_cache[{k!r}][{sub_k!r}] sample type={type(v[sub_k]).__name__}")

    clean_lt = _filter_strict_clean(
        raw_lt,
        snap_qids,
        snap_names,
        rare_in_db_tokens,
        allowed_qids=eff_allowed,
        min_sitelinks=1,
        max_sitelinks=12,
    )
    lt_dom_counts = dict(Counter(e.get("domain") for e in clean_lt))
    print(f"Strict-clean long-tail surplus: {len(clean_lt)} {lt_dom_counts}")
    for dom in ("cinema", "literature", "institutions"):
        assert lt_dom_counts.get(dom, 0) >= args.target_per_domain, (
            f"Insufficient clean LT candidates for {dom}: {lt_dom_counts.get(dom, 0)} < {args.target_per_domain}"
        )

    # Canonical tokenizer: Qwen2.5-0.5B-Instruct; cross-check Qwen2.5-1.5B & Llama-3.2-1B
    tok_05 = _load_tokenizer("Qwen/Qwen2.5-0.5B-Instruct")
    tok_15 = _load_tokenizer("Qwen/Qwen2.5-1.5B-Instruct")
    tok_ll = _load_tokenizer("unsloth/Llama-3.2-1B-Instruct")

    selected_lt, match_stats_05 = match_ood_silence_distribution(
        clean_lt,
        snapshot["in_db_entities"],
        tok_05,
        target_per_domain=args.target_per_domain,
        seed=args.seed,
    )
    match_stats_ll = _compute_dist_stats(selected_lt, snapshot["in_db_entities"], tok_ll)
    match_stats_15 = _compute_dist_stats(selected_lt, snapshot["in_db_entities"], tok_15)

    print("LT match stats (Qwen2.5-0.5B):", json.dumps(match_stats_05, indent=2))
    print("LT match stats (Llama-3.2-1B):", json.dumps(match_stats_ll, indent=2))

    # Compute per-domain achievable "The " ceiling from strict-clean pool
    per_dom_the_ceiling: Dict[str, Dict[str, int]] = {}
    achievable_the_total = 0
    in_the_total = 0
    for dom in ("cinema", "literature", "institutions"):
        in_the_d = sum(1 for e in snapshot["in_db_entities"] if e["domain"] == dom and str(e["label"]).lower().startswith("the "))
        cand_the_d = sum(1 for e in clean_lt if e["domain"] == dom and str(e["label"]).lower().startswith("the "))
        ach_d = min(in_the_d, cand_the_d)
        in_the_total += in_the_d
        achievable_the_total += ach_d
        per_dom_the_ceiling[dom] = {"in_db": in_the_d, "cand_available": cand_the_d, "achievable": ach_d}
    achievable_the_frac = achievable_the_total / float(max(1, args.target_per_domain * 3))
    print(f"Per-domain 'The ' ceiling: {per_dom_the_ceiling} (max achievable frac={achievable_the_frac:.4f} vs in_db={in_the_total / (args.target_per_domain * 3):.4f})")

    # MUST_FIX-1 assertions
    for label, st in (("Qwen2.5-0.5B", match_stats_05), ("Llama-3.2-1B", match_stats_ll)):
        assert st["abs_diff_words"] <= 0.30, f"{label} abs_diff_words={st['abs_diff_words']:.3f}"
        assert st["abs_diff_chars"] <= 2.50, f"{label} abs_diff_chars={st['abs_diff_chars']:.3f}"
        assert st["abs_diff_toks"] <= 0.50, f"{label} abs_diff_toks={st['abs_diff_toks']:.3f}"
        assert st["char_ks_pvalue"] > 0.10, f"{label} char_ks_pvalue={st['char_ks_pvalue']:.4f}"
        assert st["tok_ks_pvalue"] > 0.10, f"{label} tok_ks_pvalue={st['tok_ks_pvalue']:.4f}"
        # Assert selected "The " rate is exact optimum within 0.01 of strict per-domain ceiling (or 0.03 of in_db)
        assert (st["abs_diff_starts_the_frac"] <= 0.03) or (
            abs(st["sil_starts_the_frac"] - achievable_the_frac) <= 0.01
        ), (
            f"{label} sil_starts_the_frac={st['sil_starts_the_frac']:.4f} vs "
            f"in_db={st['in_starts_the_frac']:.4f} (ceiling={achievable_the_frac:.4f})"
        )
        assert st["abs_diff_std_toks"] <= 0.35, f"{label} abs_diff_std_toks={st['abs_diff_std_toks']:.4f}"

    audit_lt = audit_ood_silence_zero_overlap(
        snapshot, selected_lt, check_substrings=True, check_rare_tokens=True
    )
    assert audit_lt["all_clean"] is True
    print("LT audit:", json.dumps(audit_lt, indent=2))

    lt_payload = {
        "schema": "exp22_ood_silence_pool_v1",
        "tier": "long_tail",
        "source_snapshot_sha256": snap_payload_sha,
        "source_candidates_sha256": cand_payload_sha or cand_file_sha,
        "source_candidates_file_sha256": cand_file_sha,
        "screen_cache_used": eff_allowed is not None,
        "n_screen_passed_qids": len(passed_qids),
        "surplus_counts_by_domain": lt_dom_counts,
        "per_domain_starts_the_ceiling": per_dom_the_ceiling,
        "achievable_starts_the_frac": achievable_the_frac,
        "target_per_domain": int(args.target_per_domain),
        "seed": int(args.seed),
        "distribution_match_stats": {
            "Qwen/Qwen2.5-0.5B-Instruct": match_stats_05,
            "Qwen/Qwen2.5-1.5B-Instruct": match_stats_15,
            "unsloth/Llama-3.2-1B-Instruct": match_stats_ll,
        },
        "audit": audit_lt,
        "sha256": audit_lt["sha256"],
        "ood_silence_entities": selected_lt,
    }
    _check_json_finite(lt_payload)
    args.out_lt.parent.mkdir(parents=True, exist_ok=True)
    args.out_lt.write_text(json.dumps(lt_payload, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.out_lt} ({len(selected_lt)} entities)")

    # Build disjoint famous OOD-silence pool for WIKI_CF popularity-matched control (SHOULD_FIX-2)
    lt_qids = {str(e.get("qid") or "") for e in selected_lt}
    lt_names = {_normalize_label(nm) for e in selected_lt for nm in _entity_names(e) if _normalize_label(nm)}
    clean_famous = _filter_strict_clean(
        raw_famous,
        snap_qids,
        snap_names,
        rare_in_db_tokens,
        allowed_qids=None,
        exclude_qids=lt_qids,
        exclude_names=lt_names,
    )
    fam_dom_counts = dict(Counter(e.get("domain") for e in clean_famous))
    print(f"Strict-clean famous surplus: {len(clean_famous)} {fam_dom_counts}")

    # Pick famous_per_domain (or up to available min per domain)
    eff_fam_per_dom = min(
        int(args.famous_per_domain),
        min(fam_dom_counts.get(d, 0) for d in ("cinema", "literature", "institutions")),
    )
    assert eff_fam_per_dom >= 8, f"Insufficient clean famous candidates: {fam_dom_counts}"

    cf_ents = snapshot.get("cf_entities") or []
    selected_famous, fam_match_05 = match_ood_silence_distribution(
        clean_famous,
        cf_ents if cf_ents else snapshot["in_db_entities"],
        tok_05,
        target_per_domain=eff_fam_per_dom,
        seed=args.seed + 13,
    )
    # Verify disjointness vs BOTH snapshot (all 5 splits + wiki_alias_items) AND long-tail pool
    audit_fam = audit_ood_silence_zero_overlap(
        snapshot, selected_famous, check_substrings=True, check_rare_tokens=True
    )
    assert audit_fam["all_clean"] is True
    fam_qids = {str(e.get("qid") or "") for e in selected_famous}
    assert not (fam_qids & lt_qids), "Famous pool overlaps long-tail pool!"

    fam_sl = [int(e.get("sitelinks", 0)) for e in selected_famous]
    cf_sl = [int(e.get("sitelinks", 0)) for e in cf_ents]
    print(
        f"Famous pool ({len(selected_famous)} ents): sitelinks mean={np.mean(fam_sl):.1f} "
        f"[{min(fam_sl)}..{max(fam_sl)}] vs cf_entities mean={np.mean(cf_sl):.1f} [{min(cf_sl)}..{max(cf_sl)}]"
    )
    print("Famous audit:", json.dumps(audit_fam, indent=2))

    fam_payload = {
        "schema": "exp22_famous_ood_silence_pool_v1",
        "tier": "famous",
        "source_snapshot_sha256": snap_payload_sha,
        "source_candidates_sha256": cand_payload_sha or cand_file_sha,
        "source_candidates_file_sha256": cand_file_sha,
        "surplus_counts_by_domain": fam_dom_counts,
        "target_per_domain": int(eff_fam_per_dom),
        "seed": int(args.seed + 13),
        "sitelinks_summary": {
            "famous_ood_silence_mean": float(np.mean(fam_sl)),
            "famous_ood_silence_min": int(min(fam_sl)),
            "famous_ood_silence_max": int(max(fam_sl)),
            "cf_entities_mean": float(np.mean(cf_sl)) if cf_sl else 0.0,
            "cf_entities_min": int(min(cf_sl)) if cf_sl else 0,
            "cf_entities_max": int(max(cf_sl)) if cf_sl else 0,
        },
        "distribution_match_stats": {
            "Qwen/Qwen2.5-0.5B-Instruct": fam_match_05,
        },
        "audit": audit_fam,
        "sha256": audit_fam["sha256"],
        "ood_silence_entities": selected_famous,
    }
    _check_json_finite(fam_payload)
    args.out_famous.write_text(json.dumps(fam_payload, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.out_famous} ({len(selected_famous)} entities)")


if __name__ == "__main__":
    main()
