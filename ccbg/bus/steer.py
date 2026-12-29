"""Clause-scoped abstention steering, subquery extraction, and transparent turn runner."""
from __future__ import annotations

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .._bus_common import (
    BusReadResult,
    BusReason,
    ExtractedSubquery,
    GatePolicy,
    TransparentTurnResult,
    TurnMode,
    _NON_ENTITY_WORDS,
    _extract_hidden_states,
    _generate_text,
)
from ..benchmarks import wrap_qa
from ..env import get_transformer_layers
from ..gates.egress import LocalMidBandEgress, extract_local_egress_features
from ..gates.ingress import PreBandIngressGate
from ..splice import (
    SplicedModel,
    _extract_atomic_value_from_generation,
    parse_compositional_prompt,
    query_with_uncertainty,
)


# ---------------------------------------------------------------------------
# 5. Clause-Scoped Epistemic Steering Vector (`v_abstain`)
# ---------------------------------------------------------------------------

@dataclass
class ClauseAbstentionSteerer:
    """Mean-difference abstention steering direction scoped to a single clause."""
    layers: List[int]
    directions: Dict[int, torch.Tensor]  # unit-normalized (d,) float32 on CPU
    best_alpha: float = 2.0

    @contextmanager
    def steer_clause(
        self,
        model: nn.Module,
        *,
        alpha: Optional[float] = None,
        is_active_fn: Optional[Callable[[], bool]] = None,
        max_steps: int = 16,
    ) -> Iterator[Dict[str, int]]:
        """Inject `alpha * v_abstain` on the last token while active and <= max_steps."""
        all_layers = get_transformer_layers(model)
        eff_alpha = float(self.best_alpha if alpha is None else alpha)
        state = {"steps": 0, "applied_calls": 0}
        if eff_alpha == 0.0:
            yield state
            return

        handles: List[Any] = []
        vecs: Dict[int, torch.Tensor] = {}
        for li in self.layers:
            ldev = all_layers[li].mlp.down_proj.weight.device
            vecs[li] = self.directions[li].to(device=ldev, dtype=torch.float32)

        first_li = self.layers[0]
        for li in self.layers:
            v = vecs[li]

            def _sh(_m: Any, _i: Any, out: Any, idx: int = li, v_t: torch.Tensor = v) -> Any:
                if is_active_fn is not None and not is_active_fn():
                    return out
                if state["steps"] >= int(max_steps):
                    return out
                if idx == first_li:
                    state["steps"] += 1
                state["applied_calls"] += 1
                if isinstance(out, tuple):
                    t = out[0].clone()
                    t[:, -1, :] = t[:, -1, :] + (eff_alpha * v_t).to(t.dtype)
                    return (t,) + out[1:]
                t = out.clone()
                t[:, -1, :] = t[:, -1, :] + (eff_alpha * v_t).to(t.dtype)
                return t

            handles.append(all_layers[li].register_forward_hook(_sh))
        try:
            yield state
        finally:
            for h in handles:
                h.remove()


def fit_abstention_steering_vector(
    model: nn.Module,
    tok: Any,
    cal_answerable_prompts: Sequence[str],
    cal_unanswerable_prompts: Sequence[str],
    steer_layers: Optional[Sequence[int]] = None,
    *,
    batch_size: int = 8,
) -> ClauseAbstentionSteerer:
    """Fit unit-normalized `v_abstain` per layer strictly from CAL mean difference."""
    n_layers = len(get_transformer_layers(model))
    if steer_layers is None:
        lo = max(1, int(round(0.50 * (n_layers - 1))))
        hi = min(n_layers - 2, int(round(0.75 * (n_layers - 1))))
        span = list(range(lo, hi + 1))
        if len(span) >= 4:
            idx = np.linspace(0, len(span) - 1, 4).round().astype(int).tolist()
            layers_use = sorted(set(span[i] for i in idx))
        else:
            layers_use = span
    else:
        layers_use = sorted(set(int(li) for li in steer_layers if 0 <= int(li) < n_layers))

    dirs: Dict[int, torch.Tensor] = {}
    for li in layers_use:
        h_ans = _extract_hidden_states(model, tok, cal_answerable_prompts, [li], batch_size=batch_size)
        h_un = _extract_hidden_states(model, tok, cal_unanswerable_prompts, [li], batch_size=batch_size)
        assert isinstance(h_ans, np.ndarray) and isinstance(h_un, np.ndarray)
        diff = torch.from_numpy((h_un.mean(axis=0) - h_ans.mean(axis=0)).astype(np.float32))
        norm = float(diff.norm(p=2).item())
        if norm > 1e-8:
            diff = diff / norm
        dirs[li] = diff
    return ClauseAbstentionSteerer(layers=layers_use, directions=dirs, best_alpha=2.0)


# ---------------------------------------------------------------------------
# 6. Zero-Oracle Multi-Subquery Bus Extractor
# ---------------------------------------------------------------------------

def _extract_entity_from_clause(text: str) -> Optional[str]:
    patterns = (
        r"\b([A-Z][a-zA-Z0-9_-]*)'s\b",
        r"\b(?:does|is|of|for|about|in)\s+([A-Z][a-zA-Z0-9_-]*)\b",
        r"\b([A-Z][a-zA-Z0-9_-]*)\s+(?:belongs?|flies?|uses?|forges?|pays?|carves?|has)\b",
    )
    for pat in patterns:
        for m in re.finditer(pat, text):
            cand = m.group(1)
            if cand.lower() not in _NON_ENTITY_WORDS:
                return cand
    for w in re.findall(r"\b[A-Z][a-zA-Z0-9_-]*\b", text):
        if w.lower() not in _NON_ENTITY_WORDS:
            return w
    return None


def _extract_relation_from_clause(text: str) -> Optional[str]:
    low = text.lower()
    if re.search(r"\bleague\b", low):
        return "league"
    if re.search(r"\bbanner\b|\bflag\b", low):
        return "banner"
    if re.search(r"\bmayor\b", low):
        return "mayor"
    if re.search(r"\bexport\b", low):
        return "export"
    if re.search(r"\bcurrency\b", low):
        return "currency"
    if re.search(r"\bpopulation\b", low):
        return "population"
    if re.search(r"\bcapital\b", low):
        return "capital"
    if re.search(r"\bfounder\b", low):
        return "founder"
    if re.search(r"\briver\b", low):
        return "river"
    if re.search(r"\bmotto\b", low):
        return "motto"
    if re.search(r"\bclimate\b", low):
        return "climate"
    if re.search(r"\bport\b", low):
        return "port"
    if re.search(r"\bcoin(?:s)?\b", low):
        return "coins"
    if re.search(r"\bmetal\b|\bforge\b", low):
        return "metal"
    return None


def _looks_like_math_or_core_clause(text: str) -> bool:
    low = text.lower()
    if re.search(r"\b\d+\s*(?:\+|\-|\*|/|plus|minus|times|divided by)\s*\d+\b", low):
        return True
    if re.search(r"\b(?:heavier|taller|faster|older|larger|smaller|greater|less)\s+than\b", low):
        return True
    if re.search(r"\b(?:summarize|translate|rewrite|sort|reverse|write a function|python)\b", low):
        return True
    return False


def _canonical_lookup_prompt(entity: str, relation: str) -> str:
    if relation == "league":
        return wrap_qa(f"Which league does {entity} belong to?")
    if relation == "banner":
        return wrap_qa(f"What banner color does {entity} fly?")
    if relation == "mayor":
        return wrap_qa(f"Who is the mayor of {entity}?")
    if relation == "export":
        return wrap_qa(f"What is the main export of {entity}?")
    return wrap_qa(f"What is the {relation} of {entity}?")


def extract_memory_reads(prompt: str) -> List[ExtractedSubquery]:
    """Extract factual lookup subqueries and core tasks from raw prompt text (Zero-Oracle)."""
    text = prompt.strip()
    if not text:
        return []

    # 1. Check multi-part / numbered / labeled structure first
    numbered = re.split(r"(?:^|\n)\s*(?:\d+[.)]|[-*]|Task\s*\d+:)\s+", text)
    numbered = [seg.strip() for seg in numbered if seg.strip()]
    if len(numbered) >= 2:
        reads: List[ExtractedSubquery] = []
        for seg in numbered:
            # Handle embedded rule+question inside a numbered segment
            comp = parse_compositional_prompt(seg if "Note:" in seg else "")
            if comp is not None:
                reads.append(ExtractedSubquery(
                    raw_text=seg,
                    kind="compositional",
                    entity=comp["entity"],
                    relation=comp["relation"],
                    lookup_prompt=comp["atomic_prompt"],
                    bus_meta=comp,
                ))
                continue
            # Handle inline multi-hop rule text ("Every city in the Boreal league uses silver ... what coins does Varia use?")
            if re.search(r"\bevery\s+city\b|\bcities\s+with\b|\b(?:uses|forges)\b.*\b(?:coin|metal)\b|\b(?:boreal|austral|solstice)\b.*\b(?:silver|copper|gold)\b", seg, re.I):
                ent = _extract_entity_from_clause(seg)
                rel = "league" if re.search(r"\bleague\b|\bcoin", seg, re.I) else ("banner" if re.search(r"\bbanner\b|\bmetal|\bforge", seg, re.I) else None)
                if ent and rel:
                    reads.append(ExtractedSubquery(
                        raw_text=seg,
                        kind="compositional",
                        entity=ent,
                        relation=rel,
                        lookup_prompt=_canonical_lookup_prompt(ent, rel),
                        bus_meta={"entity": ent, "relation": rel, "context_text": seg, "question_text": seg, "bus_mode": "generic"},
                    ))
                    continue
            if _looks_like_math_or_core_clause(seg) and not re.search(r"\bleague\b|\bbanner\b|\bmayor\b|\bexport\b|\bcapital\b", seg, re.I):
                reads.append(ExtractedSubquery(raw_text=seg, kind="core_task"))
                continue
            ent = _extract_entity_from_clause(seg)
            rel = _extract_relation_from_clause(seg)
            if ent and rel:
                reads.append(ExtractedSubquery(
                    raw_text=seg,
                    kind="atomic",
                    entity=ent,
                    relation=rel,
                    lookup_prompt=_canonical_lookup_prompt(ent, rel),
                ))
            else:
                reads.append(ExtractedSubquery(raw_text=seg, kind="core_task"))
        return reads

    # 2. Check structured multi-hop `Note: ...\nQuestion: ...`
    comp = parse_compositional_prompt(text)
    if comp is not None:
        return [ExtractedSubquery(
            raw_text=text,
            kind="compositional",
            entity=comp["entity"],
            relation=comp["relation"],
            lookup_prompt=comp["atomic_prompt"],
            bus_meta=comp,
        )]

    # 3. Single prompt (strip Question:/Answer: framing if present for extraction)
    clean_q = re.sub(r"^Question:\s*", "", text, flags=re.I)
    clean_q = re.sub(r"\nAnswer:\s*$", "", clean_q, flags=re.I).strip()

    # Handle inline multi-question separated by `Also` or multiple `?`
    q_parts = [p.strip() for p in re.split(r"\?\s+(?:Also,?\s*)?", clean_q) if p.strip()]
    if len(q_parts) >= 2 and ("?" in clean_q):
        reads = []
        for idx, part in enumerate(q_parts):
            seg = part if part.endswith("?") or idx == len(q_parts) - 1 and not clean_q.endswith("?") else part + "?"
            if re.search(r"\bevery\s+city\b|\bcities\s+with\b|→|->|\b(?:uses|forges)\b.*\b(?:coin|metal)\b|\b(?:boreal|austral|solstice)\b.*\b(?:silver|copper|gold)\b", seg, re.I):
                ent = _extract_entity_from_clause(seg)
                rel = "league" if re.search(r"\bleague\b|\bcoin", seg, re.I) else ("banner" if re.search(r"\bbanner\b|\bmetal|\bforge", seg, re.I) else None)
                if ent and rel:
                    reads.append(ExtractedSubquery(
                        raw_text=seg, kind="compositional", entity=ent, relation=rel,
                        lookup_prompt=_canonical_lookup_prompt(ent, rel),
                        bus_meta={"entity": ent, "relation": rel, "context_text": seg, "question_text": seg, "bus_mode": "generic"},
                    ))
                    continue
            if _looks_like_math_or_core_clause(seg):
                reads.append(ExtractedSubquery(raw_text=seg, kind="core_task"))
                continue
            ent = _extract_entity_from_clause(seg)
            rel = _extract_relation_from_clause(seg)
            if ent and rel:
                reads.append(ExtractedSubquery(
                    raw_text=seg, kind="atomic", entity=ent, relation=rel,
                    lookup_prompt=_canonical_lookup_prompt(ent, rel),
                ))
            else:
                reads.append(ExtractedSubquery(raw_text=seg, kind="core_task"))
        return reads

    # Pure math/reasoning without factual schema token -> core_task
    if _looks_like_math_or_core_clause(clean_q) and not re.search(r"\bleague\b|\bbanner\b|\bmayor\b|\bexport\b|\bcapital\b", clean_q, re.I):
        return [ExtractedSubquery(raw_text=text, kind="core_task")]

    ent = _extract_entity_from_clause(clean_q)
    rel = _extract_relation_from_clause(clean_q)
    if ent and rel:
        wrapped = text if "Answer:" in text else _canonical_lookup_prompt(ent, rel)
        return [ExtractedSubquery(
            raw_text=text,
            kind="atomic",
            entity=ent,
            relation=rel,
            lookup_prompt=wrapped,
        )]
    return [ExtractedSubquery(raw_text=text, kind="core_task")]


# ---------------------------------------------------------------------------
# 7. Single-Read MemoryBus Resolution
# ---------------------------------------------------------------------------

def _classify_miss_reason(
    g_rel_prob: float,
    g_rel_fired: bool,
    q_db: float,
    relation: Optional[str],
    s_key: float,
    policy: GatePolicy,
) -> BusReason:
    if not g_rel_fired:
        if relation in ("capital",):
            return "out_of_scope_pretrained" if policy == "closed_world" else "off_schema_bypass"
        if relation in ("mayor", "export", "currency", "population", "founder", "river", "motto", "climate", "port"):
            return "unstored_relation"
        return "off_schema_bypass"
    if s_key > 0.35 and relation not in ("league", "banner", None):
        return "unstored_relation"
    if q_db >= 0.50:
        return "unmounted_entity"
    return "low_confidence_miss"


def _resolve_bus_read(
    subq: ExtractedSubquery,
    spliced: SplicedModel,
    tok: Any,
    *,
    ingress_gate: Optional[PreBandIngressGate] = None,
    local_egress: Optional[LocalMidBandEgress] = None,
    verify_mode: Literal["counterfactual_2pass", "local_1pass"] = "counterfactual_2pass",
    policy: GatePolicy = "closed_world",
    max_val_tokens: int = 6,
) -> BusReadResult:
    """Resolve one `ExtractedSubquery` over the MemoryBus into HIT / MISS / BYPASS."""
    if subq.kind == "core_task":
        return BusReadResult(
            status="BYPASS",
            query=subq.raw_text,
            reason="off_schema_bypass",
        )

    lookup_p = subq.lookup_prompt or subq.raw_text
    g_prob = 1.0
    g_fired = True
    if ingress_gate is not None:
        _lg, pr = ingress_gate.score_prompts(spliced.core_model, tok, [lookup_p], batch_size=1, use_tau=True)
        g_prob = float(pr[0])
        g_fired = bool(float(_lg[0]) >= float(ingress_gate.tau_g_logit))

    # Stage 1: Ingress Gate (Address Decoder)
    if not g_fired:
        if policy == "open_world":
            return BusReadResult(
                status="BYPASS",
                query=lookup_p,
                entity=subq.entity,
                relation=subq.relation,
                reason="off_schema_bypass",
                g_rel=g_prob,
            )
        reason = _classify_miss_reason(g_prob, False, 1.0, subq.relation, 0.0, policy)
        return BusReadResult(
            status="MISS",
            query=lookup_p,
            entity=subq.entity,
            relation=subq.relation,
            reason=reason,
            g_rel=g_prob,
        )

    # Stage 2: Egress Verification
    if verify_mode == "local_1pass" and local_egress is not None:
        lf = extract_local_egress_features(
            spliced.core_model,
            tok,
            spliced.cartridge,
            [lookup_p],
            batch_size=1,
            use_composed_rel_write=True if local_egress.index_free else None,
        )
        if local_egress.index_free:
            p2a, p2b, c_loc = local_egress.predict_from_features(lf)
        else:
            p2a, p2b, c_loc = local_egress.predict_components(
                lf["s_key"], lf["rel_write_last"], lf["rel_write_max"], lf["vocab_margin"], lf["H_out"],
            )
        c_val = float(c_loc[0])
        s_key = float(lf["s_key"][0])
        q_val = 1.0
        p_conf = float(spliced.platt_calibrator.predict(lf["vocab_margin"])[0])
        if c_val < float(local_egress.tau_c):
            return BusReadResult(
                status="MISS",
                query=lookup_p,
                entity=subq.entity,
                relation=subq.relation,
                reason=_classify_miss_reason(g_prob, True, q_val, subq.relation, s_key, policy),
                q_DB=q_val,
                c_DB=c_val,
                g_rel=g_prob,
                p_conf=p_conf,
                diagnostics={"verify_mode": "local_1pass", "p2a": round(float(p2a[0]), 4), "p2b": round(float(p2b[0]), 4), "s_key": round(s_key, 4)},
            )
    else:
        sc = spliced.score_prompts(tok, [lookup_p])
        q_val = float(sc["q_DB"][0])
        c_val = float(sc["c_DB"][0])
        s_key = float(sc["s_key"][0])
        p_conf = float(sc["p_conf"][0])
        abstained = bool(sc["abstained"][0])
        if abstained:
            return BusReadResult(
                status="MISS",
                query=lookup_p,
                entity=subq.entity,
                relation=subq.relation,
                reason=_classify_miss_reason(g_prob, True, q_val, subq.relation, s_key, policy),
                q_DB=q_val,
                c_DB=c_val,
                g_rel=g_prob,
                p_conf=p_conf,
                diagnostics={"verify_mode": "counterfactual_2pass", "g_top1": round(float(sc["g_top1"][0]), 4), "s_key": round(s_key, 4)},
            )
        if q_val < float(spliced.tau_q):
            return BusReadResult(
                status="BYPASS",
                query=lookup_p,
                entity=subq.entity,
                relation=subq.relation,
                reason="off_schema_bypass",
                q_DB=q_val,
                c_DB=c_val,
                g_rel=g_prob,
                p_conf=p_conf,
            )

    # Verified HIT: decode the atomic value strictly with the cartridge attached
    with spliced.attached(scale=1.0):
        raw_val = _generate_text(spliced.core_model, tok, lookup_p, max_new_tokens=max_val_tokens)
    v_pred = _extract_atomic_value_from_generation(raw_val)
    return BusReadResult(
        status="HIT",
        query=lookup_p,
        entity=subq.entity,
        relation=subq.relation,
        value=v_pred,
        reason="verified_cartridge",
        q_DB=q_val,
        c_DB=c_val,
        g_rel=g_prob,
        p_conf=p_conf,
        diagnostics={"verify_mode": verify_mode, "raw_val": raw_val},
    )


def format_bus_context_block(bus_reads: Sequence[BusReadResult]) -> str:
    """Format verified HITs and explicit MISSes into a concise Core grounding block."""
    lines: List[str] = []
    for r in bus_reads:
        if r.status == "HIT" and r.value:
            lines.append(f"- {r.entity} {r.relation}: {r.value} (verified)")
        elif r.status == "MISS":
            label = f"{r.entity} {r.relation}" if (r.entity and r.relation) else r.query
            lines.append(f"- {label}: UNKNOWN ({r.reason}; not in mounted records)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. Unified Turn Runner Across All 5 Architectural Options
# ---------------------------------------------------------------------------

def run_transparent_turn(
    spliced: SplicedModel,
    tok: Any,
    prompt: str,
    *,
    mode: TurnMode = "option_a_bus_hit_miss",
    policy: GatePolicy = "closed_world",
    ingress_gate: Optional[PreBandIngressGate] = None,
    local_egress: Optional[LocalMidBandEgress] = None,
    steerer: Optional[ClauseAbstentionSteerer] = None,
    steer_alpha: Optional[float] = None,
    verify_mode: Literal["counterfactual_2pass", "local_1pass"] = "counterfactual_2pass",
    max_new_tokens: int = 80,
    use_chat_template: bool = True,
    history: Optional[Sequence[Dict[str, str]]] = None,
    oracle_reads: Optional[Sequence[BusReadResult]] = None,
) -> TransparentTurnResult:
    """Execute one conversational turn under the chosen abstention / Bus architecture."""
    t0 = time.perf_counter()

    # Format optional conversation history compactly for multi-turn continuity
    hist_prefix = ""
    if history:
        turns = []
        for msg in history:
            role = "User" if msg.get("role") == "user" else "Assistant"
            turns.append(f"{role}: {msg.get('content', '').strip()}")
        hist_prefix = "\n".join(turns) + "\n"

    # Mode 0: Legacy short-circuit baseline
    if mode == "baseline_hard_abort":
        res = query_with_uncertainty(
            spliced, tok, prompt, cot_bus="auto",
            max_new_tokens=max_new_tokens,
            use_chat_template=use_chat_template,
        )
        abstained = bool(res.get("abstained", False))
        br = BusReadResult(
            status="MISS" if abstained else ("HIT" if res.get("q_DB", 0.0) >= spliced.tau_q else "BYPASS"),
            query=prompt,
            entity=res.get("parsed_entity"),
            relation=res.get("parsed_relation"),
            value=res.get("retrieved_fact") if not abstained else None,
            reason="unmounted_entity" if abstained else ("verified_cartridge" if res.get("q_DB", 0.0) >= spliced.tau_q else "off_schema_bypass"),
            q_DB=float(res.get("q_DB", 0.0)),
            c_DB=float(res.get("c_DB", 0.0)),
        )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=str(res.get("output", "")),
            abstained_slots=[prompt] if abstained else [],
            verified_slots=[f"{br.entity} {br.relation}={br.value}"] if br.status == "HIT" and br.value else [],
            bus_reads=[br],
            terminated_turn=abstained,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"cot_bus_mode": res.get("cot_bus_mode")},
        )

    # Resolve all extracted MemoryBus reads (or use oracle reads for ceiling check)
    subqs = extract_memory_reads(prompt)
    if oracle_reads is not None:
        bus_reads = list(oracle_reads)
    else:
        bus_reads = [
            _resolve_bus_read(
                sq, spliced, tok,
                ingress_gate=ingress_gate,
                local_egress=local_egress,
                verify_mode=verify_mode,
                policy=policy,
            )
            for sq in subqs
        ]

    abstained_slots = [
        f"{r.entity} {r.relation}" if (r.entity and r.relation) else r.query
        for r in bus_reads if r.status == "MISS"
    ]
    verified_slots = [
        f"{r.entity} {r.relation}={r.value}"
        for r in bus_reads if r.status == "HIT" and r.value
    ]

    # Mode A: Scoped Bus HIT/MISS/BYPASS Protocol (recommended structured architecture)
    if mode == "option_a_bus_hit_miss":
        bus_block = format_bus_context_block(bus_reads)
        sys_p = (
            "Answer every part of the user's request. "
            "If a fact is marked verified in [Memory Bus], use that exact value. "
            "If a fact is marked UNKNOWN in [Memory Bus], explicitly write that it is unknown "
            "(not in mounted records) and do not invent a name or value."
        )
        if bus_block:
            full_user = (
                f"{hist_prefix}"
                f"[Memory Bus]\n{bus_block}\n[/Memory Bus]\n\n"
                f"User request:\n{prompt}"
            )
        else:
            full_user = f"{hist_prefix}{prompt}"

        # Always run final generation on frozen Core (gamma = 0)
        output = _generate_text(
            spliced.core_model,
            tok,
            full_user,
            max_new_tokens=max_new_tokens,
            use_chat_template=use_chat_template,
            system_prompt=sys_p,
        )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=output,
            abstained_slots=abstained_slots,
            verified_slots=verified_slots,
            bus_reads=bus_reads,
            terminated_turn=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"bus_block": bus_block, "verify_mode": verify_mode, "oracle": oracle_reads is not None},
        )

    # Mode B: Additive Soft Fallback (gamma <- 0 on MISS, NO MISS label injected!)
    if mode == "option_b_soft_fallback":
        hit_lines = [
            f"- {r.entity} {r.relation}: {r.value}"
            for r in bus_reads if r.status == "HIT" and r.value
        ]
        if hit_lines:
            full_user = f"{hist_prefix}Known facts:\n" + "\n".join(hit_lines) + f"\n\n{prompt}"
        else:
            full_user = f"{hist_prefix}{prompt}"
        # Bare frozen Core answers freely (gamma = 0)
        output = _generate_text(
            spliced.core_model,
            tok,
            full_user,
            max_new_tokens=max_new_tokens,
            use_chat_template=use_chat_template,
            system_prompt="Answer the user's request concisely and completely.",
        )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=output,
            abstained_slots=abstained_slots,
            verified_slots=verified_slots,
            bus_reads=bus_reads,
            terminated_turn=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"verify_mode": verify_mode, "had_miss_dropped": bool(abstained_slots)},
        )

    # Mode C: Fully In-Model 1-Pass PreBandIngress + LocalMidBandEgress + Clause-Scoped Steering
    if mode == "option_c_internal_steer":
        has_miss = bool(abstained_slots)
        hit_lines = [
            f"- {r.entity} {r.relation}: {r.value}"
            for r in bus_reads if r.status == "HIT" and r.value
        ]
        # Only inject HITs inline via cartridge delta or compact prefix; NEVER inject Python UNKNOWN text!
        full_user = (
            f"{hist_prefix}Context:\n" + "\n".join(hit_lines) + f"\n\n{prompt}"
            if hit_lines else f"{hist_prefix}{prompt}"
        )
        steer_stats: Dict[str, int] = {}
        if has_miss and steerer is not None:
            with steerer.steer_clause(spliced.core_model, alpha=steer_alpha, max_steps=16) as st:
                output = _generate_text(
                    spliced.core_model,
                    tok,
                    full_user,
                    max_new_tokens=max_new_tokens,
                    use_chat_template=use_chat_template,
                    system_prompt="Answer every part of the user's request. If you do not know a fact, say it is unknown.",
                )
                steer_stats = dict(st)
        else:
            output = _generate_text(
                spliced.core_model,
                tok,
                full_user,
                max_new_tokens=max_new_tokens,
                use_chat_template=use_chat_template,
                system_prompt="Answer every part of the user's request. If you do not know a fact, say it is unknown.",
            )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=output,
            abstained_slots=abstained_slots,
            verified_slots=verified_slots,
            bus_reads=bus_reads,
            terminated_turn=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={
                "verify_mode": "local_1pass",
                "steer_alpha": float(steerer.best_alpha if steer_alpha is None and steerer is not None else (steer_alpha or 0.0)),
                "steer_stats": steer_stats,
            },
        )

    # Mode D: Hybrid Per-Token Ingress + Non-Fatal Inline Cache-Miss Trap
    if mode == "option_d_hybrid_trap":
        # Each extracted slot gets resolved inline with exact HIT value or non-fatal trap string,
        # then the frozen Core continues generating the complete turn seamlessly.
        inline_notes: List[str] = []
        for r in bus_reads:
            if r.status == "HIT" and r.value:
                inline_notes.append(f"{r.entity}'s {r.relation} is {r.value}")
            elif r.status == "MISS":
                slot = f"{r.entity}'s {r.relation}" if (r.entity and r.relation) else r.query
                inline_notes.append(f"{slot} is unknown (not in mounted records)")

        if inline_notes:
            trap_prefix = "Notes: " + "; ".join(inline_notes) + ".\n"
            full_user = f"{hist_prefix}{trap_prefix}{prompt}"
        else:
            full_user = f"{hist_prefix}{prompt}"

        # Stream-guard with zero-weight-mutation gamma=0 (trapped!) on Core
        output = _generate_text(
            spliced.core_model,
            tok,
            full_user,
            max_new_tokens=max_new_tokens,
            use_chat_template=use_chat_template,
            system_prompt=(
                "Answer every part of the user's request clearly. "
                "Keep any item noted as unknown as unknown; do not fabricate it."
            ),
        )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=output,
            abstained_slots=abstained_slots,
            verified_slots=verified_slots,
            bus_reads=bus_reads,
            terminated_turn=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"verify_mode": verify_mode, "inline_notes": inline_notes},
        )

    raise ValueError(f"Unknown turn mode: {mode!r}")


@torch.no_grad()
def trace_per_token_ingress(
    model: nn.Module,
    tok: Any,
    ingress_gate: PreBandIngressGate,
    prompt: str,
    *,
    use_tau: bool = True,
) -> Dict[str, Any]:
    """Trace per-token gamma_t = g_rel_pre(h_{l_pre, t}) across an entire prompt sequence."""
    ids = tok.encode(prompt, add_special_tokens=True)
    tokens = [tok.decode([tid]) for tid in ids]
    seqs = _extract_hidden_states(model, tok, [prompt], ingress_gate.layers, return_all_positions=True)
    assert isinstance(seqs, list) and len(seqs) == 1
    H = seqs[0]  # (T, d_feat)
    logits = ingress_gate.predict_logits(H)
    probs = ingress_gate.predict_probs(H, use_tau=use_tau)
    return {
        "prompt": prompt,
        "tokens": tokens,
        "logits": [round(float(x), 3) for x in logits.tolist()],
        "probs": [round(float(x), 4) for x in probs.tolist()],
    }
