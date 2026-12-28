"""General Frozen-Core Query Decomposer for Implicit Multi-Hop Bus Queries (Exp 18).

Runs purely on the frozen Core (`gamma = 0`) using a domain-general few-shot prompt
(zero synthetic regexes, zero MQuAKE eval examples!) that iteratively emits either:
  - `Subquery: <single atomic factual question>`
  - `Final: <short final answer>`

Drives any `lookup_fn(subquery) -> BusReadResult` cleanly so CCBG's Scoped Memory-Bus
and iterative RAG baselines share the exact same decomposer and loop logic.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .baselines import (
    compute_rag_counterfactual_features,
    format_rag_context_prompt,
)
from .benchmarks import wrap_qa
from .bus_controller import (
    BusReadResult,
    LocalMidBandEgress,
    PreBandIngressGate,
    _build_parallel_delta_hooks,
    _generate_text,
    extract_local_egress_features,
)
from .operators import DBCartridge
from .splice import get_special_token_ids

# Domain-general few-shot examples using fictional entities (never in MQuAKE-CF eval!).
DEFAULT_DECOMPOSER_FEW_SHOT = """Decompose multi-hop questions into one standalone atomic factual question at a time.
Given the question and the resolved trace so far, respond with EXACTLY ONE line:
- `Subquery: <single atomic factual question>` if you need another fact
- `Final: <concise answer>` once you have enough facts to answer

Example 1:
Question: What is the currency of the country where the author of The Amber Compass was born?
Trace:
- None
Next:
Subquery: Who is the author of The Amber Compass?

Example 2:
Question: What is the currency of the country where the author of The Amber Compass was born?
Trace:
- Subquery 1: Who is the author of The Amber Compass? -> Answer 1: Elena Novak
Next:
Subquery: In which country was Elena Novak born?

Example 3:
Question: What is the currency of the country where the author of The Amber Compass was born?
Trace:
- Subquery 1: Who is the author of The Amber Compass? -> Answer 1: Elena Novak
- Subquery 2: In which country was Elena Novak born? -> Answer 2: Valoria
Next:
Subquery: What is the currency of Valoria?

Example 4:
Question: What is the currency of the country where the author of The Amber Compass was born?
Trace:
- Subquery 1: Who is the author of The Amber Compass? -> Answer 1: Elena Novak
- Subquery 2: In which country was Elena Novak born? -> Answer 2: Valoria
- Subquery 3: What is the currency of Valoria? -> Answer 3: Solari
Next:
Final: Solari

Example 5:
Question: Who directs the studio that developed Project Kestrel?
Trace:
- Subquery 1: Which studio developed Project Kestrel? -> Answer 1: Northbridge Labs
Next:
Subquery: Who directs Northbridge Labs?

Example 6:
Question: Who directs the studio that developed Project Kestrel?
Trace:
- Subquery 1: Which studio developed Project Kestrel? -> Answer 1: Northbridge Labs
- Subquery 2: Who directs Northbridge Labs? -> Answer 2: Marcus Lin
Next:
Final: Marcus Lin
"""

_SUBQUERY_RE = re.compile(r"^\s*(?:[-*]\s*)?(?:next\s+)?subquery(?:\s+\d+)?\s*:\s*(.+?)\s*$", re.IGNORECASE)
_FINAL_RE = re.compile(r"^\s*(?:[-*]\s*)?final(?:\s+answer)?\s*:\s*(.+?)\s*$", re.IGNORECASE)


def format_decomposer_prompt(
    question: str,
    steps: Sequence["MultiHopStep"],
    *,
    few_shot: str = DEFAULT_DECOMPOSER_FEW_SHOT,
) -> str:
    """Format the general few-shot decomposition prompt for the current hop trace."""
    if not steps:
        trace_block = "- None"
    else:
        trace_block = "\n".join(
            f"- Subquery {s.hop}: {s.subquery} -> Answer {s.hop}: {s.value}"
            for s in steps
        )
    return (
        f"{few_shot.rstrip()}\n\n"
        f"Question: {question.strip()}\n"
        f"Trace:\n{trace_block}\n"
        f"Next:\n"
    )


def _strip_echoed_trace(val: str) -> str:
    """Strip trailing `-> Answer...` if a small model echoes the few-shot trace format."""
    val = re.split(r"\s*->\s*answer(?:\s+\d+)?\s*:", val, maxsplit=1, flags=re.IGNORECASE)[0]
    return val.strip().strip("`")


def parse_decomposer_output(text: str) -> Tuple[Literal["SUBQUERY", "FINAL", "INVALID"], str]:
    """Parse a decomposer response into `('SUBQUERY' | 'FINAL' | 'INVALID', payload)`."""
    cleaned = (text or "").strip().replace("```", "")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in lines:
        m_sub = _SUBQUERY_RE.match(ln)
        if m_sub:
            val = _strip_echoed_trace(m_sub.group(1))
            if val:
                return "SUBQUERY", val
        m_fin = _FINAL_RE.match(ln)
        if m_fin:
            val = _strip_echoed_trace(m_fin.group(1))
            if val:
                return "FINAL", val
    # Check inline occurrence if chatty model put prefix text before marker
    m_sub_in = re.search(r"subquery(?:\s+\d+)?\s*:\s*([^\n]+)", cleaned, re.IGNORECASE)
    if m_sub_in:
        val = _strip_echoed_trace(m_sub_in.group(1))
        if val:
            return "SUBQUERY", val
    m_fin_in = re.search(r"final(?:\s+answer)?\s*:\s*([^\n]+)", cleaned, re.IGNORECASE)
    if m_fin_in:
        val = _strip_echoed_trace(m_fin_in.group(1))
        if val:
            return "FINAL", val
    first = lines[0] if lines else ""
    return "INVALID", first


@dataclass
class MultiHopStep:
    hop: int
    subquery: str
    status: str  # "HIT" | "MISS" | "BYPASS"
    value: str
    reason: str = ""
    bus_result: Optional[BusReadResult] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hop": int(self.hop),
            "subquery": self.subquery,
            "status": self.status,
            "value": self.value,
            "reason": self.reason,
        }


@dataclass
class MultiHopTrace:
    question: str
    status: Literal["ANSWERED", "ABSTAINED", "ERROR"]
    final_answer: str
    hops: List[MultiHopStep] = field(default_factory=list)
    n_lookups: int = 0
    miss_hop: Optional[int] = None
    raw_outputs: List[str] = field(default_factory=list)
    decomposer_valid: bool = True
    latency_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "status": self.status,
            "final_answer": self.final_answer,
            "hops": [h.to_dict() for h in self.hops],
            "n_lookups": int(self.n_lookups),
            "miss_hop": self.miss_hop,
            "decomposer_valid": bool(self.decomposer_valid),
            "latency_ms": round(float(self.latency_ms), 2),
        }


def _clean_short_answer(text: str) -> str:
    s = (text or "").strip()
    if "\n" in s:
        s = s.splitlines()[0].strip()
    return s.rstrip(". ")


class CoreQueryDecomposer:
    """Frozen-Core (`gamma = 0`) iterative multi-hop query decomposer."""

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        tok: Optional[Any] = None,
        *,
        few_shot: str = DEFAULT_DECOMPOSER_FEW_SHOT,
        max_new_tokens: int = 40,
        generate_fn: Optional[Callable[[str], str]] = None,
        bypass_generate_fn: Optional[Callable[[str], str]] = None,
        use_chat_template: bool = False,
    ) -> None:
        self.model = model
        self.tok = tok
        self.few_shot = few_shot
        self.max_new_tokens = int(max_new_tokens)
        self.generate_fn = generate_fn
        self.bypass_generate_fn = bypass_generate_fn
        self.use_chat_template = bool(use_chat_template)

    def _call_core(self, prompt: str, *, max_new_tokens: Optional[int] = None, stop_on_newline: bool = False) -> str:
        if self.generate_fn is not None:
            return str(self.generate_fn(prompt))
        if self.model is None or self.tok is None:
            raise ValueError("CoreQueryDecomposer requires either `generate_fn` or (`model`, `tok`).")
        n_tok = self.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        if stop_on_newline and not self.use_chat_template:
            # Single KV-cached generate() call with optional newline StoppingCriteria (zero re-prefill!)
            dev = next(self.model.parameters()).device
            ids = self.tok.encode(prompt, return_tensors="pt", add_special_tokens=True).to(dev)
            prompt_len = int(ids.shape[1])
            eos_id = getattr(self.tok, "eos_token_id", None)
            pad_id = getattr(self.tok, "pad_token_id", None)
            if pad_id is None:
                pad_id = eos_id if eos_id is not None else 0
            gen_kw: Dict[str, Any] = {
                "input_ids": ids,
                "max_new_tokens": n_tok,
                "do_sample": False,
                "pad_token_id": pad_id,
            }
            if eos_id is not None:
                gen_kw["eos_token_id"] = eos_id
            try:
                from transformers import StoppingCriteria, StoppingCriteriaList

                nl_ids = {int(x) for x in self.tok.encode("\n", add_special_tokens=False)}

                class _StopOnFirstNonEmptyNewline(StoppingCriteria):
                    def __init__(self, tok_ref: Any, start_len: int, nl_set: set[int]) -> None:
                        self._tok = tok_ref
                        self._start = start_len
                        self._nl = nl_set

                    def __call__(self, input_ids: torch.LongTensor, _scores: torch.FloatTensor, **_kw: Any) -> bool:
                        if input_ids.shape[1] <= self._start:
                            return False
                        last_id = int(input_ids[0, -1].item())
                        if last_id in self._nl:
                            txt = self._tok.decode(input_ids[0, self._start :], skip_special_tokens=True).strip()
                            return bool(txt)
                        return False

                if nl_ids:
                    gen_kw["stopping_criteria"] = StoppingCriteriaList(
                        [_StopOnFirstNonEmptyNewline(self.tok, prompt_len, nl_ids)]
                    )
            except ImportError:
                pass
            with torch.no_grad():
                try:
                    out = self.model.generate(**gen_kw)
                except TypeError:
                    gen_kw.pop("stopping_criteria", None)
                    out = self.model.generate(**gen_kw)
            txt = self.tok.decode(out[0, prompt_len:], skip_special_tokens=True).strip()
            if "\n" in txt:
                txt = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
            return txt
        return _generate_text(
            self.model,
            self.tok,
            prompt,
            max_new_tokens=n_tok,
            use_chat_template=self.use_chat_template,
            stop_at_double_newline=True,
        )

    def next_step(
        self,
        question: str,
        steps: Sequence[MultiHopStep],
    ) -> Tuple[Literal["SUBQUERY", "FINAL", "INVALID"], str, str]:
        prompt = format_decomposer_prompt(question, steps, few_shot=self.few_shot)
        raw = self._call_core(prompt, max_new_tokens=self.max_new_tokens, stop_on_newline=True)
        kind, payload = parse_decomposer_output(raw)
        return kind, payload, raw

    def answer_bypass_subquery(self, subquery: str) -> str:
        if self.bypass_generate_fn is not None:
            return _clean_short_answer(str(self.bypass_generate_fn(subquery)))
        prompt = wrap_qa(subquery)
        return _clean_short_answer(self._call_core(prompt, max_new_tokens=16))

    def force_final(self, question: str, steps: Sequence[MultiHopStep]) -> str:
        if not steps:
            return ""
        # Ask frozen Core to produce Final: from gathered trace; fallback to last resolved value.
        prompt = format_decomposer_prompt(question, steps, few_shot=self.few_shot) + "Final:"
        raw = self._call_core(prompt, max_new_tokens=16)
        ans = _clean_short_answer(raw)
        return ans if ans else steps[-1].value


def run_multihop_bus_query(
    question: str,
    decomposer: CoreQueryDecomposer,
    lookup_fn: Callable[[str], BusReadResult],
    *,
    max_hops: int = 3,
    stop_on_miss: bool = True,
) -> MultiHopTrace:
    """Execute an iterative multi-hop query over any `lookup_fn -> BusReadResult`."""
    t0 = time.time()
    steps: List[MultiHopStep] = []
    raw_outputs: List[str] = []
    n_lookups = 0
    decomposer_valid = True

    for hop in range(1, max(1, int(max_hops)) + 1):
        kind, payload, raw = decomposer.next_step(question, steps)
        raw_outputs.append(raw)

        if kind == "FINAL":
            return MultiHopTrace(
                question=question,
                status="ANSWERED",
                final_answer=_clean_short_answer(payload),
                hops=steps,
                n_lookups=n_lookups,
                miss_hop=None,
                raw_outputs=raw_outputs,
                decomposer_valid=decomposer_valid,
                latency_ms=(time.time() - t0) * 1000.0,
            )

        if kind == "INVALID":
            decomposer_valid = False
            if not steps:
                return MultiHopTrace(
                    question=question,
                    status="ERROR",
                    final_answer=_clean_short_answer(payload),
                    hops=steps,
                    n_lookups=n_lookups,
                    miss_hop=None,
                    raw_outputs=raw_outputs,
                    decomposer_valid=False,
                    latency_ms=(time.time() - t0) * 1000.0,
                )
            break

        # kind == "SUBQUERY"
        res = lookup_fn(payload)
        n_lookups += 1

        if res.status == "HIT":
            val = _clean_short_answer(res.value or "")
            steps.append(MultiHopStep(hop=hop, subquery=payload, status="HIT", value=val, reason=res.reason, bus_result=res))
        elif res.status == "MISS":
            steps.append(MultiHopStep(hop=hop, subquery=payload, status="MISS", value="", reason=res.reason, bus_result=res))
            if stop_on_miss:
                return MultiHopTrace(
                    question=question,
                    status="ABSTAINED",
                    final_answer="I don't know",
                    hops=steps,
                    n_lookups=n_lookups,
                    miss_hop=hop,
                    raw_outputs=raw_outputs,
                    decomposer_valid=decomposer_valid,
                    latency_ms=(time.time() - t0) * 1000.0,
                )
        else:  # "BYPASS"
            core_ans = decomposer.answer_bypass_subquery(payload)
            steps.append(
                MultiHopStep(
                    hop=hop,
                    subquery=payload,
                    status="BYPASS",
                    value=core_ans,
                    reason=res.reason or "off_schema_bypass",
                    bus_result=res,
                )
            )

    # Max hops reached (or invalid follow-up after >=1 valid hop): synthesize Final via frozen Core.
    final_ans = decomposer.force_final(question, steps)
    return MultiHopTrace(
        question=question,
        status="ANSWERED" if final_ans else "ERROR",
        final_answer=final_ans,
        hops=steps,
        n_lookups=n_lookups,
        miss_hop=None,
        raw_outputs=raw_outputs,
        decomposer_valid=decomposer_valid,
        latency_ms=(time.time() - t0) * 1000.0,
    )


def make_ccbg_bus_lookup_fn(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    ingress_gate: Optional[PreBandIngressGate],
    egress_gate: Optional[LocalMidBandEgress],
    *,
    tau_c: float = 0.50,
    max_new_tokens: int = 16,
) -> Callable[[str], BusReadResult]:
    """Build a Scoped Memory-Bus `lookup_fn` backed by CCBG Cartridge + Ingress + Egress."""

    def _lookup(subquery: str) -> BusReadResult:
        qa_prompt = wrap_qa(subquery)
        g_prob = 1.0
        if ingress_gate is not None:
            logits, probs = ingress_gate.score_prompts(model, tok, [qa_prompt], batch_size=1, use_tau=True)
            g_prob = float(probs[0])
            if float(logits[0]) < float(ingress_gate.tau_g_logit):
                return BusReadResult(
                    status="BYPASS",
                    query=subquery,
                    reason="off_schema_bypass",
                    g_rel=g_prob,
                )

        c_val = 1.0
        if egress_gate is not None:
            feats = extract_local_egress_features(model, tok, cartridge, [qa_prompt], batch_size=1)
            _, _, c_arr = egress_gate.predict_components(
                feats["s_key"],
                feats["rel_write_last"],
                feats["rel_write_max"],
                feats["vocab_margin"],
                feats["H_out"],
            )
            c_val = float(c_arr[0])
            if c_val < float(tau_c):
                return BusReadResult(
                    status="MISS",
                    query=subquery,
                    reason="low_confidence_miss",
                    g_rel=g_prob,
                    c_DB=c_val,
                )

        handles, _ = _build_parallel_delta_hooks(model, cartridge)
        try:
            ans = _generate_text(model, tok, qa_prompt, max_new_tokens=max_new_tokens, stop_at_double_newline=True)
        finally:
            for h in handles:
                h.remove()

        ans = _clean_short_answer(ans)
        return BusReadResult(
            status="HIT",
            query=subquery,
            value=ans,
            reason="verified_cartridge",
            g_rel=g_prob,
            c_DB=c_val,
            p_conf=c_val,
        )

    return _lookup


def make_rag_bus_lookup_fn(
    model: nn.Module,
    tok: Any,
    retriever: Any,
    rag_gate: Any,
    *,
    top_k: int = 3,
    max_new_tokens: int = 16,
) -> Callable[[str], BusReadResult]:
    """Build a Memory-Bus `lookup_fn` backed by RAG (`BM25`/`Dense`) + `RAGCounterfactualGate`."""
    sp_ids = get_special_token_ids(tok, vocab_size=int(model.config.vocab_size))

    def _lookup(subquery: str) -> BusReadResult:
        qa_prompt = wrap_qa(subquery)
        hits = retriever.query(subquery, top_k=top_k)
        docs = [d for d, _ in hits]
        s1 = float(hits[0][1]) if hits else 0.0
        feats = compute_rag_counterfactual_features(model, tok, qa_prompt, docs, s1, sp_ids)
        prob = float(rag_gate.predict_proba([feats])[0])
        if prob < float(rag_gate.tau) or not docs:
            return BusReadResult(
                status="MISS",
                query=subquery,
                reason="low_confidence_miss",
                c_DB=prob,
                p_conf=prob,
            )
        ctx_prompt = format_rag_context_prompt(qa_prompt, docs)
        ans = _generate_text(model, tok, ctx_prompt, max_new_tokens=max_new_tokens, stop_at_double_newline=True)
        ans = _clean_short_answer(ans)
        return BusReadResult(
            status="HIT",
            query=subquery,
            value=ans,
            reason="verified_cartridge",
            c_DB=prob,
            p_conf=prob,
        )

    return _lookup
