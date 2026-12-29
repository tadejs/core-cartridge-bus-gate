"""Reformulated CCBG Memory-Bus & Transparent Non-Terminating Abstention Controller.

Conceptual Reformulation (Scoped Memory-Bus / Cache-Controller):
  - Core (Frozen Transformer): Owns the entire conversation end-to-end (User <-> Core <-> User)
    and is NEVER terminated by the Gate on a missing fact.
  - Bus (MemoryBus): Bidirectional memory channel attached alongside the Core, carrying read
    requests out and typed `BusReadResult(status="HIT" | "MISS" | "BYPASS", ...)` back in.
  - Ingress (g_rel / Address Decoder): Strictly causal pre-band linear chip-select reading
    h_{l_pre} before L_bind (with optional dual-tap [h_{l_pre}; h_{l_mid}] ablation mode).
    Off-schema traffic stays at gamma = 0, Delta-KL = 0.
  - Egress (Verify / Read-Validity Check): Validates Cartridge provenance before committing a
    read to the Core's stream. On MISS, returns a non-fatal epistemic signal (gamma <- 0 +
    typed MISS reason) instead of aborting the turn.

Supports five runtime modes through `run_transparent_turn()`:
  1. "baseline_hard_abort"   : Legacy single-turn wrapper that aborts the turn on first MISS.
  2. "option_a_bus_hit_miss" : Scoped Bus HIT/MISS/BYPASS grounding block + gamma=0 Core turn.
  3. "option_b_soft_fallback": Additive overlay (gamma <- 0 on MISS, bare Core answers freely).
  4. "option_c_internal_steer": Fully in-model 1-pass PreBandIngress + LocalMidBandEgress +
                                clause-scoped abstention steering vector (v_abstain).
  5. "option_d_hybrid_trap"  : Per-token PreBandIngress + Egress (local_1pass or
                                counterfactual_2pass) + non-fatal inline Cache-Miss Trap.
"""
from __future__ import annotations

from ._bus_common import (
    BusReadResult,
    BusReason,
    BusStatus,
    DEFAULT_CAL_NEG_RELATIONS,
    ExtractedSubquery,
    GatePolicy,
    TransparentTurnResult,
    TurnMode,
    _CLAUSE_DELIMITERS,
    _NON_ENTITY_WORDS,
    _build_parallel_delta_hooks,
    _causal_ema_pool,
    _causal_window_pool,
    _extract_hidden_states,
    _find_content_span,
    _generate_text,
    _select_mid_band,
    _select_realworld_mid_band,
)
from .bus.steer import (
    ClauseAbstentionSteerer,
    _canonical_lookup_prompt,
    _classify_miss_reason,
    _extract_entity_from_clause,
    _extract_relation_from_clause,
    _looks_like_math_or_core_clause,
    _resolve_bus_read,
    extract_memory_reads,
    fit_abstention_steering_vector,
    format_bus_context_block,
    run_transparent_turn,
    trace_per_token_ingress,
)
from .gates.egress import (
    LocalMidBandEgress,
    _calibrate_scalar_floor,
    extract_local_egress_features,
    fit_local_midband_egress,
)
from .gates.ingress import (
    PreBandIngressGate,
    _deterministic_kmeans_labels,
    _extract_raw_layer_states_sorted,
    _fit_slda_params,
    _make_lcal_prefix_snippets,
    _pick_loto_youden_tau,
    _pool_causal_ema_np,
    _pool_causal_window_np,
    _score_slda_scales_np,
    _slda_raw_margin,
    _strip_qa_wrapper,
    fit_preband_ingress_gate,
    fit_slda_preband_ingress_gate,
)
from .gates.keymatch import (
    KeyMatchCausalGate,
    _psi_log_rel_write,
    fit_key_match_causal_gate,
    mount_gated_cartridge_1pass,
)
from .operators import transplant_db
from .splice import _build_zero_oracle_bus_prompt

__all__ = [
    "BusStatus",
    "BusReason",
    "TurnMode",
    "GatePolicy",
    "DEFAULT_CAL_NEG_RELATIONS",
    "BusReadResult",
    "ExtractedSubquery",
    "TransparentTurnResult",
    "PreBandIngressGate",
    "fit_slda_preband_ingress_gate",
    "fit_preband_ingress_gate",
    "KeyMatchCausalGate",
    "fit_key_match_causal_gate",
    "mount_gated_cartridge_1pass",
    "LocalMidBandEgress",
    "extract_local_egress_features",
    "fit_local_midband_egress",
    "ClauseAbstentionSteerer",
    "fit_abstention_steering_vector",
    "extract_memory_reads",
    "format_bus_context_block",
    "run_transparent_turn",
    "trace_per_token_ingress",
]
