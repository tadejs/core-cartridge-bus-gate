"""Credible, steel-manned decoupled baselines for CCBG (Exp 16 & Task 3).

Provides a uniform reversible forward-hook adapter contract (`ReversibleAdapterHandle`)
and zero-leakage implementations of:
  1. `PurePyTorchLoRA`  : Forward-hook LoRA on all 7 projections (`all_linear`) or any
                          projection/layer subset (e.g. mid-band `mlp.down_proj`), with
                          KL-anchored SFT (`train_lora_all_kl`) and steel-manned refusal SFT
                          (`train_lora_refusal_sft`).
  2. `MEMIT`            : Closed-form layer-distributed covariance-regularized editing
                          `Delta W_l = R_l K_l^T (lambda_C C_0 + K_l K_l^T)^{-1}` on
                          `mlp.down_proj` (Meng et al., 2023).
  3. `AlphaEdit`        : Nullspace-constrained closed-form editing using symmetric
                          eigendecomposition of `C_0` (Fang et al., 2024).
  4. Uniform CCBG Gate  : `compute_adapter_splice_features` + `evaluate_adapter_with_ccbg_gate`
                          running the EXACT same Axis-1 / Axis-2 / Platt calibration & scoring
                          logic across ALL adapters (`CCBG_full`, `LoRA_*`, `MidMLP_*`, `MEMIT`,
                          `AlphaEdit`) — zero double standards.
  5. Pure-Python RAG    : Textbook Okapi `BM25Index` and frozen-Core `DenseHiddenRetriever`
                          with timed `delete_fact`, closed-world prompt refusal, and
                          CAL-calibrated `RAGCounterfactualGate`.

All adapters mount strictly via forward hooks (zero base-weight mutation, exact `0.0`
restore diff). All hyperparameters and gate thresholds are tuned strictly on `CAL` pools.
"""
from __future__ import annotations

from .baselines_common import (
    REFUSAL_TEXT,
    TARGET_PROJ_NAMES,
    _TOKEN_RE,
    _batched_value_masked_ce_sum,
    _forward_logits,
    _forward_logits_tail,
    _greedy_decode,
    _pad_id,
    _resolve_submodule,
    _safe_auroc,
    _tok_ids,
    _value_masked_ce,
    compute_ece,
    is_refusal_text,
)
from .baselines_adapters import (
    CartridgeAdapterHandle,
    MatrixDeltaAdapter,
    PurePyTorchLoRA,
    ReversibleAdapterHandle,
    _apply_hook_deltas_ctx,
    _collect_layer_keys_and_outputs,
    _fact_subject_prompt_and_pos,
    _projector_from_eigh,
    _safe_eigh_cov,
    _train_lora_loop,
    build_negative_refusal_pairs,
    build_positive_pairs,
    build_replay_pairs,
    collect_adapter_key_metadata,
    collect_key_covariance,
    compute_adapter_splice_features,
    compute_memit_targets,
    compute_nullspace_projector,
    compute_tau_c_pareto_sweep,
    evaluate_adapter_with_ccbg_gate,
    fit_adapter_axis2_and_platt,
    fit_alphaedit_delta,
    fit_memit_delta,
    select_best_editing_hp,
    select_lora_lambda_kl_on_cal,
    train_lora_all_kl,
    train_lora_refusal_sft,
)
from .baselines_rag import (
    BM25Index,
    DenseHiddenRetriever,
    FactDocument,
    RAGCounterfactualGate,
    _bm25_tokenize,
    _strip_qa_wrapper,
    compute_rag_counterfactual_features,
    fit_rag_counterfactual_gate,
    format_rag_closed_world_prompt,
    format_rag_context_prompt,
    format_rag_full_context_prompt,
    select_rag_top_k_on_cal,
)
from .benchmarks import evaluate_mcq
from .splice import _make_logreg

__all__ = [
    # baselines_common
    "REFUSAL_TEXT",
    "TARGET_PROJ_NAMES",
    "_TOKEN_RE",
    "_batched_value_masked_ce_sum",
    "_forward_logits",
    "_forward_logits_tail",
    "_greedy_decode",
    "_pad_id",
    "_resolve_submodule",
    "_safe_auroc",
    "_tok_ids",
    "_value_masked_ce",
    "compute_ece",
    "is_refusal_text",
    # baselines_adapters
    "CartridgeAdapterHandle",
    "MatrixDeltaAdapter",
    "PurePyTorchLoRA",
    "ReversibleAdapterHandle",
    "_apply_hook_deltas_ctx",
    "_collect_layer_keys_and_outputs",
    "_fact_subject_prompt_and_pos",
    "_projector_from_eigh",
    "_safe_eigh_cov",
    "_train_lora_loop",
    "build_negative_refusal_pairs",
    "build_positive_pairs",
    "build_replay_pairs",
    "collect_adapter_key_metadata",
    "collect_key_covariance",
    "compute_adapter_splice_features",
    "compute_memit_targets",
    "compute_nullspace_projector",
    "compute_tau_c_pareto_sweep",
    "evaluate_adapter_with_ccbg_gate",
    "fit_adapter_axis2_and_platt",
    "fit_alphaedit_delta",
    "fit_memit_delta",
    "select_best_editing_hp",
    "select_lora_lambda_kl_on_cal",
    "train_lora_all_kl",
    "train_lora_refusal_sft",
    # baselines_rag
    "BM25Index",
    "DenseHiddenRetriever",
    "FactDocument",
    "RAGCounterfactualGate",
    "_bm25_tokenize",
    "_strip_qa_wrapper",
    "compute_rag_counterfactual_features",
    "fit_rag_counterfactual_gate",
    "format_rag_closed_world_prompt",
    "format_rag_context_prompt",
    "format_rag_full_context_prompt",
    "select_rag_top_k_on_cal",
]
