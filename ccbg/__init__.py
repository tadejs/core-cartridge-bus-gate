"""Core–Cartridge–Bus–Gate (CCBG) research, interpretability & splicing toolkit.

Exports are loaded lazily (PEP 562) so lightweight subcommands such as
`python -m ccbg gcp ...` do not import PyTorch or Transformers.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MAP: dict[str, str] = {
    # benchmarks
    "AtomicFact": "ccbg.benchmarks",
    "MCQItem": "ccbg.benchmarks",
    "audit_zero_overlap": "ccbg.benchmarks",
    "build_all_benchmarks": "ccbg.benchmarks",
    "wrap_ctx_qa": "ccbg.benchmarks",
    "wrap_qa": "ccbg.benchmarks",
    # bus_controller
    "BusReadResult": "ccbg.bus_controller",
    "ClauseAbstentionSteerer": "ccbg.bus_controller",
    "ExtractedSubquery": "ccbg.bus_controller",
    "LocalMidBandEgress": "ccbg.bus_controller",
    "PreBandIngressGate": "ccbg.bus_controller",
    "TransparentTurnResult": "ccbg.bus_controller",
    "extract_local_egress_features": "ccbg.bus_controller",
    "extract_memory_reads": "ccbg.bus_controller",
    "fit_abstention_steering_vector": "ccbg.bus_controller",
    "fit_local_midband_egress": "ccbg.bus_controller",
    "fit_preband_ingress_gate": "ccbg.bus_controller",
    "format_bus_context_block": "ccbg.bus_controller",
    "run_transparent_turn": "ccbg.bus_controller",
    "trace_per_token_ingress": "ccbg.bus_controller",
    # causal_controls
    "compute_common_mode_alignment": "ccbg.causal_controls",
    "compute_next_token_kl": "ccbg.causal_controls",
    "evaluate_cartridge_orthogonal_control": "ccbg.causal_controls",
    "evaluate_multilayer_steering_control": "ccbg.causal_controls",
    "make_matched_norm_orthogonal_delta": "ccbg.causal_controls",
    "matched_norm_orthogonal_control": "ccbg.causal_controls",
    "sample_orthogonal_subspaces": "ccbg.causal_controls",
    # cli
    "compile_facts_db": "ccbg.cli",
    "load_cartridge": "ccbg.cli",
    "load_facts_file": "ccbg.cli",
    "run_atlas": "ccbg.cli",
    "run_diagnose": "ccbg.cli",
    "run_query": "ccbg.cli",
    "run_swap": "ccbg.cli",
    "save_cartridge": "ccbg.cli",
    # env
    "HF_HOME": "ccbg.env",
    "configure_cpu_env": "ccbg.env",
    "get_model_device": "ccbg.env",
    "get_model_dims": "ccbg.env",
    "get_transformer_layers": "ccbg.env",
    "load_model_and_tokenizer": "ccbg.env",
    # library
    "CircuitLibrary": "ccbg.library",
    "ForwardOnlyModelWrapper": "ccbg.library",
    "ModelAtlas": "ccbg.library",
    "attribute_prompt_circuits": "ccbg.library",
    "build_circuit_library": "ccbg.library",
    "build_model_atlas": "ccbg.library",
    "diagnose_model_lesion": "ccbg.library",
    # ood_silence
    "OODBaseCache": "ccbg.ood_silence",
    "OODSilenceConfig": "ccbg.ood_silence",
    "audit_ood_silence_zero_overlap": "ccbg.ood_silence",
    "build_ood_silence_prompts": "ccbg.ood_silence",
    "compute_footprint_accounting": "ccbg.ood_silence",
    "compute_ood_kl_loss": "ccbg.ood_silence",
    "compute_ood_silence_loss": "ccbg.ood_silence",
    "extract_composed_rel_write": "ccbg.ood_silence",
    "match_ood_silence_distribution": "ccbg.ood_silence",
    "ood_ramp_multiplier": "ccbg.ood_silence",
    "precompute_ood_base_cache": "ccbg.ood_silence",
    # operators
    "DEFAULT_CARTRIDGE_ARCH": "ccbg.operators",
    "DBCartridge": "ccbg.operators",
    "MLP_ARCH_PROJS": "ccbg.operators",
    "build_value_masked_kl_mlp_db": "ccbg.operators",
    "carve_core": "ccbg.operators",
    "restore_mlp_down_weights": "ccbg.operators",
    "restore_mlp_weights": "ccbg.operators",
    "snapshot_mlp_down_weights": "ccbg.operators",
    "snapshot_mlp_weights": "ccbg.operators",
    "transplant_db": "ccbg.operators",
    # splice
    "Axis1Gate": "ccbg.splice",
    "Axis2Gate": "ccbg.splice",
    "PlattCalibrator": "ccbg.splice",
    "SplicedModel": "ccbg.splice",
    "build_spliced_model": "ccbg.splice",
    "fit_axis1_gate": "ccbg.splice",
    "parse_compositional_prompt": "ccbg.splice",
    "query_with_uncertainty": "ccbg.splice",
}

__all__ = sorted(_EXPORT_MAP)


def __getattr__(name: str) -> Any:
    mod_name = _EXPORT_MAP.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val
