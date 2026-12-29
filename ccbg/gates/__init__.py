"""CCBG Ingress, Key-Match, and Egress gates."""
from .egress import (
    LocalMidBandEgress,
    _calibrate_scalar_floor,
    extract_local_egress_features,
    fit_local_midband_egress,
)
from .ingress import (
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
from .keymatch import (
    KeyMatchCausalGate,
    _psi_log_rel_write,
    fit_key_match_causal_gate,
    mount_gated_cartridge_1pass,
)

__all__ = [
    "PreBandIngressGate",
    "fit_slda_preband_ingress_gate",
    "fit_preband_ingress_gate",
    "KeyMatchCausalGate",
    "fit_key_match_causal_gate",
    "mount_gated_cartridge_1pass",
    "LocalMidBandEgress",
    "extract_local_egress_features",
    "fit_local_midband_egress",
]
