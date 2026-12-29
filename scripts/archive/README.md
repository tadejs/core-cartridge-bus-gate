# Archived Scripts

Superseded experiment and diagnostic scripts moved here via `git mv` so `scripts/` reflects active entrypoints.

| Script | Why Archived | Superseded By |
|---|---|---|
| `run_exp03_transplant.py` | Early v1 transplant experiment | `scripts/run_exp03d_clean_transplant.py` |
| `run_exp03c_cot_bridge.py` | Intermediate CoT-bridge transplant iteration | `scripts/run_exp03d_clean_transplant.py` |
| `run_exp04_validate_model2.py` | One-off exp04 comparison plotter | `scripts/run_exp04_smollm2_suite.py` |
| `run_exp06_circuit_library_atlas.py` | v1 Battery A circuit library runner | `scripts/run_exp06_v2_circuit_library_atlas.py` |
| `run_exp07_spliced_db_uncertainty.py` | v1 Battery B spliced-DB uncertainty runner | `scripts/run_exp07_v2_spliced_db_uncertainty.py` |
| `diag_g_rel_v5_causal_fix.py` | Intermediate `g_rel` ingress diagnostic (v5) | `scripts/diag_g_rel_v8_fluent_causal.py` |
| `diag_g_rel_v6_whitened_preband.py` | Intermediate `g_rel` ingress diagnostic (v6) | `scripts/diag_g_rel_v8_fluent_causal.py` |
| `diag_g_rel_v7_slda_crossmodel.py` | Intermediate `g_rel` ingress diagnostic (v7) | `scripts/diag_g_rel_v8_fluent_causal.py` |

Note: `scripts/run_exp03b_transplant_fix.py` was **not** archived because `build_value_masked_kl_mlp_db` is still imported from it by `scripts/demo_operators.py`, `scripts/run_exp03d_clean_transplant.py`, and `scripts/run_exp04_smollm2_suite.py`.
