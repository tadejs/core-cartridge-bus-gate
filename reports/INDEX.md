# Reports Index

Canonical mapping from each experiment (`exp01`–`exp24`, `redteam`, `screen`) to its report / JSON path(s). Archived historical, intermediate, and superseded files live in [`reports/archive/`](archive/).

| Experiment | Canonical Path(s) | Status |
|---|---|---|
| `screen` | `reports/screen_results.json`, `reports/screen_results_extra.json` | Active |
| `exp01` | `reports/archive/exp01_baseline_and_atlas.md`, `reports/archive/exp01_atlas_{qwen25_05b,smollm2_1p7b}.json` | Archived |
| `exp02` | `reports/archive/exp02_formalisms_comparison.md`, `reports/archive/exp02_formalisms_{qwen25_05b,smollm2_1p7b}.json` | Archived |
| `exp03` | `reports/archive/exp03_core_isolation_and_transplant.md`, `reports/archive/exp03_transplant_{qwen25_05b,smollm2_1p7b}.json`, `reports/archive/exp03b_transplant_fix_qwen25_05b.json`, `reports/archive/exp03c_cot_bridge_qwen25_05b.json`, `reports/archive/exp03d_clean_transplant_qwen25_05b.json` | Archived |
| `exp04` | `reports/archive/exp04_cross_model_validation.md` | Archived |
| `exp05` | `reports/archive/exp05_ontology_das_{qwen25_05b,qwen25_05b_L18,smollm2_1p7b}.json` | Archived |
| `exp06` (v1) | `reports/archive/exp06_circuit_library_{qwen25_05b,qwen25_05b_iter1,smollm2_1p7b}.json` | Archived (superseded by `exp06_v2`) |
| `exp06_v2` | `reports/exp06_v2_circuit_library_{llama31_8b,llama32_1b,qwen25_05b,smollm2_1p7b}.json` | Active (canonical) |
| `exp07` (v1) | `reports/exp07_spliced_uncertainty_{qwen25_05b,smollm2_1p7b}.json` (kept for `tests/test_site_integrity.py`); iterations in `reports/archive/exp07_spliced_uncertainty_qwen25_05b_iter{1,2,3}.json` | Legacy (superseded by `exp07_v2`) |
| `exp07_v2` | `reports/exp07_v2_{llama31_8b,llama32_1b,qwen25_05b,qwen25_1p5b,qwen25_3b,smollm2_1p7b}.json` | Active (canonical) |
| `exp08` | `reports/exp08_micro_jev_{llama31_8b,qwen25_05b,smollm2_1p7b}.json` | Active |
| `exp09` | `reports/exp09_qwen4_3b_reasoning_core.json` | Active |
| `exp10` (v1) | `reports/archive/exp10_cartridge_capacity_{llama32_1b,qwen25_05b}.json` | Archived (superseded by `exp10_v2`) |
| `exp10_v2` | `reports/exp10_v2_cartridge_capacity_{llama32_1b,qwen25_05b}.json` | Active (canonical) |
| `exp11` | `reports/exp11_lora_baseline_{llama32_1b,qwen25_05b,smollm2_1p7b}.json` | Active |
| `exp12` | `reports/exp12_eliminate_cot_bus_{llama31_8b,llama32_1b,qwen25_05b,qwen25_1p5b,qwen25_3b,smollm2_1p7b}.json` | Active |
| `exp13` | `reports/exp13_single_pass_cac_firewall_{llama31_8b,llama32_1b,qwen25_05b,qwen25_1p5b,qwen25_3b,smollm2_1p7b}.json` | Active |
| `exp14` | `reports/exp14_relation_gated_cartridge_{llama31_8b,llama32_1b,qwen25_05b,qwen25_1p5b,qwen25_3b,smollm2_1p7b}.json` | Active |
| `exp15` | `reports/exp15_mlp_key_scaling_qwen25_05b.json`, `reports/exp15_transparent_abstention_{llama31_8b,llama32_1b,qwen25_05b,qwen25_1p5b,qwen25_3b,smollm2_1p7b}.json` | Active |
| `exp16` | `reports/exp16_decoupled_baselines_{llama32_1b,qwen25_05b,smollm2_1p7b}.json`, `reports/exp16_rag_scaling_{llama32_1b,qwen25_05b,smollm2_1p7b}.json` | Active |
| `exp17` | `reports/exp17_wikidata_compression_summary.md`, `reports/exp17_neon_review.md`, `reports/exp17_wikidata_{llama32_1b,qwen25_05b,qwen25_1p5b,qwen25_3b,smollm2_1p7b}.json` | Active |
| `exp17b` | `reports/exp17b_comparison_summary.md`, `reports/exp17b_neon_review.md`, `reports/exp17b_baselines_{llama32_1b,qwen25_05b,qwen25_1p5b}.json`, `reports/exp17b_fixed_bus_1pass.json`, `reports/exp17b_llama32_1b_cf.json` | Active |
| `exp17c` | `reports/exp17c_summary.md`, `reports/exp17c_neon_review.md`, `reports/exp17c_fair_{llama32_1b,qwen25_05b,qwen25_1p5b}.json` | Active |
| `exp18` | `reports/exp18_handoff.md`, `reports/exp18_counterfact_qwen25_05b.json`, `reports/exp18_mquake_qwen25_05b.json` | Active |
| `exp20` | `reports/exp20_capacity_ceiling_n3k_lr_rank_qwen25_05b.json`, `reports/exp20_capacity_ceiling_n16k_ep20_qwen25_05b.json`, `reports/exp20_capacity_ceiling_width_scale_qwen25_1p5b.json` | Active |
| `exp21` | `reports/exp21_phase1_atlas_summary.md`, `reports/exp21_handoff.md`, `reports/exp21_phase1_atlas_{llama_3p2_1b_instruct,qwen2p5_0p5b_instruct,qwen2p5_1p5b_instruct,qwen2p5_3b_instruct,smollm2_1p7b_instruct}.json` | Active |
| `exp22` | `reports/exp22_4frame_{qwen05b,qwen05b_bonus,qwen15b,sharding}.json`, `reports/exp22_phase1_{qwen05b,diag_qwen05b}.json`; smoke run in `reports/archive/exp22_smoke_qwen05b.json` | Active |
| `exp24` | `docs/16_lab_report_10_cross_model_transfer.md`, `reports/exp24_hybrid_{qwen05b_to_15b,qwen05b_to_3b,qwen15b_to_llama32_1b,qwen15b_to_smollm2_1p7b}_s*.json`, `reports/exp24_phase0_qwen05b_late_mid_s7_cpu_v2.json`, `reports/figures/exp24_cross_model_transfer.png` | Active |
| `exp27` | `reports/exp27_base_instruct_grafting_report.md`, `reports/exp27_graft_summary.json`, `reports/exp27_graft_{qwen05b_s7,qwen05b_s42,qwen05b_s101,qwen05b_lm_s7,qwen15b_s7}.json` | Closed (5/7 complete) |
| `redteam` | `reports/redteam_falsification_{qwen25_05b,smollm2_1p7b}.json` | Active |
| Early summary | `reports/archive/FINAL_REPORT.md` | Archived (pre-exp17) |

## Subdirectories
- `reports/artifacts/` — Saved circuit library / atlas artifacts (`exp06_*`, `exp06_v2_*`).
- `reports/figures/` — Generated PNG figures.
- `reports/gcp_runs/` — Outputs pulled from remote GCP runs.
- `reports/archive/` — Historical, iterative, smoke, and superseded reports.
