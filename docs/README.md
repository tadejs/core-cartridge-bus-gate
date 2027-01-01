# Reasoning Core / CCBG — Documentation Index

This directory holds the theory, glossary, lab reports, and active research specs for **Core–Cartridge–Bus–Gate (CCBG)** — validated across `Qwen/Qwen2.5-{0.5B,1.5B,3B}-Instruct`, `unsloth/Llama-3.2-1B-Instruct`, and `HuggingFaceTB/SmolLM2-1.7B-Instruct`.

## Start Here
- **[AGENTS.md](../AGENTS.md)** — Agent/contributor quickstart, `ccbg/` module map, canonical recipe, GPU/ROCm rules.
- **[STATUS.md](STATUS.md)** — Live handoff state, current audited claims, open threads, and auto-generated repo status (`python3 -m ccbg status`).
- **[ARCHITECTURAL_DECISIONS.md](ARCHITECTURAL_DECISIONS.md)** — Accepted ADRs (Tier-0/Tier-1 provenance split, prose-calibrated `g_rel`, `skip_pos0=True`).
- **[../reports/exp21_handoff.md](../reports/exp21_handoff.md)** — `exp21` decoupled causal tap depths handoff & Phase 2/3 runbook.
- **[../reports/exp21_phase1_atlas_summary.md](../reports/exp21_phase1_atlas_summary.md)** — Completed 5-model `exp21` Phase 1 mechanistic atlas summary.
- **[../reports/exp18_handoff.md](../reports/exp18_handoff.md)** — `exp18` CounterFact/MQuAKE v2 results & handoff (`Qwen2.5-0.5B`, pos-0 sink fix).
- **[../reports/exp17c_summary.md](../reports/exp17c_summary.md)** — Completed `exp17c` synthesis (gated `Old Ret`, MEMIT v2, hybrid/dense RAG).
- **[../reports/INDEX.md](../reports/INDEX.md)** — Reports index (live & archived experiment reports).

## Core Package & Tooling
- **Library & CLI:** [`ccbg/`](../ccbg/) (`python3 -m ccbg` — `operators.py`, `bus_controller.py`, `tap_gate.py`, `ood_silence.py`, `alignment.py`, `sidecar.py`, `recipes.py`, `sharding.py`, `baselines.py`, `splice.py`, `atlas.py`, `library.py`, `decomposer.py`, `benchmarks.py`, `realworld_benchmarks.py`, `micro_jev.py`, `hooks.py`, `env.py`, `gcp.py`, `cli.py`).
- **Examples:** [`examples/`](../examples/) (`--toy` instant CPU or `--model <hf>`).
- **Tests:** [`tests/`](../tests/) (run with `PYTHONPATH=. pytest`).
- **Scripts:** [`scripts/`](../scripts/).
- **Raw JSON & Figures:** [`reports/`](../reports/) and [`reports/figures/`](../reports/figures/).

## Reading Order (Live Docs)

| # | Document | Focus |
|---|---|---|
| `00` | [00_glossary_and_terminology.md](00_glossary_and_terminology.md) | CCBG terminology glossary and provenance notes. |
| `01` | [01_literature_and_theory.md](01_literature_and_theory.md) | Literature synthesis and Formalisms `H_0`, `F_1`–`F_6`. |
| `02` | [02_lab_report_01_atlas.md](02_lab_report_01_atlas.md) | Lab Report 01 (`exp01`): Activation Atlas and late-layer phase transition. |
| `03` | [03_lab_report_02_formalisms.md](03_lab_report_02_formalisms.md) | Lab Report 02 (`exp02`): Contrastive carving, orthogonal erasure, removal signatures. |
| `04` | [04_lab_report_03_transplant_and_das.md](04_lab_report_03_transplant_and_das.md) | Lab Report 03 (`exp03`/`exp05`): Core isolation, DB transplant, `CoT-BUS`, DAS. |
| `05` | [05_lab_report_04_cross_model.md](05_lab_report_04_cross_model.md) | Lab Report 04 (`exp04`): Cross-pretrain replication on `SmolLM2-1.7B-Instruct`. |
| `06` | [06_unified_theory_and_operators.md](06_unified_theory_and_operators.md) | Unified CCB Theory (v3) specification. |
| `07` | [07_lab_report_05_circuit_library_and_atlas.md](07_lab_report_05_circuit_library_and_atlas.md) | Lab Report 05 (`exp06` → `exp06_v2`): Battery A circuit atlas and lesion localization. |
| `08` | [08_lab_report_06_spliced_db_and_uncertainty.md](08_lab_report_06_spliced_db_and_uncertainty.md) | Lab Report 06 (`exp07` → `exp07_v2`): Battery B spliced DB, 6-pool abstention, `CoT-BUS`. |
| `09` | [09_API_DESIGN.md](09_API_DESIGN.md) | High-level Python facade API design spec. |
| `10` | [10_EXPERIMENT_PROOF_GUIDE.md](10_EXPERIMENT_PROOF_GUIDE.md) | Experiment proof & verification guide. |
| `11` | [11_LITERATURE_SURVEY_2026H2.md](11_LITERATURE_SURVEY_2026H2.md) | 2026 H2 literature survey. |
| `12` | [12_FUTURE_RESEARCH_DIRECTIONS.md](12_FUTURE_RESEARCH_DIRECTIONS.md) | CCBG roadmap (Tracks 1–8, incl. decoupled tap depths §6). |
| `13` | [13_lab_report_07_transparent_abstention_bus.md](13_lab_report_07_transparent_abstention_bus.md) | Lab Report 07 (`exp15`): 1-Pass Gate + Non-Terminating Scoped Memory-Bus (6 models). |
| `14` | [14_lab_report_08_decoupled_baselines.md](14_lab_report_08_decoupled_baselines.md) | Lab Report 08 (`exp16`): Decoupled baselines (`LoRA+Gate`, `MEMIT`, `AlphaEdit`, `RAG`). |
| `15` | [15_lab_report_09_decoupled_causal_tap_depths.md](15_lab_report_09_decoupled_causal_tap_depths.md) | Lab Report 09 (`exp21`): Decoupled causal tap depths (`l_key < l_rel <= min(L_write)`). |
| `16` | [16_exp25_profiling_and_transfer_handover.md](16_exp25_profiling_and_transfer_handover.md) | `exp25` reusable Phase 1 profiling protocol & Q4 2026 transfer handover spec. |
| `16b` | [16_lab_report_10_cross_model_transfer.md](16_lab_report_10_cross_model_transfer.md) | Lab Report 10 (`exp24` v2.1): Cross-model & cross-tokenizer transfer sweep (`9/9` runs). |
| `17` | [17_lab_report_10_exp25_transfer_validation.md](17_lab_report_10_exp25_transfer_validation.md) | Lab Report 10 (`exp25`): Transfer validation on `microsoft/Aion-1.0-Instruct-2.3B` (hybrid sliding/full). |
| `18` | [18_gauge_covariant_causal_susceptibility_research_program.md](18_gauge_covariant_causal_susceptibility_research_program.md) | **Draft Research Program (GCST):** Physical theory of Transformer tap response, profiling invariants, and PhD-scale universal transferability plan. |
| — | [exp22_ood_silence_design.md](exp22_ood_silence_design.md) | `exp22` OOD-silence / index-free provenance design. |
| — | [exp22_experiment_suite_design.md](exp22_experiment_suite_design.md) | `exp22` 4-frame experiment suite design. |
| — | [exp22_carbon_methodology_redteam.md](exp22_carbon_methodology_redteam.md) | `exp22` Carbon methodology red-team review. |
| — | [exp24_cross_model_transfer_design.md](exp24_cross_model_transfer_design.md) | `exp24` cross-model cartridge & gate transfer design spec. |
| — | [exp27_base_instruct_grafting_design.md](exp27_base_instruct_grafting_design.md) | `exp27` Base→Instruct cartridge grafting & wrapper-replay subtraction design spec (closeout report: [exp27_base_instruct_grafting_report.md](../reports/exp27_base_instruct_grafting_report.md)). |
| — | [SWARM_MULTIMACHINE.md](SWARM_MULTIMACHINE.md) | Multi-machine swarm bootstrap & SSH push workflow. |

## Track Handovers (Ready to Execute)

| Provisional ID | Document | Track / Focus |
|---|---|---|
| `exp28` | [exp28_cross_model_transfer_v3_and_lego_handover.md](exp28_cross_model_transfer_v3_and_lego_handover.md) | Track 5: v3 transfer (post-RMSNorm, `e_shared`, `.ccbg` bundle) & cross-model Lego backplane. |
| `exp29` | [exp29_precision_portable_quantized_cores_handover.md](exp29_precision_portable_quantized_cores_handover.md) | Track 8: FP16 cartridge + Gate zero-shot on `W4A16`/`W3A16`/GSQ-mixed quantized Cores. |
| `exp30` | [exp30_orthogonal_attn_mlp_composition_handover.md](exp30_orthogonal_attn_mlp_composition_handover.md) | Track 7: Orthogonal `Δ_Attn ⊥ Δ_MLP` composition & causal Gate invariance. |
| `exp31` | [exp31_capacity_ceiling_sharded_scale_handover.md](exp31_capacity_ceiling_sharded_scale_handover.md) | Track 3: `exp20` synthesis & dense vs. `simhash` sharded scaling at `N=3K–16K`. |

*Frozen / ignored trees (see `.ignore` / `.geminiignore`): `site/`, `paper/`, `docs/social/`, `colab/`, `notebooks/`, `reports/archive/`, `docs/archive/`, `scripts/archive/`.*
