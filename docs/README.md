# Reasoning Core + Facts DB — Documentation & Lab Reports Index

This directory contains the complete terminology glossary, literature synthesis, unified **Backbone–Library–Bus (BLB) Theory (v2)** specification, and all six experimental lab reports validated across two independent pretrained model families:
- **`Qwen/Qwen2.5-0.5B-Instruct`** (`494M`, GQA `14/2`, `L=24, d=896, d_ff=4864`, vocab `152K`)
- **`HuggingFaceTB/SmolLM2-1.7B-Instruct`** (`1.71B`, MHA `32/32`, `L=24, d=2048, d_ff=8192`, vocab `49K`)

---

## Reading Order

| # | Document | Focus |
|---|---|---|
| `00` | [00_glossary_and_terminology.md](file:///home/tadej/workspace/reasoning-core/docs/00_glossary_and_terminology.md) | Core terminology: **Pullback / L2 / Loudness**, **Channel Carving** (& ridge-refit sample bound), **Cartridges**, **Backbone** (vs dense superposition), **Removal-Signature Circuits**, **CoT-BUS**, **Two-Axis Uncertainty**, Mode Steering, and DAS. |
| `01` | [01_literature_and_theory.md](file:///home/tadej/workspace/reasoning-core/docs/01_literature_and_theory.md) | Literature synthesis (`Cale_Experimentation`, `@shonuudle`, ROME/MEMIT, DAS, Hydra effect, knowledge-editing reasoning gap) and Formalisms $H_0, F_1$–$F_6$ + removal-based circuit definition. |
| `02` | [02_lab_report_01_atlas.md](file:///home/tadej/workspace/reasoning-core/docs/02_lab_report_01_atlas.md) | **Lab Report 01 (`exp01`):** Activation Atlas, late-layer phase transition (`erank_mlp`, frequency-matched firing entropy), conflict gate (`AUROC = 1.000`), and Attention Purity Law. |
| `03` | [03_lab_report_02_formalisms.md](file:///home/tadej/workspace/reasoning-core/docs/03_lab_report_02_formalisms.md) | **Lab Report 02 (`exp02`):** Falsifying Null $H_0$, validating $F_2$ contrastive channel carving, $F_3$ orthogonal subspace erasure, and $F_5$ removal-signature circuits. |
| `04` | [04_lab_report_03_transplant_and_das.md](file:///home/tadej/workspace/reasoning-core/docs/04_lab_report_03_transplant_and_das.md) | **Lab Report 03 (`exp03` & `exp05`):** Core isolation + synthetic DB transplant (MEMIT vs value-masked KL-anchored cartridge), Knowledge Editing Reasoning Gap + `CoT-BUS`, epistemic sensor + mode steering, and $F_6$ DAS ontology homomorphism (`IIAcc = 1.000`). |
| `05` | [05_lab_report_04_cross_model.md](file:///home/tadej/workspace/reasoning-core/docs/05_lab_report_04_cross_model.md) | **Lab Report 04 (`exp04`):** Cross-pretrain replication (`21/21` metrics) on `SmolLM2-1.7B-Instruct`. |
| `06` | [06_unified_theory_and_operators.md](file:///home/tadej/workspace/reasoning-core/docs/06_unified_theory_and_operators.md) | **Unified BLB Theory (v2):** Carbon-refined unified formalism combining working operators (`discover_atlas_and_library`, `carve_core`, `build_value_masked_kl_mlp_db`, `SplicedModel` multiplicative Two-Axis Uncertainty Gate) and experimental protocols for Batteries A & B. |
| `07` | [07_lab_report_05_circuit_library_and_atlas.md](file:///home/tadej/workspace/reasoning-core/docs/07_lab_report_05_circuit_library_and_atlas.md) | **Lab Report 05 (Battery A — `exp06`):** `CircuitLibrary` & `ModelAtlas` across 9 QA books + `L`, zero-probe blind prompt attribution (`A^act` `0.983–0.992` Macro-5; `Causal TargetKL vs Random AUROC = 0.770 / 0.929`), forward-only blind lesion diagnosis (`0.000` false alarm, `1.000` spatial module & window IoU), plus honest analysis of `10%` MLP redundancy on functional DDI. |
| `08` | [08_lab_report_06_spliced_db_and_uncertainty.md](file:///home/tadej/workspace/reasoning-core/docs/08_lab_report_06_spliced_db_and_uncertainty.md) | **Lab Report 06 (Battery B — `exp07`):** Spliced stripped Backbone + synthetic DB cartridge + multiplicative Two-Axis Uncertainty Gate — **100% of acceptance targets passed on BOTH models** (`IN_DB` atomic `1.000`, `CoT-BUS FLIP = 1.000`, `AUROC(OOD) = 1.000`, `AUROC(OLD) = 1.000`, `ECE = 0.131 / 0.071`, `ppl× = 0.95–0.99`, Dynamic Partial-DB Toggle `BidirFlip = 0.917`, `max_restore_diff <= 4.17e-7`). |

---

## Operator Toolkit & Verification
- **Library:** [rcore/](file:///home/tadej/workspace/reasoning-core/rcore/) (`env.py`, `hooks.py`, `benchmarks.py`, `atlas.py`, `operators.py`, `library.py`, `splice.py`, `micro_jev.py`)
- **Tests:** [tests/](file:///home/tadej/workspace/reasoning-core/tests/) (`15/15` unit tests passing on both CPU `.venv` and ROCm 7.2 `.venv-rocm`)
- **Scripts:** [scripts/](file:///home/tadej/workspace/reasoning-core/scripts/) (`run_exp01`–`run_exp07`, `demo_operators.py`)
- **Raw JSON & Figures:** [reports/](file:///home/tadej/workspace/reasoning-core/reports/) and [reports/figures/](file:///home/tadej/workspace/reasoning-core/reports/figures/)
