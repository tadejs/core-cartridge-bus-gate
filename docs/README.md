# Reasoning Core + Facts DB — Documentation & Lab Reports Index (Core–Cartridge–Bus / CCB Theory v3)

This directory contains the terminology glossary, literature synthesis, **Carbon-audited Unified Core–Cartridge–Bus (CCB) Theory (v3)** specification, and all experimental lab reports validated across independent pretrained model families *(earlier v1/v2 lab notes used the working name Backbone–Library–Bus (BLB) before red-teaming downgraded Fine-9 MLP "Library" books to a diagnostic Circuit Atlas over macro hybrid regimes and dense superposition)*:
- **`Qwen/Qwen2.5-0.5B-Instruct`** (`494M`, GQA `14/2`, `L=24, d=896, d_ff=4864`, vocab `152K`)
- **`HuggingFaceTB/SmolLM2-1.7B-Instruct`** (`1.71B`, MHA `32/32`, `L=24, d=2048, d_ff=8192`, vocab `49K`)
- *(3rd independent family `Llama-3.2-1B-Instruct` replication tracked under `t7-third-family-scale`)*

---

## Reading Order

| # | Document | Focus |
|---|---|---|
| `00` | [00_glossary_and_terminology.md](file:///home/tadej/workspace/reasoning-core/docs/00_glossary_and_terminology.md) | **CCB v3 Glossary:** Core ($\mathcal{B}$) & Diagnostic Circuit Atlas over Hybrid Macro-Regimes (retracting Fine-9 MLP-only "Library" modularity), Late-Readout-Damped Core ($M_{\text{core}}$) + Gate 2A Provenance Firewall, Pullback / L2 / Loudness / AttrPatch, Channel Carving (& ridge-refit bound), Cartridges, Zero-Oracle `CoT-BUS`, Format-Invariant Two-Axis Firewall, Spatial Gain-Drop Localizer, Micro-Jev, and DAS. |
| `01` | [01_literature_and_theory.md](file:///home/tadej/workspace/reasoning-core/docs/01_literature_and_theory.md) | Literature synthesis (`Cale_Experimentation`, `@shonuudle`, ROME/MEMIT, DAS, Hydra effect, knowledge-editing reasoning gap) and Formalisms $H_0, F_1$–$F_6$ + removal-based circuit definition. |
| `02` | [02_lab_report_01_atlas.md](file:///home/tadej/workspace/reasoning-core/docs/02_lab_report_01_atlas.md) | **Lab Report 01 (`exp01`):** Activation Atlas, late-layer phase transition (`erank_mlp`, frequency-matched firing entropy), conflict gate (`AUROC = 1.000`), and Attention Purity Law. |
| `03` | [03_lab_report_02_formalisms.md](file:///home/tadej/workspace/reasoning-core/docs/03_lab_report_02_formalisms.md) | **Lab Report 02 (`exp02`):** Falsifying Null $H_0$, validating $F_2$ contrastive channel carving, $F_3$ orthogonal subspace erasure, and $F_5$ removal-signature circuits. |
| `04` | [04_lab_report_03_transplant_and_das.md](file:///home/tadej/workspace/reasoning-core/docs/04_lab_report_03_transplant_and_das.md) | **Lab Report 03 (`exp03` & `exp05`):** Core isolation + synthetic DB transplant (MEMIT vs value-masked KL-anchored cartridge), Knowledge Editing Reasoning Gap + `CoT-BUS`, epistemic sensor + mode steering, and $F_6$ DAS ontology homomorphism (`IIAcc = 1.000`). |
| `05` | [05_lab_report_04_cross_model.md](file:///home/tadej/workspace/reasoning-core/docs/05_lab_report_04_cross_model.md) | **Lab Report 04 (`exp04`):** Cross-pretrain replication (`21/21` metrics) on `SmolLM2-1.7B-Instruct`. |
| `06` | [06_unified_theory_and_operators.md](file:///home/tadej/workspace/reasoning-core/docs/06_unified_theory_and_operators.md) | **Unified CCB Theory (v3):** Carbon-audited formalism incorporating all 4 red-team falsification findings (Diagnostic Circuit Atlas over Hybrid Macro-Regimes, Late-Readout-Damped Core + Gate 2A Firewall, Format-Invariant Axis-1 `q_DB`, Zero-Oracle `CoT-BUS`, Global 6-Pool Selective ECE, and `exp08` Micro-Jev extreme-sparsity boundary). |
| `07` | [07_lab_report_05_circuit_library_and_atlas.md](file:///home/tadej/workspace/reasoning-core/docs/07_lab_report_05_circuit_library_and_atlas.md) | **Lab Report 05 (Battery A — `exp06` → `exp06_v2`):** Honest retraction of Fine-9 MLP-only modularity (3-seed Random Matched Filter matches `A^act` at `0.954–0.957`), while validating `Attr+Attn` Causal Knockout KL vs Random (`AUROC = 0.821 / 0.988`), scale-dependent Macro-5 DDI (`0.287 → 0.649`), non-tautological Healthy Null (`0.000` FA, zero `EVAL` oracle), and 24-case Forward-Only Spatial Gain-Drop Localization (`IoU = 0.990 / 0.928` vs `0.119 / 0.162` residual drift). |
| `08` | [08_lab_report_06_spliced_db_and_uncertainty.md](file:///home/tadej/workspace/reasoning-core/docs/08_lab_report_06_spliced_db_and_uncertainty.md) | **Lab Report 06 (Battery B — `exp07` → `exp07_v2`):** Strict 3-way template split (`48` unseen queries) across **all 6 adversarial pools + `OLD_WORLD_COMPLETION`**: Format-Swap **FIXED** (`1.000` on `AdvWh` & `AdvYN`, `AUROC = 1.000`), Known-Entity/Unstored-Relation **FIXED** (`1.000` abstention), `OLD_WORLD_COMPLETION` **1.000** abstention, Global Selective ECE `0.113 / 0.073` (`1/124` false answers), Zero-Oracle `CoT-BUS` (`parsed = 1.000`, `FLIP = 0.667 / 0.750`), unified step-matched Partial-DB Toggle (`BidirFlip = 0.854`, real `scale=0.0` bare), and honest `M_base+DB` vs `M_core+DB` scale analysis (`0.896 vs 0.438` on `0.5B`; `0.646 vs 0.646` on `1.7B`). |
| — | [social/LAUNCH_THREADS.md](file:///home/tadej/workspace/reasoning-core/docs/social/LAUNCH_THREADS.md) | Technically accurate, non-hype **Core–Cartridge–Bus (CCB)** launch kit for X/Twitter, Hacker News, LessWrong/Alignment Forum, and LinkedIn paired with 300-DPI editorial figures. |
| — | [SWARM_MULTIMACHINE.md](file:///home/tadej/workspace/reasoning-core/docs/SWARM_MULTIMACHINE.md) | Multi-machine swarm worker bootstrap & direct SSH push workflow (`ropot-1`). |

---

## Practical Tooling, Examples, Colab Offloading & Web Explainer
- **Operator Library & CLI:** [rcore/](file:///home/tadej/workspace/reasoning-core/rcore/) (`env.py`, `hooks.py`, `benchmarks.py`, `atlas.py`, `operators.py`, `library.py`, `splice.py`, `micro_jev.py`, `cli.py`)
- **Runnable Toy Examples (`--toy` instant CPU or `--model <hf>`):** [examples/](file:///home/tadej/workspace/reasoning-core/examples/) (`01_toy_synthetic_db_hotswap.py`, `02_toy_uncertainty_abstention.py`, `03_toy_cot_bus_multihop.py`, `04_toy_circuit_atlas_and_lesion.py`)
- **Static Web Explainer:** [site/](file:///home/tadej/workspace/reasoning-core/site/) (`index.html`, `styles.css`, `app.js`, `data/metrics.json`, `assets/figures/`)
- **Colab GPU Runner:** [colab/](file:///home/tadej/workspace/reasoning-core/colab/) (`run_reasoning_core_colab.ipynb`, `README.md`) & [scripts/colab_sync.py](file:///home/tadej/workspace/reasoning-core/scripts/colab_sync.py)
- **Tests:** [tests/](file:///home/tadej/workspace/reasoning-core/tests/) (`41/41` CPU unit & integrity tests passing)
- **Scripts:** [scripts/](file:///home/tadej/workspace/reasoning-core/scripts/) (`run_exp01`–`run_exp08`, `run_exp06_v2`, `run_exp07_v2`, `run_redteam_falsification.py`, `demo_operators.py`, `colab_sync.py`)
- **Raw JSON & Figures:** [reports/](file:///home/tadej/workspace/reasoning-core/reports/) (`exp01`–`exp08`, `exp06_v2`, `exp07_v2`, `redteam_falsification_*`) and [reports/figures/](file:///home/tadej/workspace/reasoning-core/reports/figures/)
