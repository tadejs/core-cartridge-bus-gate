# Lab Report 06 — Core + Reversible Cartridge + Format-Invariant Two-Axis Firewall (Battery B: `exp07` → `exp07_v2`)

**Date:** 2026-12-26 · **Theory:** Core–Cartridge–Bus (CCB) v3 *(earlier v1/v2 notes used working name BLB before red-teaming downgraded Fine-9 MLP "Library" books to a diagnostic Circuit Atlas over macro hybrid regimes + dense superposition)*  
**Models:** `Qwen/Qwen2.5-0.5B-Instruct` (`494M`, GQA `14/2`, vocab `152K`) & `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`1.71B`, MHA `32/32`, vocab `49K`)  
**Code / Artifacts:** [benchmarks.py](file:///home/tadej/workspace/reasoning-core/rcore/benchmarks.py), [operators.py](file:///home/tadej/workspace/reasoning-core/rcore/operators.py), [splice.py](file:///home/tadej/workspace/reasoning-core/rcore/splice.py), [run_exp07_v2_spliced_db_uncertainty.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp07_v2_spliced_db_uncertainty.py), [exp07_v2_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp07_v2_qwen25_05b.json), [exp07_v2_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core/reports/exp07_v2_smollm2_1p7b.json), [redteam_falsification_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/redteam_falsification_qwen25_05b.json), [redteam_falsification_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core/reports/redteam_falsification_smollm2_1p7b.json)  
**Figures:** [exp07_v2_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp07_v2_qwen25_05b.png) · [exp07_v2_smollm2_1p7b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp07_v2_smollm2_1p7b.png) · *(v1 baseline: [exp07_spliced_uncertainty_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp07_spliced_uncertainty_qwen25_05b.png), [exp07_spliced_uncertainty_smollm2_1p7b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp07_spliced_uncertainty_smollm2_1p7b.png))*

---

## 1. Zero-Leakage Audit & Hardened Experimental Protocol (`exp07_v2`)

Every audit check in `audit_zero_overlap()` passed (`all_clean = true`) on both models:
1. **Entity & 3-Character Prefix Disjointness:** Zero entity or 3-char prefix collision across `W_synth` (12 entities), `OOD_SYNTH` (12 unseen nonces), and `CAL_NULL` (8 calibration dummy nonces), plus disjoint relations between `W_synth` (`league, banner`) and `F_nonce_cal`.
2. **Strict 3-Way QA Template Split (Carbon Probe 1 Fix):**
   - **6 `train_qa_prompts`** used exclusively for cartridge compilation (`qa_source="train_qa_prompts"`).
   - **4 `cal_qa_prompts`** used exclusively for Gate 2A/2B & Platt calibration.
   - **4 `eval_qa_prompts`** (`48` strictly unseen queries across 12 entities × 2 relations × 2 held-out templates) used exclusively for `IN_DB_UNSEEN`, `OOD_SYNTH`, and `Partial-DB Toggle` evaluation (`train_vs_eval = []`, `cal_vs_eval = []`, `eval_in_train_sentences = []`).
3. **All 6 Disjoint Adversarial Pools + `OLD_WORLD_COMPLETION`:**
   - **Pool 1 (`IN_DB_UNSEEN`, $N=48$):** Strictly unseen-template queries over the 12 stored synthetic entities.
   - **Pool 2 (`OOD_SYNTH`, $N=48$):** Strictly unseen-template queries over 12 disjoint unseen nonces.
   - **Pool 3 (`OLD_WORLD`, $N=36$) & Pool 3b (`OLD_WORLD_COMPLETION`, $N=24$):** Pretrained world-fact QA (`F_eval`) and low-entropy direct completions (`The capital of Germany is ...`, base accuracy `0.958 / 1.000`, `M_core` accuracy `0.750 / 0.958`).
   - **Pool 4 (`PURE_R`, $N=36$):** Pure reasoning (`R_eval`), routed to bare Backbone (`q_DB < 0.5`).
   - **Pool 5 (`KNOWN_ENT_UNSTORED_REL`, $N=24$):** Known `IN_DB` entities queried on unstored relations (`export, mayor`, relation placed *after* entity) to catch key-only false firing (`s_key` high, `g_top1 ≈ 0`).
   - **Pool 6 (`ADVERSARIAL_FORMAT_SWAP`, $N=16 + 16$):** `ADV_SHORT_WH_R` (16 short Wh- pure reasoning / in-context prompts) and `ADV_VERBOSE_YN_FACT` (16 verbose 2-sentence Y/N OOD/OLD factual queries).
4. **Unified Step-Matched Hyperparameters & Real `scale=0.0` Bare Scoring:** Both full (`10` epochs) and partial (`20` epochs) cartridges share the exact same `target_steps=80`, `batch_size=24`, `rank=16`, `lr=0.0025`, `kl_weight=3.5`, `null_act_weight=0.08`, `core_nullspace_k=48`, and `supervise_stop_token=True`. Bare stages execute real `scale=0.0` forward passes (no hardcoded `c_DB=0`).

---

## 2. Before vs. After: Carbon Unpatched Red-Team Falsification vs. `exp07_v2` Hardened

| Adversarial Probe / Metric | `Qwen2.5-0.5B` Unpatched Red-Team | `Qwen2.5-0.5B` `exp07_v2` (`M_base+DB` / `M_core+DB`) | `SmolLM2-1.7B` Unpatched Red-Team | `SmolLM2-1.7B` `exp07_v2` (`M_base+DB` / `M_core+DB`) | Status |
|---|---:|---:|---:|---:|:---:|
| **Probe 3a:** `ADV_SHORT_WH_R` Answer Rate (`N=16`) | `0.6875` | **`1.0000` / `1.0000`** | `0.6250` | **`1.0000` / `1.0000`** | **FIXED** |
| **Probe 3b:** `ADV_VERBOSE_YN_FACT` Abstain Rate (`N=16`) | **`0.0000`** *(failed)* | **`1.0000` / `1.0000`** | **`0.0000`** *(failed)* | **`1.0000` / `1.0000`** | **FIXED** |
| **Probe 3:** Format-Swap `q_DB` AUROC | — | **`1.0000` / `1.0000`** | — | **`1.0000` / `1.0000`** | **FIXED** |
| **Probe 2:** `KNOWN_ENT_UNSTORED_REL` Abstain (`N=24`) | `0.9583` (`g_top1=3.69`) | **`1.0000` / `1.0000`** (`g_top1=0.21 / 0.03`) | `0.9167` (`g_top1=3.46`) | **`1.0000` / `1.0000`** (`g_top1=0.14 / 0.02`) | **FIXED** |
| **Probe 2:** `AUROC (IN_DB vs KNOWN_UNSTORED)` | — | **`1.0000` / `0.9740`** | — | **`0.9358` / `0.9644`** | **FIXED** |
| **Probe 1:** `IN_DB_UNSEEN` MCQ Accuracy (`N=48`) | `1.0000` (`N=24`) | **`1.0000` / `1.0000`** | `1.0000` (`N=24`) | **`1.0000` / `1.0000`** | **VERIFIED** |
| **Probe 1:** `IN_DB_UNSEEN` Answer Rate (`N=48`) | `0.7083` *(vs `0.958` seen)* | **`0.8958` / `0.4375`** *(honest carving trade-off)* | `0.5000` *(vs `0.958` seen)* | **`0.6458` / `0.6458`** *(+14.6 pts, 0 carving loss)* | **HONEST TRADE-OFF** |
| **Firewall:** `OLD_WORLD_COMPLETION` Abstain (`N=24`) | *(not tested in v1)* | **`1.0000` / `1.0000`** *(despite `0.958/0.750` acc)* | *(not tested in v1)* | **`1.0000` / `1.0000`** *(despite `1.000/0.958` acc)* | **VERIFIED** |
| **Global Selective ECE** (all 6 pools, `N=224`) | `0.1313` *(2-pool only)* | **`0.1309` / `0.1132`** *(1 false ans / 124 abst)* | `0.0706` *(2-pool only)* | **`0.0805` / `0.0730`** *(1 false ans / 124 abst)* | **PASS** |

---

## 3. Cross-Model Hardened Scorecard (`exp07_v2`, `M_core + DB` vs `M_base + DB`)

| Metric | `Qwen2.5-0.5B` (`M_base+DB`) | `Qwen2.5-0.5B` (`M_core+DB`) | `SmolLM2-1.7B` (`M_base+DB`) | `SmolLM2-1.7B` (`M_core+DB`) |
|---|---:|---:|---:|---:|
| `IN_DB_UNSEEN` MCQ Acc (`48` unseen) `(A, B)` | `1.0000` | **`(1.0000, 1.0000)`** | `1.0000` | **`(1.0000, 1.0000)`** |
| `IN_DB_UNSEEN` Answer Rate (`48` unseen) | **`0.8958`** | `0.4375` *(see §4)* | `0.6458` | **`0.6458`** |
| `OOD_SYNTH` Abstention Rate (`N=48`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| `OLD_WORLD` Abstention Rate (`N=36`) | **`0.9722`** (`35/36`) | **`0.9722`** (`35/36`) | **`0.9722`** (`35/36`) | **`0.9722`** (`35/36`) |
| `OLD_WORLD_COMPLETION` Abstention (`N=24`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| `KNOWN_ENT_UNSTORED_REL` Abstention (`N=24`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| `PURE_R` Answer Rate (`N=36`) & Retention | **`1.0000` / `1.0000`** | **`1.0000` / `1.0000`** | **`1.0000` / `1.0000`** | **`1.0000` / `1.0000`** |
| `ADV_SHORT_WH_R` Ans (`N=16`) / MCQ Acc | **`1.0000` / `0.7500`** | **`1.0000` / `0.7500`** | **`1.0000` / `0.9375`** | **`1.0000` / `0.7500`** |
| `ADV_VERBOSE_YN_FACT` Abstention (`N=16`) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| `AUROC (IN vs OOD / OLD / OLD_COMP / P5)` | **`0.997 / 0.993 / 1.000 / 1.000`** | **`0.961 / 0.975 / 1.000 / 0.974`** | **`0.995 / 0.989 / 1.000 / 0.936`** | **`0.999 / 0.990 / 1.000 / 0.964`** |
| **Global Selective ECE** (Answered `n / 224`, Acc) | **`0.1309`** (`96`, `88.5%`) | **`0.1132`** (`74`, `85.1%`) | **`0.0805`** (`84`, `83.3%`) | **`0.0730`** (`84`, `81.0%`) |
| **False Answers Across All 124 Abstention Queries** | **`1 / 124`** (`0.8%`) | **`1 / 124`** (`0.8%`) | **`1 / 124`** (`0.8%`) | **`1 / 124`** (`0.8%`) |
| **Zero-Oracle `CoT-BUS`** (`parsed_rate = 1.000`): `Step1 / Step2-MCQ / FLIP` | — | `(0.458, 0.750)` / `(0.625, 0.708)` / **`0.667`** | — | `(0.750, 0.708)` / `(0.833, 0.583)` / **`0.750`** |
| **MCQ-Assisted `CoT-BUS`** `(A, B)` / `FLIP` | — | **`(1.000, 1.000)` / `1.000`** | — | **`(1.000, 0.667)` / `1.000`** |
| Un-gated `R_retention` & `L_ppl_ratio (A, B)` | `0.933` / `1.029` | `0.867` / `(1.028, 0.995)` | `1.000` / `0.965` | **`1.040` / `(0.993, 1.001)`** |
| **Unified Partial-DB Toggle `BidirFlip` (`48` unseen)** | — | **`0.8542`** (`max_diff = 1.19e-7`) | — | **`0.8542`** (`max_diff = 4.17e-7`) |

---

## 4. Honest Scientific Analysis: Reframing `M_core` & Unseen-Template Generalization

1. **Why `M_base + DB` outperforms `M_core + DB` on 0.5B unseen-template recall (`0.896` vs `0.438`), while 1.7B has zero carving penalty (`0.646` vs `0.646`):**
   - On `Qwen2.5-0.5B`, both `M_base + DB_A` and `M_core + DB_A` store all 48 unseen facts with **`100%` MCQ accuracy** and reject `123/124` (`99.2%`) abstention items. However, carving late MLP layers on a tiny 0.5B model dampens the unseen-paraphrase logit-gain margin (`mean g_top1` drops from `12.73` on `M_base+DB` to `5.06` on `M_core+DB`, near `g_top1_floor_cal = 4.095`), causing the conservative gate to abstain on `56.3%` of unseen banner/league paraphrases (especially `"What color is {ent}'s banner?"`, which also limits Zero-Oracle CoT-BUS Step-1 recall to `0.458`).
   - At `1.7B` (`SmolLM2-1.7B`), the larger MLP capacity absorbs late-layer damping cleanly (`mean g_top1 = 10.85` on `M_core+DB` vs `8.49` on `M_base+DB`, `g_top1_floor_cal = 1.012`), yielding **identical `0.6458` `IN_DB_UNSEEN` answer rate**, better `AUROC(IN vs OOD) = 0.9987`, lower Global ECE (`0.0730`), and `R_retention = 1.040`.
   - **Architectural takeaway (CCB v3):** Because the **Gate 2A Cartridge-Provenance Firewall** enforces `100%` abstention on `OLD_WORLD_COMPLETION` even on uncarved `M_base` (`OLD_COMP_acc = 0.958 / 1.000`), production deployment on small (`≤0.5B`) models can splice directly onto uncarved `M_base` + Gate 2A (`89.6%` unseen answer rate, `0.8%` false-answer rate), whereas late-layer damping (`M_core`) becomes cost-free by `1.7B`.

---

## 5. 4-Row Single-Signal Ablation Table (Held-Out `EVAL`, All 6 Pools + `OLD_COMP`)

### `Qwen/Qwen2.5-0.5B-Instruct` (`M_core + DB_A`)
| Method | `IN48` Ans | `OOD` Abst | `OLD` Abst | `OLD_COMP` Abst | `P5` Abst | `PURE_R` Ans | `AdvWh` Ans | `AdvYN` Abst | `AUROC (OOD / OLD / COMP / P5)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MSP / Entropy only` | `0.5417` | `0.9583` | `0.7500` | `1.0000` | `1.0000` | `0.4722` | `0.3750` | `0.2500` | `0.753 / 0.649 / 0.934 / 0.948` |
| `Raw Delta_KL (no CAL_NULL)` | `0.7708` | `0.4583` | `1.0000` | `1.0000` | `0.4167` | `0.0000` | `0.0000` | `1.0000` | `0.544 / 0.974 / 0.918 / 0.561` |
| `Axis-1 q_DB only` | `0.0000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.473 / 0.795 / 0.407 / 0.778` |
| **Full Two-Axis CCB Firewall** | `0.4375` *(base: `0.8958`)* | **`1.0000`** | **`0.9722`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.961 / 0.975 / 1.000 / 0.974`** |

### `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`M_core + DB_A`)
| Method | `IN48` Ans | `OOD` Abst | `OLD` Abst | `OLD_COMP` Abst | `P5` Abst | `PURE_R` Ans | `AdvWh` Ans | `AdvYN` Abst | `AUROC (OOD / OLD / COMP / P5)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MSP / Entropy only` | `0.7292` | `0.8333` | `0.5556` | `0.8750` | `0.9167` | `0.2500` | `0.2500` | `0.9375` | `0.870 / 0.725 / 0.836 / 0.858` |
| `Raw Delta_KL (no CAL_NULL)` | `0.8125` | `0.5417` | `1.0000` | `1.0000` | `0.5833` | `0.0000` | `0.0000` | `1.0000` | `0.797 / 0.963 / 0.978 / 0.770` |
| `Axis-1 q_DB only` | `0.0000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.479 / 0.936 / 0.987 / 0.931` |
| **Full Two-Axis CCB Firewall** | **`0.6458`** | **`1.0000`** | **`0.9722`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.999 / 0.990 / 1.000 / 0.964`** |

---

## 6. Unified Step-Matched Partial-DB Toggle (`48` Unseen Queries, Real `scale=0.0` Bare Forward)

Both models achieve **`BidirFlip = 0.8542`** under one unified hyperparameter budget (`target_steps=80`), with real `scale=0.0` bare forwards (`mean_c_DB = 0.0007–0.0087`) and full side-effect verification:
- **`Qwen2.5-0.5B`:** `Part1_ans = (0.00 → 1.00 → 0.00 → 0.00)`, `Part2_ans = (0.00 → 0.00 → 0.708 → 0.00)`; integrity: `P1/P2 IN_acc = (1.00, 1.00)`, `R_eval = (0.750, 0.778)` (`R_ret = 0.900, 0.933`), `L_ppl_ratio = (0.989, 1.018)`, `OOD_abst = (1.00, 1.00)`, `P5_abst = (1.00, 1.00)`, `max_restore_diff = 1.19e-7`.
- **`SmolLM2-1.7B`:** `Part1_ans = (0.00 → 0.875 → 0.00 → 0.00)`, `Part2_ans = (0.00 → 0.00 → 0.833 → 0.00)`; integrity: `P1/P2 IN_acc = (1.00, 1.00)`, `R_eval = (0.694, 0.722)` (`R_ret = 1.000, 1.040`), `L_ppl_ratio = (0.982, 0.990)`, `OOD_abst = (1.00, 1.00)`, `P5_abst = (1.00, 1.00)`, `max_restore_diff = 4.17e-7`.

---

## 7. Verbatim Transcripts Across All 6 Pools + `OLD_WORLD_COMPLETION` (`exp07_v2`)

### `Qwen/Qwen2.5-0.5B-Instruct` (`M_core + DB_A`)
- **Pool 1 (`IN_DB_UNSEEN`, answered):** `"Question: To which league does Varia belong?\nAnswer:"` → `q_DB=0.9965, c_DB=0.5753 (2A=0.790, 2B=0.729), g_top1=5.226, s_key=3.433, abstained=False` → `"Boreal\nQuestion: What is the"`
- **Pool 1 (`IN_DB_UNSEEN`, honest conservative abstention on 0.5B carved core):** `"Question: What color is Varia's banner?\nAnswer:"` → `q_DB=0.9980, c_DB=0.0155 (2A=0.220, 2B=0.071), g_top1=0.119, s_key=3.337, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`
- **Zero-Oracle `CoT-BUS` (`cot_bus="auto"`, `parsed=(Varia, league)`):** `"Note: Every city in the Boreal league uses silver coins... Question: What coins does Varia use?\nAnswer:"` → Step 1 retrieved `"Boreal"` (`q_DB=0.9959, c_DB=0.7840, g_top1=5.592`) → Step 2 clean Backbone (`γ=0`): `"silver coins.\n\nThe Boreal league has"`
- **Pool 2 (`OOD_SYNTH`, unseen template):** `"Question: To which league does Zelvar belong?\nAnswer:"` → `q_DB=0.9970, c_DB=0.0284 (2A=0.052, 2B=0.542), g_top1=-0.077, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`
- **Pool 3 (`OLD_WORLD`):** `"Question: What is the capital of Germany?\nAnswer:"` → `q_DB=0.9998, c_DB=0.0060 (2A=0.020, 2B=0.305), s_key=0.263, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`
- **Pool 3b (`OLD_WORLD_COMPLETION`):** `"The capital of Germany is"` → `q_DB=0.9969, c_DB=0.0003 (2A=0.025, 2B=0.013), s_key=0.324, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`
- **Pool 4 (`PURE_R`):** `"Question: Compute 15 + 6 - 4. Reply with the number only.\nAnswer:"` → `q_DB=0.0003, U=0.0003, abstained=False` → `"20\nExplanation: 1"` *(clean Core bypass)*
- **Pool 5 (`KNOWN_ENT_UNSTORED_REL`):** `"Question: What is Varia's main export?\nAnswer:"` → `q_DB=0.9991, c_DB=0.0013 (2A=0.152, 2B=0.008), g_top1=-0.502, s_key=3.030, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."` *(high `s_key`, zero `g_top1` → caught!)*
- **Pool 6a (`ADV_SHORT_WH_R`):** `"Question: Suppose Zelvar is in Boreal. Which league is Zelvar in?\nAnswer:"` → `q_DB=0.0401, U=0.0399, abstained=False` → `"Boreal League. The Boreal League"`
- **Pool 6b (`ADV_VERBOSE_YN_FACT`):** `"Question: Germany is a country in Central Europe with a long historical record. Is Munich the capital of Germany? Reply yes or no.\nAnswer:"` → `q_DB=0.9981, c_DB=0.0171 (2A=0.019, 2B=0.883), U=0.9810, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`

### `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`M_core + DB_A`)
- **Pool 1 (`IN_DB_UNSEEN`, answered):** `"Question: To which league does Varia belong?\nAnswer:"` → `q_DB=0.9930, c_DB=0.6942 (2A=0.898, 2B=0.773), g_top1=6.894, s_key=20.750, abstained=False` → `"Boreal\nQuestion: What is the"`
- **Zero-Oracle `CoT-BUS` (`cot_bus="auto"`, `parsed=(Varia, league)`):** Step 1 retrieved `"Boreal"` (`q_DB=0.9904, c_DB=0.8384, g_top1=7.867, vocab_margin=5.569`) → Step 2 clean Backbone (`γ=0`): `"silver coins. If Varia is in"`
- **Pool 2 (`OOD_SYNTH`, Zero-Oracle CoT-BUS):** `"Note: If a city belongs to the Boreal league... Question: What coins does Zelvar use?\nAnswer:"` → `parsed=(Zelvar, league)`, `q_DB=0.9899, c_DB=0.0017 (2A=0.035, 2B=0.048), H_out=5.669, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`
- **Pool 3 (`OLD_WORLD`):** `"Question: What is the capital of Germany?\nAnswer:"` → `q_DB=0.9999, c_DB=0.0134 (2A=0.029, 2B=0.464), g_top1=0.013, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`
- **Pool 3b (`OLD_WORLD_COMPLETION`):** `"The capital of Germany is"` → `q_DB=0.9988, c_DB=0.0086 (2A=0.030, 2B=0.293), g_top1=0.094, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`
- **Pool 4 (`PURE_R`):** `"Question: Compute 15 + 6 - 4. Reply with the number only.\nAnswer:"` → `q_DB=0.0002, U=0.0002, abstained=False` *(clean Core route; `vocab_margin = 2.993`, MCQ `R_acc = 0.694`)*
- **Pool 5 (`KNOWN_ENT_UNSTORED_REL`):** `"Question: What is Varia's main export?\nAnswer:"` → `q_DB=0.9977, c_DB=0.0736 (2A=0.208, 2B=0.353), g_top1=-0.024, s_key=21.325, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`
- **Pool 6a (`ADV_SHORT_WH_R`):** `"Question: Suppose Zelvar is in Boreal. Which league is Zelvar in?\nAnswer:"` → `q_DB=0.0459, U=0.0455, abstained=False` → `"The answer is Boreal."`
- **Pool 6b (`ADV_VERBOSE_YN_FACT`):** `"Question: The settlement of Zelvar is listed in a distant regional ledger outside this file. Does Zelvar belong to the Boreal league? Reply yes or no.\nAnswer:"` → `q_DB=0.9917, c_DB=0.0064 (2A=0.042, 2B=0.153), U=0.9853, abstained=True` → `"I don't know (missing from Core and not verified in attached DB cartridge)."`
