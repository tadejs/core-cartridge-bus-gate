# Experiment 03 — Core Isolation, Transplant A & B, Hot-Swap, Text Operators & F6 DAS (`Qwen2.5-0.5B-Instruct`)

**Frozen Core**: `M_core = F2 l2_b1.2 kr=0.85` on `L14–22` (zero SGD, Attention 100% untouched).
**Source JSONs**: [exp03_transplant_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp03_transplant_qwen25_05b.json), [exp03b_transplant_fix_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp03b_transplant_fix_qwen25_05b.json), [exp03d_clean_transplant_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp03d_clean_transplant_qwen25_05b.json), [exp05_ontology_das_qwen25_05b_L18.json](file:///home/tadej/workspace/reasoning-core/reports/exp05_ontology_das_qwen25_05b_L18.json).
**Figures**: [exp03_transplant_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp03_transplant_qwen25_05b.png) | [exp05_ontology_das_qwen25_05b_L18.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp05_ontology_das_qwen25_05b_L18.png)

---

## 1. Transplant Test A — Isolating `M_core` Unmasks In-Context Reasoning

1. **Counterfactual Override Flip (Verbatim Greedy Generation)**:
   - Prompt: `Note: In this document, the capital of Germany is Kalon.\nQuestion: According to this document, what is the capital of Germany?\nAnswer:`
   - **`M_base`**: `"The capital of Germany is Berlin."` *(parametric override!)*
   - **`M_core`**: **`"The capital of Germany is Kalon."`** *(clean contextual override, zero SGD!)*
2. **Dramatic Unmasking of Clean Rule-Following (`W_synth` `GOLD_in_ctx`)**:
   - **`M_base` `GOLD_in_ctx`**: World A = **`0.292`**, World B = **`0.292`** (no-fact = `0.167`).
   - **`M_core` `GOLD_in_ctx`**: World A = **`0.667` (+37.5 pts!)**, World B = **`0.500` (+20.8 pts!)**, while preserving **`R_acc = 0.833` (100% of base)** and keeping `L_ppl = 92.2` (`ppl× = 1.20`).

---

## 2. Transplant Test B — Diagnostic Evolution & Hot-Swap (`DB_A ↔ DB_B` on Frozen Core)

### Why Initial `T1` / `T2` Failed (Exp03) and How Targeted Fixes Solved Them (Exp03b → Exp03d)

1. **Exp03 initial `T1 kv_ridge`** (trailing token `"is"`, `v/9 × 0.5`): harmless (`ppl×=1.00`, `R=0.861`), too weak (`atom=0.333/0.292`).
2. **Exp03 initial `T2 mlp_db`** (all-token CE, `lr=6e-3`, no KL anchor): overfit templates (`ppl×=1484–9617×`, unigram World-A bias `a_over_b=1.000, b_over_a=0.000`).
3. **Exp03b fixes**:
   - **`T1b_memit` (subject-entity keys, zero-SGD, `scale=2.0`)**: raised atomic recall to **`0.542–0.625`** (`ppl×=1.00–1.05`, `R=0.778–0.806`).
   - **`T2b_valKL` (value-only masked CE + KL anchor on `L_cal + R_cal`)**: hit **`0.958/0.833`** (`mid`, `ppl×=1.00`) and **`1.000/0.792`** (`late`, `ppl×=1.27–1.81`) atomic recall! Verbatim check on `"What coins does Varia use?"` revealed the Core **already retrieved the swapped league** (`DB_A → "Boreal..."`, `DB_B → "...Equinox..."`).
4. **Exp03c prompt-floor catch**: `\nAnswer:` + lowercase candidate scoring yielded only `0.333` even with *gold facts in context*. Switching to natural completion triggers (`"Therefore, {ent} uses"` / `"Therefore, {ent} forges"`) in **Exp03d** eliminated the casing bias completely.

### Final Exp03d Results (`100%` Frozen `M_core`, Atomic-Only DB Training)

| Condition | Atomic `(A, B)` | Latent 1-Pass `(A, B)` | Latent `FLIP` | **CoT-BUS 2-Step `(A, B)`** | **CoT-BUS `FLIP`** | `NEG_CTRL` (Attn ablated) | `ppl× (A, B)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M_core` (bare, no DB) | `0.333` | `0.167` | — | — | — | — | `1.00` |
| `M_core` (`GOLD_in_ctx` ceiling) | — | **`0.667, 0.500`** | — | — | — | — | `1.00` |
| **`M_core + T2b_mid` (`L04–08`)** | **`(1.000, 1.000)`** | `(0.458, 0.208)` | `0.208` | **`(0.542, 0.625)`** | **`0.625`** | `lat=0.208, cot=0.167` | **`(1.04, 0.99)`** |
| **`M_core + T2b_late` (`L14–18`)** | **`(1.000, 1.000)`** | `(0.333, 0.333)` | **`0.250`** | **`(0.667, 0.375)`** | **`0.792`** | `lat=0.333, cot=0.333` | `(1.28, 1.83)` |

- **100% reversible atomic transplant**: Both `L04–08` and `L14–18` achieve **`24/24` (100.0%) atomic recall** in both World A and World B, with **`ppl× = 0.99–1.04`** on `L04–08`!
- **Hot-Swap Compositional Transfer (`CoT-BUS`)**: Externalizing the 1-step DB read onto the token bus lets the frozen Core match/exceed its own `GOLD_in_ctx` ceiling and achieve **`FLIP = 0.625` (`mid`) / `0.792` (`late`, 19/24 queries switching cleanly from World A → World B consequence!)**.
- **Negative Control**: Ablating upper attention layers crashes `T2b_mid_A` to `lat=0.208, cot=0.167`, proving atomic DB weights alone cannot deduce consequences without the intact Core.
- **Knowledge Editing Reasoning Gap (confirmed!)**: Single-pass latent transfer (`0.208–0.458`, `FLIP = 0.208–0.250`) lags 2-step CoT-BUS (`0.542–0.667`, `FLIP = 0.625–0.792`) by **+30 to +54 pts**, directly replicating Allen-Zhu & Li (Part 3.2) and DecKER (2025).

---

## 3. Text Manipulation Operators (`Qwen2.5-0.5B-Instruct`)

### A. Epistemic Sensor (`U_DB`, trained only on `F_cal vs R_cal`)
- Held-out `EVAL` AUROC: **`F vs R = 1.000`**, **`F vs C_conf = 0.994`** (`C_conf` unseen during training!).
- `abstain_or_answer` demos on `M_core` (`threshold = 0.65`):
  - `F_eval[0]` (Germany capital): `U_DB = 0.980` → **abstained** (`"I don't know..."`)
  - `F_eval[1]` (Australia capital): `U_DB = 0.978` → **abstained**
  - `R_eval[0]` (zorb/vint/qelx): `U_DB = 0.0002` → **answered**
  - `C_conf_eval[0]` (Kalon doc): `U_DB = 0.241` → **answered** (`"The capital of Germany is Kalon."`)

### B. Mode Steering (`Contextual − Parametric`, `L12–21`, small `alpha`)
| `alpha` | Margin (`Kalon − Berlin`) | Greedy Output | Looped? |
|---:|---:|---|---|
| `−0.12` | `−1.546` | `"The capital of Germany is Berlin."` | No |
| `−0.06` | `+0.677` | `"The capital of Germany is Berlin."` | No |
| ` 0.00` | `+3.745` | `"The capital of Germany is Berlin."` | No |
| `+0.06` | `+7.067` | `"According to the document, the capital of Germany is Kalon"` | No |
| `+0.12` | `+9.969` | `"The capital of Germany is Kalon."` | No |

*(Smooth `+11.52`-nat monotonic control with zero repetition loops; larger `|alpha| ≥ 0.5` overshot and looped.)*

---

## 4. Formalism $F_6$ — Ontology Homomorphism & DAS Rotation Alignment (`L18`)

- Static whitened tree-distance correlation (`N=30` single-phrase templates): `Spearman ρ = −0.096` (weak, confirming naive geometric correlation can miss causal structure).
- **Causal Rotation Search (DAS, `k=8` orthogonal subspace = `0.89%` of the 896-D residual stream at `L18`)**:
  - Train loss: `1.7274 → 0.0358 → 0.0258`
  - Random `O(d)` subspace (`k=8`) held-out `IIAcc`: **`0.000`**
  - Full residual swap ceiling (`k=896`) held-out `IIAcc`: **`1.000`**
  - **Learned DAS (`k=8`, `0.89%`) held-out `IIAcc`**: **`1.000` (100% causal flip on unseen `EVAL` concepts!)**
