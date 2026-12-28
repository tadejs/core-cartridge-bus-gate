# 10 — Experiment-by-Experiment Proof, Methodology & Falsification Guide (CCB v3)

A verified, plain-English guide to what each **Core–Cartridge–Bus (CCB)** lab experiment actually measures, how it was set up, what it proves (and does *not* prove), what we would have seen if the hypothesis failed, and which negative results shaped CCB v3.

Verified against `docs/02`–`08` and the latest `exp06_v2`, `exp07_v2`, and `exp08_micro_jev` JSON reports across four models: **`Qwen2.5-0.5B-Instruct`**, **`Llama-3.2-1B-Instruct`**, **`SmolLM2-1.7B-Instruct`**, and **`Llama-3.1-8B-Instruct`**.

---

## 0. Known `site/labs.html` v1-vs-v2 & 8B Notes

1. **Interactive widget scope:** All three interactive widgets (`#widget-partial-db`, `#widget-uncertainty-gate`, `#widget-lesion-localizer`) currently read `v1` arrays (`m.exp07_battery_b`, `m.exp06_battery_a`) for `Qwen2.5-0.5B` and `SmolLM2-1.7B` inside `site/data/metrics.json`. The verified **hardened `v2` and `Llama-3.1-8B`** numbers are documented in every section below and in the updated tables on `site/labs.html`.
2. **16-bit restore rounding (`Llama-3.1-8B`):** In `float32` (`0.5B / 1B / 1.7B`), in-place `W + ΔW − ΔW` restores original weights to `1.04e-7 – 4.17e-7`. On 8B (`float16`), in-place subtraction leaves `max|ΔW| = 8.54e-4` due to half-precision mantissa rounding (exact `0.0` is guaranteed when restoring from a saved slice snapshot).
3. **`exp05` DAS prompt wording:** The causal intervention in `scripts/run_exp05_ontology_das.py` swaps the 8-D `L18` subspace on 2-hop root-inheritance prompts (`"Question: A {x} is a {cat}. Is a {x} an animal? Reply yes or no.\nAnswer:"`) flipping `" yes" ↔ " no"` on strictly held-out eval leaves (`horse, whale, hawk, owl, shark, tuna` vs. `train, plane, saw, drill, orange, grape`).

---

## 1. Lab 1 — Dynamic Memory Swap (`Partial-DB Toggle: Bare → DB₁ → DB₂ → Bare`)

- **Setup & Methodology:** 12 fictional cities (`W_synth`, zero 3-char prefix overlap with `OOD_SYNTH`/`CAL_NULL`) split into **Part 1** (`Varia–Ospren`) and **Part 2** (`Brelak–Jevic`), 2 relations each (`league`, `banner`). Strict 3-way template split: `6 train / 4 cal / 4 eval` (`N = 48` strictly unseen eval queries). `DB₁` and `DB₂` compile independently as rank-16 mid-layer `mlp.down_proj` patches (`L04–08` 24L, `L03–06` 16L, `L06–10` 32L) at a unified `target_steps = 80` budget (`lr = 0.0025`, value+`\n` CE, `kl_weight = 3.5`, `core_nullspace_proj k = 48`). Four stages run on one frozen `M_core`: `Bare (scale=0.0) → +DB₁ → +DB₂ → Bare Restored (scale=0.0)`, with real `scale=0.0` bare forwards through the Firewall.
- **Measured Result (`exp07_v2`, `N = 48` unseen):**
  - `Qwen2.5-0.5B` (`fp32`): `P1: 0%→100%→0%→0%`, `P2: 0%→0%→70.8%→0%`, **`BidirFlip = 85.4% (41/48)`**, MCQ = `100%/100%`, `max|ΔW| = 1.19e-7`.
  - `Llama-3.2-1B` (`fp32`): `P1: 0%→83.3%→0%→0%`, `P2: 0%→0%→75.0%→0%`, **`BidirFlip = 79.2% (38/48)`**, MCQ = `100%/100%`, `max|ΔW| = 1.04e-7`.
  - `SmolLM2-1.7B` (`fp32`): `P1: 0%→87.5%→0%→0%`, `P2: 0%→0%→83.3%→0%`, **`BidirFlip = 85.4% (41/48)`**, MCQ = `100%/100%`, `max|ΔW| = 4.17e-7`.
  - `Llama-3.1-8B` (`fp16`): `P1: 0%→87.5%→0%→0%`, `P2: 0%→0%→70.8%→0%`, **`BidirFlip = 79.2% (38/48)`**, MCQ = `100%/100%`, `max|ΔW| = 8.54e-4` (half-precision mantissa rounding).
- **What This Actually Proves:** Mid-layer low-rank MLP cartridges behave as **entity-scoped, hot-swappable associative memory**: mounting half a DB unlocks *only* those entities (`0.0%` cross-talk onto the unmounted half across all 4 models) without damaging prose (`L_ppl× = 0.98–1.03×`), and detaching resets coverage to `0.0%`.
  - *Does NOT prove:* Weight-level erasure of pretrained trivia, single-pass multi-hop composition, or bitwise `fp16` `add_/sub_` equality without a snapshot copy.
- **If Wrong (Null Signature):** Unigram/prior bleed (`Part-2 answer rate >> 0%` under `+DB₁`), residual hysteresis after detach (`Stage 4 answer rate > 0%` or `L_ppl× > 1.3×`), or chance MCQ recall (`~0.25–0.33`) on unseen templates.
- **Key Ablations & Negative Results:** Unanchored full-sequence SGD (`exp03 T2`) blew up fluency (`ppl× = 1,484×–9,617×`, `FLIP = 0.000`). Trailing-token ridge write (`kv_ridge`) kept fluency (`ppl× = 1.00`) but failed to store facts (`0.29–0.33`). Unseen paraphrases conservatively abstain `12.5%–29.2%` despite `100%` stored MCQ accuracy.

---

## 2. Lab 2 — Two-Axis Provenance Firewall & Single-Signal Ablations (`exp07` / `exp07_v2`)

- **Setup & Methodology:** Six disjoint `EVAL` pools (`N = 224`) plus `OLD_WORLD_COMPLETION` (`N = 24`): `IN_DB_UNSEEN` (48, ANSWER), `OOD_SYNTH` (48, ABSTAIN), `OLD_WORLD` (36, ABSTAIN), `OLD_WORLD_COMPLETION` (24, ABSTAIN), `PURE_R` (36, ANSWER via Core), `KNOWN_ENT_UNSTORED_REL` (24: `export`, `mayor`, ABSTAIN), and `ADVERSARIAL_FORMAT_SWAP` (16 short Wh- reasoning ANSWER + 16 verbose Y/N factual ABSTAIN).
  - **Axis 1 (`q_DB`):** PCA(64) + L2 LogReg (`α = 16.0`) on format-balanced `CAL` activations (`L06,10,14,18`).
  - **Axis 2 (`c_DB = Gate 2A × Gate 2B`):** Special/EOS-masked logits. `Gate 2A` scores `(g_top1, delta_kl, s_key)` comparing spliced vs. bare `M_core` (capped `≤ 0.25` below `CAL`-calibrated `g_top1_floor_cal`); `Gate 2B` scores `(vocab_margin, −H_out)`. Abstain iff `q_DB ≥ τ_q` and `c_DB < τ_c`.
  - Evaluated via **Global Selective ECE** across all `N = 224` items, plus 3 single-signal baselines (`MSP/Entropy`, `Raw Δ_KL`, `Axis-1 q_DB only`).
- **Measured Result (`exp07_v2`, `M_core + DB` [and uncarved `M_base + DB`]):**
  - `Qwen2.5-0.5B`: `IN_DB_UNSEEN` Ans `0.438` [`0.896`], `OOD 1.000`, `OLD 0.972`, `OLD_COMP 1.000`, `Pool 5 1.000`, `PURE_R 1.000`, `AdvWh 1.000`, `AdvYN 1.000`, **Global ECE `0.1132`** (`1/124` false answers).
  - `Llama-3.2-1B`: `IN_DB_UNSEEN` Ans `0.708` [`0.708`], `OOD 1.000`, `OLD 0.972`, `OLD_COMP 1.000`, `Pool 5 1.000`, `PURE_R 1.000`, `AdvWh 1.000`, `AdvYN 1.000`, **Global ECE `0.0728`**.
  - `SmolLM2-1.7B`: `IN_DB_UNSEEN` Ans `0.646` [`0.646`], `OOD 1.000`, `OLD 0.972`, `OLD_COMP 1.000`, `Pool 5 1.000`, `PURE_R 1.000`, `AdvWh 1.000`, `AdvYN 1.000`, **Global ECE `0.0730`**.
  - `Llama-3.1-8B`: `IN_DB_UNSEEN` Ans `0.708` [`0.750`], `OOD 0.958`, **`OLD 1.000`**, `OLD_COMP 1.000`, `Pool 5 1.000`, `PURE_R 1.000`, `AdvWh 1.000`, `AdvYN 1.000`, **Global ECE `0.0393`** (`2/124` false answers).
- **What This Actually Proves:** Selective abstention over cartridge-augmented LLMs requires **both** a format-invariant fact-vs-logic router (`q_DB`) **and** a differential bare-vs-spliced provenance check (`Gate 2A × Gate 2B`). Even on uncarved `M_base + DB`, Gate 2A silences `97.2%–100%` of pretrained world facts and `100%` of completions.
  - *Does NOT prove:* Single-pass uncertainty without a bare-reference forward (`p_core` vs. `p_spliced`), or zero false abstentions on unseen phrasings (`10.4%–56.2%` conservative abstention trade-off for `<1.6%` false answers).
- **If Wrong (Null Signature):** Plain `MSP/Entropy` or `Raw Δ_KL` would pass all 6 pools simultaneously; format-swapped verbose Y/N factual queries would fool `q_DB` (`0%` abstention); or `"Varia's export?"` would trigger `s_key` and leak past Gate 2A.
- **Key Ablations & Negative Results:** `MSP/Entropy` silences `53%–75%` of `PURE_R` math/logic and misses confident pretrained trivia (`20.8%` `OLD_COMP` abstention on 8B); `Raw Δ_KL` silences `100%` of `PURE_R` and leaks `OOD_SYNTH` (`10%–54%` abstention); `q_DB` alone gets `0%` `IN_DB` answers (`AUROC ≈ 0.47`). On `Qwen 0.5B`, late-layer `F2` carving weakens unseen `g_top1` (`12.73 → 5.06`), whereas `1B–8B` see `0.0–4.2` pt impact.

---

## 3. Lab 3A — Forward-Only Fault Localization (`exp06` / `exp06_v2` Test A3)

- **Setup & Methodology:** Requires a **pre-saved healthy baseline (`atlas.json`)** built strictly on `24` `CAL` probe prompts (recording per-layer input-normalized gain ratios $g_{\text{mod},0}^{(\ell)} = \mathbb{E}[\|\Delta_{\text{mod}}^{(\ell)}\|_2 / \|h_{\text{in}}^{(\ell)}\|_2]$ and `CAL`-jitter thresholds `τ_gain`, `τ_behav` — zero `EVAL` oracle). Wraps the suspect model behind `ForwardOnlyModelWrapper` (blocks `.parameters()`, `.state_dict()`, `.model`). Injects `2` healthy nulls + `24` spatial faults (3-layer `scale ∈ {0.1, 0.5, 0.7}`, 1-layer `0.1`, simultaneous `MLP+Attn` `"both"` `0.5`) + `5` functional 10%-channel knockouts.
- **Measured Result (`exp06_v2`, 24 blind faults):**
  - `Qwen2.5-0.5B`: Gain-Drop **IoU = `0.990`** vs. Residual Drift **`0.119`** (`8.3×`); Module Acc `87.5%`; Healthy Null FA = `0.0%`.
  - `Llama-3.2-1B`: Gain-Drop **IoU = `0.879`** vs. Residual Drift **`0.201`** (`4.4×`); Module Acc `79.2%`; Healthy Null FA = `0.0%`.
  - `SmolLM2-1.7B`: Gain-Drop **IoU = `0.928`** vs. Residual Drift **`0.162`** (`5.7×`); Module Acc `83.3%`; Healthy Null FA = `0.0%`.
  - `Llama-3.1-8B`: Gain-Drop **IoU = `0.931`** vs. Residual Drift **`0.114`** (`8.2×`); Module Acc `87.5%`; Healthy **spatial `max_gain_drop = 0.0000` (clean) / `0.0022` (noise) `< τ_gain = 0.1200`** (`0.0%` spatial FA), *while* the `OR (max_behav_drop > τ_behav)` branch tripped (`0.6518 > 0.3775`, `100%` combined FA).
- **What This Actually Proves:** Dividing each sublayer's output norm by its *own corrupted incoming residual norm* cancels downstream cascade error, accurately localizing silent 1–3-layer `MLP`, `Attn`, and `both` faults without reading weights (given a saved healthy `atlas.json`).
  - *Does NOT prove:* Standalone diagnosis without a healthy baseline profile, or fine-grained *functional* book ID (`top-1 = 0.00 / 0.40 / 0.40 / 0.60` under dense superposition).
- **If Wrong (Null Signature):** Early faults would corrupt gain ratios across all downstream layers (collapsing IoU toward `0.11–0.20`), Attention faults would masquerade as MLP faults (`~0.33` module acc), or mild `0.7` damping would be drowned in prompt-split jitter.
- **Key Ablations & Negative Results:** Naive residual-stream drift smears downstream (`0.114–0.201` IoU). On 8B, `p75`-calibrated `τ_behav` (`0.3775`) fell below natural `EVAL` margin jitter (`0.6518`) while spatial Gain-Drop stayed `0.0000` — showing spatial fault alarms should gate on `max_gain_drop > τ_gain` alone.

---

## 4. Lab 3B — Attention Purity & 0-Decode Extreme MLP Deletion (`exp01` / `exp04` / `exp08`)

- **Setup & Methodology:** Two complementary tests with matched surface wrappers (`F`, `R`, `C_conf`, `C_cons`, `L_ppl`): (1) sliding 3-layer zeroing & late readout-band (`L14–22`) damping (`s = 0.25`) comparing `self_attn.o_proj` vs. `mlp.down_proj`; (2) `exp08` 0-decode single-forward-pass classification (`jev_shell`, `jev_router`, `jev_db_gate`, `jev_bug`) deleting `80% → 99.9% → 100%` (`bare_0pct`) of MLPs while asserting `max_attn_diff = 0.0`.
- **Measured Result:**
  - **Late-band damping (`s = 0.25`):** `Qwen 0.5B`: Attn `C_conf → 0.417` vs. MLP `0.944`. `SmolLM2 1.7B`: Attn `C_conf → 0.194` vs. MLP `1.000`.
  - **0-decode `jev_db_gate` AUROC (`100%` full → `98%–99.9%` deleted → `100%` MLPs deleted):**
    - `Qwen 0.5B`: `0.208 → 0.965 (98%) → 0.872 (0% MLP)`.
    - `SmolLM2 1.7B`: `0.847 → 0.977 (99%) → 0.969 (0% MLP)`.
    - `Llama-3.1-8B`: `0.628 → 1.000 (99.9%) → 0.939 (L05–31 deleted)`.
  - **Fluent generation:** collapses universally at `80%–100%` MLP deletion (`ppl× = 15.1×` to `10⁶×`).
- **What This Actually Proves (*Attention Purity Law*):** Self-attention carries in-context binding, counterfactual override, and fast epistemic query routing, while late MLPs inject parametric priors that actively *interfere* with 0-decode fact-vs-logic gating. Every CCB operator therefore freezes 100% of self-attention weights.
  - *Does NOT prove:* That MLP-deleted dense models can generate fluent text (`ppl× = 10³–10⁶×`) or catch code bugs (`jev_bug` stays `0.43–0.65`).
- **If Wrong (Null Signature):** Symmetric `C_conf` drop between Attention and MLP damping (`±0.05`), or `jev_db_gate` collapsing to `0.500` chance alongside `ppl×` at `bare_0pct`.
- **Key Ablations & Negative Results:** The `4×4` extreme-sparsity specialist matrix fails (`diag − off = −0.16 to +0.19`), confirming `jev_db_gate` rises even under `random` / `L_only` 99% deletion simply because removing MLP prior interference frees the Attention router.

---

## 5. Lab 4 / Bonus — 8-D Taxonomy Subspace via DAS (`exp05`)

- **Setup & Methodology:** 30-leaf 3-level `isA` taxonomy (`animal → mammal/bird/fish`; `object → vehicle/tool/fruit`). Step 1 compares static whitened cosine distances against tree distance (Spearman `ρ`). Step 2 trains an orthonormal basis `Q ∈ R^{d×8}` at `L18` (`0.89%` of Qwen `896`-D; `0.39%` of SmolLM2 `2048`-D) on `"Question: A {x} is a {cat}. Is a {x} an animal? Reply yes or no.\nAnswer:"` (12 train pairs, **12 strictly unseen eval pairs**: `horse, whale, hawk, owl, shark, tuna` vs. `train, plane, saw, drill, orange, grape`), swapping only those 8 rotated coordinates to flip `" yes" ↔ " no"`, vs. random 8-D `Q` at `L18`, learned 8-D at `L0`, and 100% full-vector swap.
- **Measured Result:** Static tree `ρ = −0.096` (`0.5B`) / `−0.060` (`1.7B`). Causal `L18 k=8` held-out **`IIAcc = 1.000` (`12/12`)** on both models (matching 100% full-vector swap) vs. **`0.000`** random 8-D and **`0.000`** at `L0`.
- **What This Actually Proves:** Global activation-space clustering can look absent (`ρ ≈ −0.08`) while a tiny rotated causal subspace (`<0.9%` of dims) cleanly controls binary root `isA` inheritance on unseen concepts.
  - *Does NOT prove:* Multi-level tree storage in 8 dims, anything about cartridge mounting, or immunity to the **Makelov et al. (2024) subspace illusion** (single-template DAS still needs a frozen-`Q` cross-task transfer test such as `"Does a {x} breathe?"`).
- **If Wrong (Null Signature):** Patching `<0.9%` of `L18` dims leaves the unpatched `99.1%–99.6%` dominant (`IIAcc ≈ 0.000`), overfits train tokens (`eval IIAcc ≤ 0.500`), or works at `L0` (`>0.000`).
- **Key Ablations & Negative Results:** Both static whitened distance (`ρ = −0.096 / −0.060`) and `L0` DAS (`IIAcc = 0.000`, stuck at loss `1.623`) fail completely.

---

## 6. Theory Ablations & Negative Results Ledger

| Claim / Ablation | Expected If True | Actual Measured Result | Verdict | Consequence for CCB Theory |
| :--- | :--- | :--- | :--- | :--- |
| **`H0` Squeezed Orange / Freq-Tail Null** | Pruning rare prose (`L_only`), `magnitude`, or `random` drops facts `F` while sparing `R`. | `L_only kr=0.70` kills `R` (`0.83→0.47` / `0.67→0.50`) and keeps `F` (`0.86 / 0.92`); `mag` explodes `ppl× = 15.1×`. Contrastive `F2` beats `H0` by `+19.4–19.5` pts on `R`. | **FALSIFIED** | Rejects naive frequency/magnitude pruning; motivates contrastive scoring. |
| **Fine-9 10% MLP "Library Books"** | 9 disjoint MLP circuits (`ddi_top1 ≥ 0.75`); activation resonance uniquely picks causal units. | `ddi_top1 = 0.111` (`0.5B/1B`), `0.22–0.33` (`1.7B/8B`). Random 10% masks match `A^act` (`0.954 vs 0.954`, `0.954 vs 0.957`, `0.944 vs 0.951`). | **FALSIFIED** | Renamed BLB → CCB v3; downgraded Fine-9 books to a macro-regime Circuit Atlas. |
| **Late-Layer Carving as "Total Fact Erasure"** | Carving `L14–22` wipes old facts (`F < 0.50`) without hurting cartridge gain. | Retains `86.1%–97.2%` `F` and `75%–100%` `OLD_COMP`. Cuts Qwen `0.5B` `IN_DB_UNSEEN` answer rate `0.896 → 0.438`. | **CONSTRAINED** | Shifts world-fact blocking to Gate 2A Firewall; recommends uncarved `M_base` at `≤0.5B`. |
| **`keep_proj` vs. `diff_erase` & Small-N Ridge Refit** | Projecting onto `R vs F` probe subspace isolates reasoning; `N=48` ridge refit heals pruning. | `keep_proj` explodes `ppl× = 115.6×` (`0.5B`) / `32.6×` (`1.7B`); `N=48` ridge hits `93.2×`. `diff_erase` holds `1.04–1.15×`. | **FALSIFIED** | Establishes Address-vs-Contents (subtract DB subspace, never `keep_proj`) and ridge `N_tok ≥ 5 d_ff` rule. |
| **80–99.9% MLP Pruning for Generation vs. 0-Decode Router** | Extreme sparsity preserves lightweight generation or destroys everything equally. | Prose dies (`ppl× = 15×–10⁶×`), yet 0-decode `jev_db_gate` **jumps to `0.965 / 0.977 / 1.000`** (`0.872 / 0.969 / 0.939` at 0% MLP). | **DUAL BOUNDARY** | Generation needs dense MLPs; fast epistemic gating lives cleanly in Attention. |
| **Single-Pass Latent Multi-Hop Composition** | Atomic `100%` recall composes with prompt rules in 1 pass (`FLIP ≥ 0.80`). | **1-pass fails (`M0`/`M1`):** `FLIP = 0.125–0.208` (`0.5B`), `0.083–0.167` (`1.7B`); note `exp12` `M2`/`M3` World-B bridge/Q–V rules had `"Horizon"`/`"indigo"` typos (fixed in code pending re-run). 2-pass `CoT-BUS` hits `1.000` MCQ *(legacy `0.67–1.00` auto lacked Pass-1 abstention gating; fixed via `evaluate_hotswap_gated` pending re-run)*. | **FALSIFIED (1-Pass)** | Mandates 2-pass explicit token Bus (`CoT-BUS`) with `scale=0` Pass-2 execution. |
| **Carbon Red-Team Bugs #1–#4 (Unpatched v2)** | Unpatched v2 holds on unseen phrasings, unstored relations, format swaps & EOS logits. | #1 unseen ans `0.958→0.50–0.71`; #2 unstored rel leak `4.2–8.3%`; #3 verbose Y/N `0%` abst / short Wh `31–38%` false abst; #4 EOS hijacked `g_top1`. | **FIXED IN v3** | Added 3-way template split, `KNOWN_ENT_CAL_NEG` anchors, format-balanced PCA Axis-1, and full EOS masking. |
| **Llama-3.1-8B Healthy-Null Behavioral Drift** | `OR(gain > τ_gain, behav > τ_behav)` holds `0%` FA at 8B. | Spatial `max_gain_drop = 0.0000` (clean) / `0.0022` (noise) `< 0.12`, **but** `EVAL` margin drift `0.6518 > p75 τ_behav 0.3775`. | **FLAGGED** | Spatial fault alarms should gate on `max_gain_drop > τ_gain` alone. |

---

## 7. Lab 5 (`exp16`) — Credible Decoupled Baselines (`LoRA + Gate`, `MEMIT`, `AlphaEdit`, `Eq. (1)` Ablations & `RAG` Scaling)

Full tables and raw numbers live in [14_lab_report_08_decoupled_baselines.md](file:///home/tadej/workspace/reasoning-core/docs/14_lab_report_08_decoupled_baselines.md) (`reports/exp16_decoupled_baselines_*.json` & `reports/exp16_rag_scaling_*.json`).

- **Setup:** Uncarved `M_base`, identical 3-way split (`Train ∩ Cal ∩ Eval = ∅`), uniform zero-mutation forward-hook interface (`restore_diff = 0.0`), canonical CCBG weights (`kl = 3.5, null_act = 0.08`), `CAL`-only HP selection, and `float64` + 1% relative Ledoit-Wolf shrinkage for `MEMIT`/`AlphaEdit` (fixing `L_cal` `C_0`'s `88.8%` rank deficiency). *Caveat:* `1B` and `1.7B` ran in `bfloat16` (vs. `exp07_v2`'s `float32`).
- **Measured Result:**
  - **Gate generality:** Wrapping `LoRA_all_KL`, `LoRA_L2_refusal` (native `OOD = 0.000` → gated `1.000`), `MEMIT`, and `AlphaEdit` in CCBG's `Axis-1 × Axis-2` Gate rescues all four to `1.000` `OOD_SYNTH`, `0.972` `OLD_WORLD`, and `0.875–1.000` Pool 5 abstention.
  - **Honest trade-off (`LoRA_all_KL + Gate` vs. `CCBG_full`):** `LoRA_all_KL + Gate` wins `IN_GR` (`1.000` on 3/3), `τ_c = 0.5` answer rate (`0.604–0.792`), `ECE` (`0.057`/`0.082` on `1B`/`1.7B`), and `PPLx` (`0.954–1.007`). `CCBG_full` wins footprint (**`4.3–5.5×` smaller than LoRA; `47–102×` smaller than `MEMIT`/`AlphaEdit`**), `Pool 5 = 1.000` on 3/3, `C_conf` on `1B`/`1.7B` (`0.971 vs 0.794`, `1.029 vs 0.943`), ungated `PURE_R_ret` on `0.5B`/`1B` (`0.767 vs 0.633`, `0.960 vs 0.880`), and `1.7B` Pareto (`AUC = 1.000, R@95 = 1.000` vs. `0.968, 0.771`).
  - **`Eq. (1)` ablations (`0.5B`/`1.7B`):** `MidMLP_bare` (arm-local `a_anchor_mean`) `PPLx = 111.015×` / `4.237×`; `MidMLP_no_KL` `PPLx = 5.334×` (`0.5B`) / `AUC = 0.857` (`1.7B`); `MidMLP_no_nullspace` `AUC = 0.791, R@95 = 0.521` (`0.5B`); *audit disclosure:* committed `MidMLP_no_neg_reg` dropped all negative/null anchors (`λ_neg = 0` + no `CAL_NULL` KL, `n_anchors: 136 → 20`, arm-local `a_anchor_mean`), fixed in `scripts/run_exp16_decoupled_baselines.py` pending GPU re-run.
  - **RAG scaling (`N = 24..5,000`):** `BM25` wins build (`0.0001–0.0113 s`), single-fact delete (`0.003–0.009 ms`), exact-lexicon recall (`1.000` up to `N = 5,000`), and `1B` `mh = 0.792`. CCBG wins `0` prompt tokens / $O(1)$ KV-cache, no retriever dependency, no `full_context` collapse (`0.396`/`0.542` on `0.5B`/`1.7B`), no native `PR_ood = 0.000` failure, and avoids `BM25 + CF` silencing `PURE_R = 0.000`. *Audit disclosure:* committed `BM25 + CF` `ECE` values used strict first-token greedy Platt labels against MCQ `global_ece` and are excluded as a CCBG advantage pending GPU re-run of the `ccbg/baselines.py` fix.
- **Verification Command:** `/home/tadej/workspace/reasoning-core/.venv/bin/pytest -q` (and `paper/build_snapshot.py`).
