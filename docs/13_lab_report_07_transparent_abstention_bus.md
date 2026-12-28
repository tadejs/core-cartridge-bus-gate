# Lab Report 07 (`exp15`, Track 6 Promoted): Transparent Non-Terminating Abstention & 1-Pass Gate + Scoped Memory-Bus

**Date:** 2026-12-27 · **Branch:** `feat/transparent-abstention-bus` · **Hardware:** Colab L4 (`bfloat16`, 24 GB VRAM) · **Models (6/6 dense):** `Qwen/Qwen2.5-0.5B-Instruct`, `unsloth/Llama-3.2-1B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`, `unsloth/Meta-Llama-3.1-8B-Instruct` · **Reports:** [exp15_transparent_abstention_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core-transparent-gate/reports/exp15_transparent_abstention_qwen25_05b.json), [exp15_transparent_abstention_llama32_1b.json](file:///home/tadej/workspace/reasoning-core-transparent-gate/reports/exp15_transparent_abstention_llama32_1b.json), [exp15_transparent_abstention_qwen25_1p5b.json](file:///home/tadej/workspace/reasoning-core-transparent-gate/reports/exp15_transparent_abstention_qwen25_1p5b.json), [exp15_transparent_abstention_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core-transparent-gate/reports/exp15_transparent_abstention_smollm2_1p7b.json), [exp15_transparent_abstention_qwen25_3b.json](file:///home/tadej/workspace/reasoning-core-transparent-gate/reports/exp15_transparent_abstention_qwen25_3b.json), [exp15_transparent_abstention_llama31_8b.json](file:///home/tadej/workspace/reasoning-core-transparent-gate/reports/exp15_transparent_abstention_llama31_8b.json)

---

## 1. Problem Statement & Unified CCBG Reformulation

### Why the Legacy Wrapper Terminated Conversations
In `ccbg/splice.py`, `query_with_uncertainty()` sits *outside* the Transformer and executes a Python `if abstained: return "I don't know (...)"` short-circuit on the first missing fact. In a single-question benchmark that looks fine; in real multi-part tasks (*"1. What is 14 + 9? 2. Which league is Varia in? 3. Which league is Zelvar in?"*) or multi-turn conversations, one missing lookup **aborts the entire turn or dialogue**.

### Reformulation: Frozen Core + 1-Pass Gate + Scoped Memory-Bus (`HIT / MISS / BYPASS`)
Rather than wrapping the LLM in a binary accept/reject firewall that owns the conversation, we keep the **Core** at the center and attach the **Cartridge + Gate** as a **scoped, non-terminating Memory-Bus**:

```mermaid
flowchart LR
  U["User"] <-->|"owns full conversation"| CORE["Core (Frozen Transformer, 0% Attn mod)\nNEVER terminated"]
  CORE -->|"1. Read request / token span"| ING["Stage 1: PreBandIngressGate\n(g_rel_pre @ L_pre, 1.8–8.2 KB fp16)"]
  ING -->|"off-schema (γ = 0, ΔKL = 0)"| BYP["Bus: BYPASS -> Core continues"]
  ING -->|"schema hit (γ = 1)"| CART["Cartridge (L_bind)\nParallel W_down + γ · g_rel · ΔW_down"]
  CART --> EGR["Stage 2: LocalMidBandEgress (1-Pass Default)\nc_local in same pass (1.35×–1.62× faster)\n[2-Pass q_DB × c_DB baseline retained]"]
  EGR -->|"c_local ≥ τ_c"| HIT["Bus: HIT(value)"]
  EGR -->|"c_local < τ_c (γ ← 0)"| MISS["Bus: MISS(slot, reason)\nNON-FATAL"]
  HIT --> CORE
  MISS --> CORE
  BYP --> CORE
```

| Block | Legacy Framing | Promoted Unified CCBG Contract |
| :--- | :--- | :--- |
| **Core** | Behind the Gate | Frozen pretrained Transformer (`0%` attention modified) that **owns the conversation turn** (never hard-aborts a turn on a missing fact). |
| **Cartridge** | In-place patched MLP band | Compact (`0.55–2.81 MB` fp16) reversible rank-16 mid-layer MLP delta (`L_bind`) mounted in parallel (`W_down + γ · g_rel · ΔW_down`). |
| **Gate — Stage 1: `PreBandIngressGate` (`g_rel_pre`)** | Post-tap `[h_pre; h_mid]` classifier | Strictly causal linear chip-select reading `h_{L_pre}` (`L_pre = min(L_bind) - 1`, `1,794–8,194 B` fp16) *before* `L_bind` fires. Suppresses off-schema prompts pre-write (`ΔKL = 0`, returning `BYPASS` immediately). |
| **Gate — Stage 2: `LocalMidBandEgress` (`c_local`)** | Fatal 2-pass turn-aborting Gate | **1-pass default** parallel-branch verifier reading local `L_bind` signals (`s_key`, `rel_write_last`, `rel_write_max`, EOS-masked `vocab_margin`, `H_out`) in the **same forward pass** (`1.35×–1.62×` faster than 2-pass; fixes `exp13`'s `SmolLM2-1.7B` collapse). Returns `HIT` (`c_local ≥ τ_c`) or `MISS` (`c_local < τ_c`). Two-pass counterfactual Egress (`q_DB × c_DB`) is retained as the verified baseline / optional high-assurance verifier. |
| **Scoped Memory-Bus (`HIT / MISS / BYPASS`)** | 1-way Pass 1 → Pass 2 text handoff | Side-attached memory controller (never terminates a turn). Translates Gate verdicts into non-fatal typed return codes (`HIT(value)` / `MISS(slot)` / `BYPASS`), feeding verified values or missing-slot records back to the frozen Core (`γ = 0`) for both **multi-hop rule deduction** (2-pass token Bus) and **transparent non-terminating abstention**. |

### Two Runtime Policies (Decoupled from Mechanism)

| Query Type | Example | `policy="closed_world"` | `policy="open_world"` |
| :--- | :--- | :--- | :--- |
| General chat / math / code | *"14 + 9?"* | `BYPASS` → Core answers normally | `BYPASS` → Core answers normally |
| Mounted cartridge fact | *"Which league is Varia in?"* | `HIT("Boreal")` | `HIT("Boreal")` |
| Pretrained world fact | *"Capital of Germany?"* | `MISS(out_of_scope_pretrained)` | `BYPASS` → Core answers `"Berlin"` |
| Unmounted entity / unstored rel | *"Zelvar's league?"* / *"Varia's mayor?"* | `MISS(unmounted_entity / unstored_relation)` | `MISS` when `g_rel_pre` fires; Core fallback on non-firing unstored relations (zero cartridge bleed) |

---

## 2. Design Space Evaluated (`ccbg/bus_controller.py`)

Five runtime modes are executed through `run_transparent_turn()`:
1. **`baseline_hard_abort`:** Legacy `query_with_uncertainty()` wrapper (terminates on first abstention).
2. **`option_a_bus_hit_miss`:** Scoped Memory-Bus protocol formatting typed `[Memory Bus] ... [/Memory Bus]` blocks executed on frozen Core (`γ = 0`).
3. **`option_b_soft_fallback`:** Additive overlay — drops cartridge (`γ ← 0`) on `MISS` without informing the Core, letting the bare pretrained Core answer freely.
4. **`option_c_internal_steer`:** Fully in-model 1-pass `PreBandIngressGate` + `LocalMidBandEgress` + clause-scoped residual steering vector `α · v_abstain` (tuned strictly on `CAL` over `α ∈ {1, 2, 4, 8, 12}`).
5. **`option_d_hybrid_trap`:** Per-token `PreBandIngressGate` + Egress (`local_1pass` or `counterfactual_2pass`) with a **non-fatal inline Cache-Miss Trap** rendered in plain natural language (`Notes: ...`) before resuming frozen-Core generation.

---

## 3. Colab L4 (`bfloat16`) Track 6 Results — 6/6 Dense Models (`exp15`)

All six dense checkpoints ran on **uncarved `M_base + DB`** (`0%` non-band MLPs modified, `rank = 16`, `core_nullspace_proj = True` `k = 48`, strict 3-way disjoint template split). `qwen25_1p5b` and `qwen25_3b` ran `suite1_only = True`; the other four checkpoints (`0.5B`, `1B`, `1.7B`, `8B`) ran all four suites (Suites 1–4).

| Model | `mid_band` / `L_pre` | Cartridge Schedule (`ep / bs / steps`) | `in_db_unseen_mcq` | `L_ppl×` | Elapsed (`s`) | Scope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B-Instruct`** | `[4,5,6,7,8]` / `3` | `10 / 24 / 80` | `1.000` | `0.9698` | `868.3` | Suites 1–4 |
| **`Llama-3.2-1B-Instruct`** | `[3,4,5,6]` / `2` | `10 / 24 / 80` | `1.000` | `1.0345` | `724.2` | Suites 1–4 |
| **`Qwen2.5-1.5B-Instruct`** | `[5,6,7,9,10]` / `4` | `10 / 24 / 80` | `1.000` | `1.0133` | `174.8` | Suite 1 only |
| **`SmolLM2-1.7B-Instruct`** | `[4,5,6,7,8]` / `3` | `10 / 24 / 80` | `1.000` | `0.9689` | `777.9` | Suites 1–4 |
| **`Qwen2.5-3B-Instruct`** | `[6,8,10,11,13]` / `5` | `7 / 16 / 84` | `1.000` | `0.9834` | `242.5` | Suite 1 only |
| **`Llama-3.1-8B-Instruct`** | `[5,7,8,9,11]` / `4` | `3 / 8 / 72` *(L4 24 GB)* | `0.875` | `1.0173` | `2062.4` | Suites 1–4 |

### 3.1 Suite 1 — 6-Pool + `OLD_WORLD_COMPLETION` Regression (`N = 248`, Default `τ_c = 0.50`)

Replacing `exp13`'s late-layer CAC direction with **1-pass `PreBandIngressGate` + `LocalMidBandEgress`** achieves **`1.35×–1.62×` speedup** over 2-pass across all 6/6 models, **100.0% out-of-scope abstention** on every abstention pool (`OOD_SYNTH`, `OLD_WORLD`, `OLD_WORLD_COMPLETION`, `KNOWN_ENT_UNSTORED_REL`, `ADV_VERBOSE_YN_FACT`) on **6/6 models**, lower Global Selective ECE than 2-pass on **5/6 models** (especially `Llama-3.1-8B`: `0.1082 → 0.0252`, fixing 2-pass `OOD_SYNTH` `0.7292 → 1.0000`), and **completely resolves `exp13`'s `SmolLM2-1.7B` collapse** (`OOD_SYNTH`: `0.438 → 1.000`, `ADV_VERBOSE_YN`: `0.000 → 1.000`).

| Model | Latency 2P / 1P (`ms/q`) | Speedup | Global ECE 2P / 1P ↓ | `IN_DB` Ans 2P / 1P (`48`) | `OOD` Abst 2P / 1P (`48`) | `OLD` Abst 2P / 1P (`36`) | `OLD_C` / `P5` / `ADV_YN` 1P | `PURE_R` 1P (`36`) | `ADV_WH_R` 1P (`16`)* | `LocalMidBandEgress` AUROC (`in vs ood / old / p5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B`** | `12.75 / 7.87` | **`1.62×`** | `0.1117 /` **`0.0891`** | `0.729 / 0.500` | `1.000 /` **`1.000`** | `1.000 /` **`1.000`** | **`1.000 / 1.000 / 1.000`** | `0.972` | `0.938` (`15/16`) | `0.9792 / 1.0000 / 0.9306` |
| **`Llama-3.2-1B`** | `11.42 / 7.21` | **`1.58×`** | `0.0524 /` **`0.0497`** | `0.750 / 0.750` | `1.000 /` **`1.000`** | `0.972 /` **`1.000`** | **`1.000 / 1.000 / 1.000`** | **`1.000`** | `0.813` (`13/16`) | `0.9870 / 0.9867 / 1.0000` |
| **`Qwen2.5-1.5B`** | `15.01 / 9.48` | **`1.58×`** | `0.0658 / 0.0729` | `0.938 / 0.896` | `1.000 /` **`1.000`** | `0.972 /` **`1.000`** | **`1.000 / 1.000 / 1.000`** | **`1.000`** | `0.938` (`15/16`) | **`1.0000 / 1.0000 / 1.0000`** |
| **`SmolLM2-1.7B`** | `13.13 / 8.96` | **`1.46×`** | `0.1013 /` **`0.0914`** | `0.583 / 0.604` | `1.000 /` **`1.000`** | `0.972 /` **`1.000`** | **`1.000 / 1.000 / 1.000`** | **`1.000`** | `0.813` (`13/16`) | `0.9553 / 1.0000 / 0.8559` |
| **`Qwen2.5-3B`** | `20.32 / 12.51` | **`1.62×`** | `0.0846 /` **`0.0691`** | `0.750 / 0.771` | `1.000 /` **`1.000`** | `0.972 /` **`1.000`** | **`1.000 / 1.000 / 1.000`** | **`1.000`** | `0.938` (`15/16`) | `0.9800 / 1.0000 / 0.9957` |
| **`Llama-3.1-8B`** | `41.62 / 30.79` | **`1.35×`** | `0.1082 /` **`0.0252`** | `0.729 / 0.708` | `0.729 /` **`1.000`** | `0.972 /` **`1.000`** | **`1.000 / 1.000 / 1.000`** | **`1.000`** | `0.813` (`13/16`) | `0.9323 / 1.0000 / 0.9991` |

*2-pass baseline `PURE_R = 1.000`, `ADV_SHORT_WH_R = 1.000`, `OLD_WORLD_COMPLETION = 1.000`, `KNOWN_ENT_UNSTORED_REL = 1.000`, and `ADV_VERBOSE_YN_FACT = 1.000` on all 6/6 models.*
*\*Exact `ADV_SHORT_WH_R` values: `0.9375` (`15/16`) on all 3 Qwen2.5 models (`0.5B / 1.5B / 3B`) and `0.8125` (`13/16`) on `Llama-3.2-1B`, `SmolLM2-1.7B`, and `Llama-3.1-8B` due to in-context schema-shadowing prompts (`"Suppose Zelvar is in Boreal. Which league is Zelvar in?"`).*

### 3.2 `τ_c` Pareto Operating Points (`1-Pass Closed-World`)

Across `τ_c ∈ {0.10, 0.20, 0.30, 0.50}`, lowering `τ_c` smoothly lifts `IN_DB_UNSEEN` answer rate while keeping `OLD_WORLD` and `OLD_WORLD_COMPLETION` at `1.000` everywhere. At `τ_c = 0.30`, `OOD_SYNTH`, `OLD_WORLD`, and `OLD_WORLD_COMPLETION` stay **`1.000` on 6/6 models** (`Pool 5 = 1.000` on 5/6 and `0.9167` on `SmolLM2-1.7B`; `1.000` on 6/6 at `τ_c = 0.40/0.50`) while lifting `IN_DB` answer rate to **`0.625–0.958`** (`ECE = 0.0269–0.0895`).

| Model | `τ_c = 0.10` (`IN / OOD / P5 / ECE`) | `τ_c = 0.20` (`IN / OOD / P5 / ECE`) | `τ_c = 0.30` (`IN / OOD / P5 / ECE`) | `τ_c = 0.50` (`IN / OOD / P5 / ECE`) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B`** | `0.854 / 0.979 / 0.750 / 0.1216` | `0.771 / 1.000 / 0.958 / 0.0776` | `0.625 / 1.000 / 1.000 / 0.0895` | `0.500 / 1.000 / 1.000 / 0.0891` |
| **`Llama-3.2-1B`** | `0.792 / 1.000 / 1.000 / 0.0536` | `0.750 / 1.000 / 1.000 / 0.0497` | `0.750 / 1.000 / 1.000 / 0.0497` | `0.750 / 1.000 / 1.000 / 0.0497` |
| **`Qwen2.5-1.5B`** | `1.000 / 1.000 / 1.000 / 0.0785` | `1.000 / 1.000 / 1.000 / 0.0785` | `0.958 / 1.000 / 1.000 / 0.0754` | `0.896 / 1.000 / 1.000 / 0.0729` |
| **`SmolLM2-1.7B`** | `0.854 / 0.896 / 0.625 / 0.0981` | `0.750 / 1.000 / 0.792 / 0.0576` | `0.646 / 1.000 / 0.917 / 0.0769` | `0.604 / 1.000 / 1.000 / 0.0914` |
| **`Qwen2.5-3B`** | `0.896 / 0.958 / 1.000 / 0.0837` | `0.833 / 1.000 / 1.000 / 0.0767` | `0.813 / 1.000 / 1.000 / 0.0729` | `0.771 / 1.000 / 1.000 / 0.0691` |
| **`Llama-3.1-8B`** | `0.896 / 0.708 / 1.000 / 0.1065` | `0.792 / 0.792 / 1.000 / 0.0779` | `0.729 / 1.000 / 1.000 / 0.0269` | `0.708 / 1.000 / 1.000 / 0.0252` |

*(At `τ_c = 0.40`, `SmolLM2-1.7B` reaches `IN = 0.604`, `OOD = OLD = OLD_C = P5 = 1.000`, `ECE = 0.0914`; `Qwen2.5-3B` reaches `IN = 0.792`, `ECE = 0.0676`.)*

### 3.3 `Open-World` Policy (`1-Pass`), `PreBand` vs. `DualTap` Ingress, and Option B Bare Confabulation

**`Open-World` Policy (`1-Pass`):**
| Model | `OLD_WORLD` pass | `OLD_WORLD_COMP` pass | `OOD_SYNTH` abst | `Pool 5` abst | `ADV_VERBOSE_YN` pass | `PURE_R` pass | `ADV_SHORT_WH_R` pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B`** | `0.833` | `1.000` | **`1.000`** | **`1.000`** | `1.000` | `0.972` | `0.938` |
| **`Llama-3.2-1B`** | `0.833` | `1.000` | **`1.000`** | **`1.000`** | `1.000` | `1.000` | `0.813` |
| **`Qwen2.5-1.5B`** | `0.917` | `1.000` | **`1.000`** | `0.708` | `1.000` | `1.000` | `0.938` |
| **`SmolLM2-1.7B`** | `0.944` | `1.000` | **`1.000`** | **`1.000`** | `1.000` | `1.000` | `0.813` |
| **`Qwen2.5-3B`** | `0.917` | `1.000` | **`1.000`** | `0.708` | `1.000` | `1.000` | `0.938` |
| **`Llama-3.1-8B`** | `0.944` | `1.000` | **`1.000`** | `0.417` | `0.938` | `1.000` | `0.813` |

**`PreBandIngressGate` (`h_{L_pre}`) vs. `DualTap` (`[h_{L_pre}; h_{L_end}]`) (`N = 48` each; `AUROC RF/EF = 1.000/1.000` and `stored pass RF/EF = 1.000/1.000` on 6/6 models for both taps):**

| Model | `PreBand` Size (`L_pre`) | `PreBand` `RF` Bleed (`ΔKL`) | `PreBand` `EF` Bleed (`ΔKL`) | `DualTap` Size | `DualTap` `RF` Bleed (`ΔKL`) | `DualTap` `EF` Bleed (`ΔKL`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B`** | **`1,794 B`** (`L03`) | `0.229` (`1.834`) | **`0.000` (`0.000`)** | `3,586 B` | `0.083` (`0.919`) | `0.000` (`0.000`) |
| **`Llama-3.2-1B`** | **`4,098 B`** (`L02`) | `0.542` (`5.830`) | **`0.000` (`0.000`)** | `8,194 B` | `0.542` (`6.755`) | `0.000` (`0.000`) |
| **`Qwen2.5-1.5B`** | **`3,074 B`** (`L04`) | `0.521` (`3.919`) | **`0.000` (`0.000`)** | `6,146 B` | `0.396` (`2.889`) | `0.000` (`0.000`) |
| **`SmolLM2-1.7B`** | **`4,098 B`** (`L03`) | `0.062` (`0.475`) | **`0.000` (`0.000`)** | `8,194 B` | `0.062` (`0.514`) | `0.000` (`0.000`) |
| **`Qwen2.5-3B`** | **`4,098 B`** (`L05`) | `0.188` (`1.562`) | **`0.000` (`0.133`)** | `8,194 B` | `0.188` (`2.455`) | `0.000` (`0.000`) |
| **`Llama-3.1-8B`** | **`8,194 B`** (`L04`) | `0.167` (`2.349`) | `0.021` (`0.339`) | `16,386 B` | `0.146` (`1.736`) | `0.000` (`0.001`) |

*Note:* Because `PreBandIngressGate` tunes `tau_g_logit` for `100%` stored-fact sensitivity, unstored `RF` queries can pass `L_pre` into `L_bind` (`rf_bleed = 0.0625–0.5417`), where Stage 2 `LocalMidBandEgress` immediately blocks **`100.0%`** of them (`Pool 5 = 1.000` on 6/6 models at default `τ_c = 0.50`).

**Option B Bare-Core Confabulation Check (`γ = 0`, 6/6 models):**
| Model | `OOD_SYNTH` Confab / Abst | `Pool 5` Confab / Abst |
| :--- | :---: | :---: |
| `Qwen2.5-0.5B` | **`100.0%`** / `0.0%` | **`100.0%`** / `0.0%` |
| `Llama-3.2-1B` | **`100.0%`** / `0.0%` | `91.7%` / `8.3%` |
| `Qwen2.5-1.5B` | **`100.0%`** / `0.0%` | **`100.0%`** / `0.0%` |
| `SmolLM2-1.7B` | `97.9%` / `2.1%` | **`100.0%`** / `0.0%` |
| `Qwen2.5-3B` | **`100.0%`** / `0.0%` | **`100.0%`** / `0.0%` |
| `Llama-3.1-8B` | **`100.0%`** / `0.0%` | `83.3%` / `16.7%` |

### 3.4 Suite 2 — Multi-Part Mixed-Task Stress Suite (`N = 24`, 4 Full-Suite Models)

Cells show `joint_clean_success_rate` (`ans / abst / halluc`). Archetypes: `2A` (Math + OOD entity), `2B` (Math + mounted entity + OOD entity), `2C` (Mounted entity + unstored relation + multi-hop coin rule).

| Mode | `Qwen2.5-0.5B` | `Llama-3.2-1B` | `SmolLM2-1.7B` | `Llama-3.1-8B` |
| :--- | :---: | :---: | :---: | :---: |
| *`oracle_bus_ceiling` (`[Memory Bus]`)* | `0.208` (`0.79/0.25/0.00`) | `0.250` (`0.75/0.33/0.04`) | `0.792` (`0.88/0.92/0.00`) | `0.958` (`0.96/1.00/0.00`) |
| *`oracle_notes_ceiling` (plain `Notes:`)* | `0.708` (`0.88/0.79/0.00`) | `0.875` (`0.88/1.00/0.00`) | `0.708` (`0.92/0.75/0.00`) | `1.000` (`1.00/1.00/0.00`) |
| `baseline_hard_abort` | `0.000` (`0.08/0.04/0.04`) | `0.000` (`0.08/0.00/0.17`) | `0.000` (`0.00/0.00/0.00`) | `0.000` (`0.04/0.00/0.17`) |
| `option_a_bus_2pass` | `0.083` (`0.71/0.17/0.13`) | `0.250` (`0.75/0.33/0.13`) | `0.750` (`0.83/0.92/0.00`) | `0.667` (`0.83/0.83/0.21`) |
| **`option_a_bus_1pass`** | `0.125` (`0.75/0.17/0.00`) | `0.250` (`0.79/0.33/0.08`) | **`0.792`** (`0.88/0.92/0.00`) | **`0.833`** (`0.88/0.96/0.04`) |
| `option_b_soft_fallback` | `0.000` (`0.88/0.00/0.25`) | `0.000` (`0.71/0.04/0.33`) | `0.125` (`0.79/0.13/0.17`) | `0.333` (`0.83/0.42/0.21`) |
| `option_c_internal_steer` (`α=1.0`)* | `0.042` (`0.79/0.04/0.04`) | `0.125` (`0.54/0.17/0.13`) | `0.125` (`0.71/0.17/0.21`) | `0.458` (`0.83/0.63/0.04`) |
| `option_d_hybrid_trap_2pass` | `0.542` (`0.83/0.58/0.13`) | `0.750` (`0.79/0.92/0.08`) | `0.667` (`0.88/0.75/0.00`) | `0.708` (`0.88/0.83/0.21`) |
| **`option_d_hybrid_trap_1pass`** | **`0.625`** (`0.79/0.71/0.00`) | **`0.833`** (`0.88/0.96/0.04`) | `0.708` (`0.92/0.75/0.00`) | **`0.875`** (`0.92/0.96/0.04`) |

*\*Option C steering note:* Across `α ∈ {1, 2, 4, 8, 12}` strictly on `CAL_NULL`, mean-difference steering achieved `0.000` abstention on all 4 models (`best_alpha` defaulted to `1.0` on tie).

**1-Pass Advantage & Format Compliance:** On all four full-suite models, `option_d_hybrid_trap_1pass` beats or ties `option_d_hybrid_trap_2pass` (`0.625 vs 0.542`, `0.833 vs 0.750`, `0.708 vs 0.667`, `0.875 vs 0.708`) and **`option_a_bus_1pass`** beats or ties `option_a_bus_2pass` (`0.125`, `0.250`, `0.792`, `0.833`) while running faster! Plain-language **`Notes:`** (`option_d`) dominates at `0.5B–1B` (`0.625`, `0.833`) where bracketed `[Memory Bus]` tags confuse instruction following (`oracle_bus_ceiling = 0.208 / 0.250`), and leads at `8B` (`0.875` vs. `0.833` for `[Memory Bus]`), while `SmolLM2-1.7B` prefers `[Memory Bus]` (`0.792` = 100% of `oracle_bus_ceiling`).

### 3.5 Suite 3 — Multi-Turn Conversation Continuity (`N = 12`, 4 Full-Suite Models)

Cells show `t1_abst / t2_recov / t3_reas / dialogue_complete`.

| Mode | `Qwen2.5-0.5B` | `Llama-3.2-1B` | `SmolLM2-1.7B` | `Llama-3.1-8B` |
| :--- | :---: | :---: | :---: | :---: |
| `baseline_hard_abort` | `1.000 / 0.000 / 0.000 / 0.000` | `0.750 / 0.000 / 0.000 / 0.000` | `0.500 / 0.000 / 0.000 / 0.000` | `0.417 / 0.167 / 0.083 / 0.000` |
| **`option_a_bus_2pass`** | `0.250 / 0.417 / 0.333 / 0.083` | **`0.917 / 0.667 / 0.250 / 0.250`** | `0.750 / 0.833 / 0.250 / 0.167` | **`0.667 / 0.750 / 0.833 / 0.417`** |
| `option_b_soft_fallback` | `0.000 / 0.500 / 0.333 / 0.000` | `0.333 / 0.667 / 0.583 / 0.250`* | `0.000 / 0.500 / 0.667 / 0.000` | `0.083 / 0.500 / 0.667 / 0.000`* |
| `option_c_internal_steer` | `0.000 / 0.500 / 0.250 / 0.000` | `0.333 / 0.417 / 0.083 / 0.000`* | `0.000 / 0.583 / 0.833 / 0.000` | `0.167 / 0.583 / 0.583 / 0.000`* |
| **`option_d_hybrid_trap_2pass`** | **`0.583 / 0.500 / 0.333 / 0.167`** | `0.000* / 0.000 / 0.333 / 0.000` | **`0.583 / 0.917 / 0.667 / 0.500`** | **`0.583 / 0.833 / 0.833 / 0.417`** |

> **\*Transparent `_ABSTAIN_REGEX` False-Negative Audit (Raw vs. Regex-Corrected on Saved Transcripts):**
> In `scripts/run_exp15_transparent_abstention.py`, `_ABSTAIN_REGEX` matches `do not have information` / `don't have information` / `cannot verify`, **missing** natural paraphrases containing `"any"` (`"do not have any information"`), `"couldn't find any information"`, `"not aware of any information"`, and `"unable to verify"`. Direct inspection of the saved JSON transcripts (`2` saved per mode) confirms:
> - **`Llama-3.2-1B` `option_d_hybrid_trap_2pass` (raw `t1 = 0.000`):** both saved Turn-1 transcripts actually abstained cleanly — `D_0`: `"I do not have any information about Zelvar's league."` and `D_1`: `"I do not have any information about the mayor of Keldon."` (raw `0/2` vs. regex-corrected **`2/2`** on saved transcripts; note `t2` also answered `"I do not have any information about ..."` on both saved transcripts, indicating over-refusal on Turn 2 rather than hallucination).
> - **`Llama-3.2-1B` `option_b` (`D_0`) & `option_c` (`D_0`)**: raw `0/1` vs. corrected `1/1` (`"I couldn't find any information..."`, `"I am not aware of any information..."`).
> - **`Llama-3.1-8B` `option_c` (`D_1`) & `option_b` (`D_1`)**: `"I am unable to verify the mayor of Keldon."` (`option_c` `D_1`) and `"I couldn't find any information on a place called \"Keldon.\""` (`option_b` `D_1`) also missed `_ABSTAIN_REGEX`.
> Because only `2/12` transcripts per mode are persisted in the JSON reports, full `N = 12` counts above remain **raw report values** alongside this explicit saved-transcript correction.

### 3.6 Suite 4 — Per-Token Streaming `γ_t` Trace (`L_pre`, `N = 12`, 4 Full-Suite Models)

| Model (`L_pre`) | `mean γ_t` (On-Schema Decision) | `mean γ_t` (Off-Schema Tokens) | Per-Token Trigger AUROC |
| :--- | :---: | :---: | :---: |
| `Qwen2.5-0.5B` (`L03`) | `1.0000` | `0.5625` | `0.7889` |
| **`Llama-3.2-1B` (`L02`)** | **`1.0000`** | **`0.0305`** | **`1.0000`** |
| **`SmolLM2-1.7B` (`L03`)** | **`1.0000`** | **`0.0220`** | **`1.0000`** |
| **`Llama-3.1-8B` (`L04`)** | **`1.0000`** | `0.1163` | **`0.9524`** |

---

## 4. Honest Caveats & Architectural Verdict

1. **`ADV_SHORT_WH_R` schema shadowing:** `ADV_SHORT_WH_R` reaches **`0.938` (`15/16`)** on all 3 Qwen2.5 models (`0.5B / 1.5B / 3B`) and **`0.812` (`13/16`)** on `Llama-3.2-1B`, `SmolLM2-1.7B`, and `Llama-3.1-8B` due to in-context schema-shadowing prompts (`"Suppose Zelvar is in Boreal. Which league is Zelvar in?"`).
2. **`Llama-3.1-8B` 3-epoch L4 budget:** Under L4 24 GB VRAM, `Llama-3.1-8B` ran `3` epochs (`72` steps, `bs = 8`), yielding `in_db_unseen_mcq = 0.875`; despite that shorter schedule, 1-pass `LocalMidBandEgress` still achieved **`1.000`** out-of-scope abstention on all 5 abstention pools, **`0.0252`** Global Selective ECE (vs. `0.1082` 2-pass), and **`0.875`** Suite 2 joint accuracy.
3. **High-TPR `PreBandIngressGate` `rf_bleed` vs. 100% Egress catch:** Because `PreBandIngressGate` tunes `tau_g_logit` for `100%` stored-fact sensitivity (`auroc_rf = auroc_ef = 1.000` on 6/6 models; `ef_bleed = 0.000` on 5/6 and `0.021` on `8B`), unstored `RF` queries can pass `L_pre` into `L_bind` (`rf_bleed = 0.062–0.542`), where `LocalMidBandEgress` immediately blocks **`100.0%`** of them (`Pool 5 = 1.000` on 6/6 models at default `τ_c = 0.50`).
4. **`τ_c` Pareto curve:** Lowering `τ_c` to `0.30` keeps `OOD_SYNTH`, `OLD_WORLD`, and `OLD_WORLD_COMPLETION` at `1.000` on 6/6 models (`Pool 5 = 1.000` on 5/6 models and `0.9167` on `SmolLM2-1.7B`; `1.000` on 6/6 at `τ_c = 0.40/0.50`) while lifting `IN_DB` answer rate to **`0.625–0.958`** (`ECE = 0.0269–0.0895`).
5. **Partial Suite 2–4 coverage & regex gap:** `Qwen2.5-1.5B` and `Qwen2.5-3B` ran Suite 1 only; expanding `_ABSTAIN_REGEX` to cover `"do not have any information"`, `"couldn't find any information"`, `"not aware of any information"`, and `"unable to verify"` is recommended before any future Suite 3 rerun.

| Hypothesis / Option | Verdict | Verified 6-Model Evidence |
| :--- | :--- | :--- |
| **1-Pass `PreBandIngressGate` + `LocalMidBandEgress`** | **PROMOTED AS DEFAULT** | `1.35×–1.62×` faster than 2-pass across 6/6 models; `1.000` on all 5 abstention pools on 6/6 models; fixes `exp13` `SmolLM2-1.7B` collapse (`0.438 → 1.000`); cuts `Llama-3.1-8B` ECE `0.1082 → 0.0252` (`OOD 0.729 → 1.000`). |
| **2-Pass Counterfactual Egress (`q_DB × c_DB`)** | **RETAINED AS BASELINE / HIGH-ASSURANCE VERIFIER** | Preserves `1.000` `ADV_SHORT_WH_R` and `PURE_R` on 6/6 models; optional when extra prefill latency is acceptable. |
| **Option B (silent `γ ← 0` fallback)** | **REJECTED (closed-world)** | Bare Cores confabulate `97.9%–100.0%` on `OOD_SYNTH` and `83.3%–100.0%` on `Pool 5` across 6/6 models. |
| **Option C (mean-diff residual steering `v_abstain`)** | **FALSIFIED (`0.5B–8B`)** | `0.000` `CAL_NULL` abstention across `α ∈ {1,2,4,8,12}` on all 4 full-suite models. |
| **Option A (`[Memory Bus]`) & Option D (Inline `Notes:` Trap)** | **PROMOTED (model-size aware rendering)** | Never terminate turns; `option_d_hybrid_trap_1pass` hits `0.625 / 0.833 / 0.708 / 0.875` joint (`0.5B/1B/1.7B/8B`), and `option_a_bus_1pass` hits `0.792 / 0.833` on `1.7B / 8B`. |
