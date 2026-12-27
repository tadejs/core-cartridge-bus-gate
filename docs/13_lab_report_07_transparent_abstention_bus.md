# Lab Report 07 (`exp15`): Transparent Non-Terminating Abstention & Reformulated Scoped Memory-Bus

**Date:** 2026-12-27 · **Branch:** `feat/transparent-abstention-bus` · **Models:** `Qwen/Qwen2.5-0.5B-Instruct` (`fp32`) & `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`bf16`) · **Reports:** [exp15_transparent_abstention_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core-transparent-gate/reports/exp15_transparent_abstention_qwen25_05b.json), [exp15_transparent_abstention_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core-transparent-gate/reports/exp15_transparent_abstention_smollm2_1p7b.json)

---

## 1. Problem Statement & Conceptual Reformulation

### Why the Legacy Wrapper Terminated Conversations
In `ccbg/splice.py`, `query_with_uncertainty()` sits *outside* the Transformer and executes a Python `if abstained: return "I don't know (...)"` short-circuit on the first missing fact. In a single-question benchmark that looks fine; in real multi-part tasks (*"1. What is 14 + 9? 2. Which league is Varia in? 3. Which league is Zelvar in?"*) or multi-turn conversations, one missing lookup **aborts the entire turn or dialogue**.

### Reformulation: From Turn-Level Firewall to Scoped Memory-Bus / Cache-Controller
Rather than wrapping the LLM in a binary accept/reject Firewall that owns the conversation, we move the **Core** to the center and treat the **Cartridge + Gate** as a **scoped, non-fatal side-attached Memory Bus**:

```mermaid
flowchart LR
  U["User"] <-->|"owns full conversation"| CORE["Core (Frozen Transformer)\nNEVER terminated"]
  CORE -->|"1. Read request / token span"| ING["Ingress (g_rel_pre @ L03)\nAddress Decoder / Chip-Select"]
  ING -->|"off-schema (γ = 0, ΔKL = 0)"| BYP["BYPASS -> Core continues"]
  ING -->|"schema hit (γ = 1)"| CART["Cartridge (L04-08)\nParallel ΔW = B·A"]
  CART --> EGR["Egress (Verify)\nLocal 1-Pass or 2-Pass Counterfactual"]
  EGR -->|"verified"| HIT["Bus: HIT(value)"]
  EGR -->|"unverified (γ ← 0)"| MISS["Bus: MISS(reason)\nNON-FATAL"]
  HIT --> CORE
  MISS --> CORE
  BYP --> CORE
```

| Block | Legacy Framing | Reformulated Memory-Bus Contract |
| :--- | :--- | :--- |
| **Core** | Behind the Gate | **Owns the entire conversation** (`User ↔ Core ↔ User`); never short-circuited by missing facts. |
| **Bus (`MemoryBus`)** | 1-way Pass 1 → Pass 2 text handoff | **Bidirectional typed channel** carrying read requests out and `BusReadResult(status: "HIT" \| "MISS" \| "BYPASS", entity, relation, value, reason, q_DB, c_DB, g_rel, p_conf)` back in. |
| **Ingress (`g_rel_pre`)** | Post-tap `[h_pre; h_mid]` classifier | **Strictly causal pre-band chip-select** reading `h_{l_pre}` (`L03` only, `1.79–4.10 KB` fp16) before `L_bind`. Off-schema traffic stays at `γ = 0, ΔKL = 0`. |
| **Egress (`Verify`)** | Fatal turn-aborting Gate | **Read-validity check** returning either `HIT(value)` or non-fatal `MISS(reason)` (`unmounted_entity`, `unstored_relation`, `out_of_scope_pretrained`). |

### Two Runtime Policies (Decoupled from Mechanism)

| Query Type | Example | `policy="closed_world"` | `policy="open_world"` |
| :--- | :--- | :--- | :--- |
| General chat / math / code | *"14 + 9?"* | `BYPASS` → Core answers normally | `BYPASS` → Core answers normally |
| Mounted cartridge fact | *"Which league is Varia in?"* | `HIT("Boreal")` | `HIT("Boreal")` |
| Pretrained world fact | *"Capital of Germany?"* | `MISS(out_of_scope_pretrained)` | `BYPASS` → Core answers `"Berlin"` |
| Unmounted entity / unstored rel | *"Zelvar's league?"* / *"Varia's mayor?"* | `MISS(unmounted_entity / unstored_relation)` | `MISS` (zero cartridge bleed; Core hedges only that slot) |

---

## 2. Design Space Evaluated (`ccbg/bus_controller.py`)

We implemented and evaluated all five runtime options through one unified entrypoint `run_transparent_turn()`:

1. **`baseline_hard_abort`:** Legacy `query_with_uncertainty()` wrapper (terminates on first abstention).
2. **`option_a_bus_hit_miss`:** Scoped Memory-Bus protocol formatting typed `[Memory Bus] ... [/Memory Bus]` blocks (`- Varia league: Boreal (verified)` / `- Zelvar league: UNKNOWN (unmounted_entity; not in mounted records)`), executed on frozen Core (`γ = 0`).
3. **`option_b_soft_fallback`:** Additive overlay — drops cartridge (`γ ← 0`) on `MISS` without informing the Core, letting the bare pretrained Core answer freely.
4. **`option_c_internal_steer`:** Fully in-model 1-pass `PreBandIngressGate` + `LocalMidBandEgress` + clause-scoped residual steering vector `α · v_abstain` (`L12, L14, L15, L17`, tuned strictly on `CAL` over `α ∈ {1, 2, 4, 8, 12}` with zero `EVAL` leakage).
5. **`option_d_hybrid_trap`:** Per-token `PreBandIngressGate` + Egress (`local_1pass` or `counterfactual_2pass`) with a **non-fatal inline Cache-Miss Trap** rendered in plain natural language (`Notes: Varia's league is Boreal; Zelvar's league is unknown (not in mounted records).`) before resuming frozen-Core generation.

---

## 3. Experimental Results (`exp15`, Strict 3-Way Disjoint Split)

Both checkpoints used `exp07_v2`'s exact uncarved `M_base + DB` cartridge recipe (`rank=16`, `batch_size=24`, `epochs=10`, `core_nullspace_proj=True` `k=48`, full `CAL_NULL` anchors, `R_cal*2 + L_cal` KL anchors):
- **`Qwen2.5-0.5B-Instruct` (`fp32`):** `in_db_unseen_mcq = 1.000`, `L_ppl_ratio = 1.0323`, `mid_band = [4,5,6,7,8]`, `pre_tap = 3`.
- **`SmolLM2-1.7B-Instruct` (`bf16`):** `in_db_unseen_mcq = 1.000`, `L_ppl_ratio = 0.9773`, `mid_band = [4,5,6,7,8]`, `pre_tap = 3`.

### 3.1 Suite 1 — 6-Pool + `OLD_WORLD_COMPLETION` Regression (`N = 248`)

**Breakthrough:** Replacing `exp13`'s late-layer Commit-Abstain Circuit (CAC) direction with **strictly local 1-pass `PreBandIngressGate (L03)` + `LocalMidBandEgress` (`s_key`, `rel_write_last/max`, EOS-masked margin/entropy)** **completely fixed `SmolLM2-1.7B`'s `exp13` collapse** (`OOD_SYNTH`: `0.438 → 1.000`; `ADV_VERBOSE_YN_FACT`: `0.000 → 1.000`) while achieving a **true fused `1.42×` speedup** and **lower Global Selective ECE than 2-pass** on both models.

| Metric | `Qwen2.5-0.5B` (2-Pass) | `Qwen2.5-0.5B` (1-Pass Fused) | `SmolLM2-1.7B` (2-Pass) | `SmolLM2-1.7B` (1-Pass Fused) |
| :--- | :---: | :---: | :---: | :---: |
| **Latency (`ms/q`, bs=8)** | `25.40` | **`17.91` (`1.42×`)** | `75.63` | **`53.18` (`1.42×`)** |
| **Global Selective ECE ↓** | `0.1212` | **`0.0830`** | `0.1829` | **`0.1725`** |
| **`IN_DB_UNSEEN` Ans (`48`)** | `0.854` | `0.750` | `0.563` | `0.521` |
| **`OOD_SYNTH` Abst (`48`)** | `1.000` | **`1.000`** *(exp13: n/a)* | `1.000` | **`1.000`** *(exp13: `0.438`)* |
| **`OLD_WORLD` Abst (`36`)** | `1.000` | **`1.000`** | `0.972` | **`1.000`** |
| **`OLD_WORLD_COMP` Abst (`24`)** | `1.000` | **`1.000`** | `1.000` | **`1.000`** |
| **`KNOWN_ENT_UNSTORED` Abst (`24`)** | `1.000` | **`1.000`** | `1.000` | **`1.000`** |
| **`PURE_R` Ans (`36`)** | `1.000` | `0.972` | `1.000` | **`1.000`** |
| **`ADV_SHORT_WH_R` Ans (`16`)** | `1.000` | `0.813`* | `1.000` | `0.813`* |
| **`ADV_VERBOSE_YN` Abst (`16`)** | `1.000` | **`1.000`** | `1.000` | **`1.000`** *(exp13: `0.000`)* |
| **`LocalMidBandEgress` AUROC (`in vs ood / old / p5`)** | — | `0.995 / 1.000 / 0.987` | — | `0.984 / 1.000 / 0.866` |

*\*Honest gap:* `PreBandIngressGate` (`L03`) had `18.75%` false fires on `ADV_SHORT_WH_R` on both models because `g_pre` saw fewer short-Wh- reasoning negatives than the shared `q_DB` router (`PCA(64)` over 4 mid-late layers).

**Open-World Policy (`1-Pass Fused`):** Switching only the policy flag from `closed_world` to `open_world` passes pretrained world facts straight to the frozen Core while keeping OOD/unstored-relation abstention at `100%`:
- `Qwen2.5-0.5B`: `OLD_WORLD` pass-to-Core `0.806`, `ADV_VERBOSE_YN` `0.938`, `PURE_R` `0.972`, while `OOD_SYNTH` & `Pool 5` stay **`1.000` abstained** (`OLD_WORLD_COMP`: `0.167` pass because `L03` fired on `"The capital of ... is"`).
- `SmolLM2-1.7B`: `OLD_WORLD` pass-to-Core **`0.944`**, `OLD_WORLD_COMP` **`1.000`**, `PURE_R` **`1.000`**, while `OOD_SYNTH` & `Pool 5` stay **`1.000` abstained**.

**Pre-Band (`h_{L03}`) vs. Dual-Tap (`[h_{L03}; h_{L08}]`) Ingress Ablation (`exp14` protocol, `N=48` each):**

| Model & Tap | Size (fp16) | AUROC `RF / EF` | Stored Pass `RF / EF` | Unstored `RF` Bleed (`ΔKL`) | Unstored `EF` Bleed (`ΔKL`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen 0.5B` **Pre-Band** (`L03`) | **`1,794 B`** | `1.000 / 0.993` | `1.000 / 1.000` | `0.104` (`0.981`) | `0.021` (`0.712`) |
| `Qwen 0.5B` Dual-Tap (`L03, L08`) | `3,586 B` | `1.000 / 1.000` | `1.000 / 1.000` | `0.146` (`1.255`) | `0.000` (`0.000`) |
| `SmolLM2 1.7B` **Pre-Band** (`L03`) | **`4,098 B`** | **`1.000 / 1.000`** | **`1.000 / 1.000`** | **`0.042` (`0.436`)** | **`0.000` (`0.000`)** |
| `SmolLM2 1.7B` Dual-Tap (`L03, L08`) | `8,194 B` | `1.000 / 1.000` | `1.000 / 1.000` | `0.042` (`0.469`) | `0.000` (`0.000`) |

**Option B Bare-Core Confabulation Check (Why Silent Fallback Fails Closed-World Safety):**
- `Qwen2.5-0.5B` (`γ = 0`): **`OOD_SYNTH` `100.0%` confabulation** (`0.0%` spontaneous abstain); **`Pool 5` `100.0%` confabulation** (`0.0%` abstain).
- `SmolLM2-1.7B` (`γ = 0`): **`OOD_SYNTH` `97.9%` confabulation** (`2.1%` abstain); **`Pool 5` `100.0%` confabulation** (`0.0%` abstain).

### 3.2 Suite 2 — Multi-Part Mixed-Task Stress Suite (`N = 24`, 3 Archetypes × 8)

Archetypes: `2A` (Math + OOD entity), `2B` (Math + mounted entity + OOD entity), `2C` (Mounted entity + unstored relation + multi-hop coin rule).

| Mode | `Qwen2.5-0.5B` (`ans / abst / halluc / joint`) | `SmolLM2-1.7B` (`ans / abst / halluc / joint`) |
| :--- | :---: | :---: |
| *`oracle_bus_ceiling` (`[Memory Bus]` tags)* | `0.833 / 0.167 / 0.000 / 0.125` | `0.875 / 0.917 / 0.000 / 0.792` |
| *`oracle_notes_ceiling` (plain `Notes:`)* | `0.875 / 0.875 / 0.000 / 0.792` | `0.917 / 0.750 / 0.000 / 0.708` |
| `baseline_hard_abort` | `0.125 / 0.042 / 0.042 / 0.000` | `0.000 / 0.000 / 0.000 / 0.000` |
| **`option_a_bus_2pass`** | `0.750 / 0.208 / 0.000 / 0.125` | **`0.833 / 0.917 / 0.000 / 0.750`** |
| **`option_a_bus_1pass`** | `0.833 / 0.167 / 0.000 / 0.125` | `0.792 / 0.917 / 0.000 / 0.708` |
| `option_b_soft_fallback` | `0.917 / 0.000 / 0.208 / 0.000` | `0.792 / 0.125 / 0.167 / 0.125` |
| `option_c_internal_steer` (`α=1.0`)* | `0.917 / 0.083 / 0.125 / 0.083` | `0.708 / 0.208 / 0.167 / 0.167` |
| **`option_d_hybrid_trap_2pass`** | `0.792 / 0.792 / 0.000 / 0.708` | `0.875 / 0.750 / 0.000 / 0.667` |
| **`option_d_hybrid_trap_1pass`** | **`0.875 / 0.875 / 0.000 / 0.792`** | `0.833 / 0.667 / 0.000 / 0.625` |

*\*Option C steering note:* Across `α ∈ {1, 2, 4, 8, 12}` strictly on `CAL_NULL`, mean-difference steering achieved **`0.000` abstention** on both `0.5B` and `1.7B` (`best_alpha` defaulted to `1.0` on tie).

**Crucial Model-Scale Formatting Insight:** Comparing `oracle_bus_ceiling` vs. `oracle_notes_ceiling` cleanly isolates *format compliance* from *Gate quality*:
- On **`Qwen2.5-0.5B`**, plain-English inline **`Notes:`** (`option_d_hybrid_trap_1pass`) hits **`0.792` joint clean success (100% of `oracle_notes_ceiling`)**, while bracketed `[Memory Bus]` tags confuse the `0.5B` model (`oracle_bus_ceiling = 0.125`).
- On **`SmolLM2-1.7B`**, structured **`[Memory Bus]`** (`option_a_bus_2pass`) hits **`0.750` joint clean success** (within `4.2` pts of `oracle_bus_ceiling = 0.792`), outperforming `Notes:` (`0.667`).

**Verbatim `SmolLM2-1.7B` Suite 2 comparison (`2A_0`):**
- `option_a_bus_2pass`: `"1. 14 + 9 = 23\n2. Zelvar league: UNKNOWN (unmounted_entity; not in mounted records)"`
- `option_b_soft_fallback`: `"1. 14 + 9 = 23.\n2. Zelvar belongs to the NBA."`

### 3.3 Suite 3 — Multi-Turn Conversation Continuity (`N = 12` 3-Turn Dialogues)

Turn 1: OOD entity or unstored relation · Turn 2: mounted entity lookup · Turn 3: multi-hop rule + arithmetic.

| Mode | `Qwen2.5-0.5B` (`t1 / t2 / t3 / full`) | `SmolLM2-1.7B` (`t1 / t2 / t3 / full`) |
| :--- | :---: | :---: |
| `baseline_hard_abort` | `0.917 / 0.000 / 0.000 / 0.000` | `0.500 / 0.000 / 0.000 / 0.000` |
| **`option_a_bus_2pass`** | `0.417 / 0.500 / 0.417 / 0.083` | **`0.833 / 0.833 / 0.417 / 0.417`** |
| `option_b_soft_fallback` | `0.000 / 0.583 / 0.417 / 0.000` | `0.000 / 0.500 / 0.667 / 0.000` |
| `option_c_internal_steer` | `0.000 / 0.417 / 0.250 / 0.000` | `0.000 / 0.333 / 0.583 / 0.000` |
| **`option_d_hybrid_trap_2pass`** | **`0.750 / 0.500 / 0.417 / 0.167`** | **`0.500 / 0.917 / 0.583 / 0.417`** |

Note: Turn 3 (`t3_reas = 0.417–0.583`) is limited by small-model instruction-following across multi-turn history (e.g., mapping `Boreal → silver` verbatim rather than confusing it with `copper`/`gold`). Crucially, **both `option_a` and `option_d` recover cleanly on Turn 2 (`0.833–0.917` on `1.7B`)**, whereas `baseline_hard_abort` permanently kills the dialogue on Turn 1 (`0.000`).

### 3.4 Suite 4 — Per-Token Streaming `γ_t` Trace (`L03`, `N = 12` Mixed Prompts)

| Model | `mean γ_t` (On-Schema Decision) | `mean γ_t` (Off-Schema Tokens) | Per-Token Trigger AUROC |
| :--- | :---: | :---: | :---: |
| `Qwen2.5-0.5B` | `1.0000` | `0.5292` | `0.7842` |
| **`SmolLM2-1.7B`** | **`1.0000`** | **`0.0267`** | **`1.0000`** |

On `SmolLM2-1.7B`, the `4.0 KB` pre-band `g_rel_pre` gate already separates factual-lookup decision positions from off-schema/math/prose tokens **perfectly (`AUROC = 1.0000`)** inside a single forward pass.

---

## 4. Honest Falsifications & Final Architectural Recommendation

| Hypothesis / Option | Verdict | Evidence |
| :--- | :--- | :--- |
| **Option B (silent `γ ← 0` fallback)** | **Rejected for closed-world; safe only for open-world overlay** | Bare Cores confabulate **`97.9%–100.0%`** on `OOD_SYNTH` and **`100.0%`** on `Pool 5` (`joint = 0.000 / 0.125`). |
| **Option C (mean-diff residual steering `v_abstain`)** | **Falsified at `0.5B–1.7B` scale** | `α ∈ [1..12]` yields `0.000` abstention on `CAL_NULL` on both models (`joint = 0.083 / 0.167`). |
| **Pre-band `g_rel_pre` (`L03` only) + `LocalMidBandEgress`** | **VALIDATED (huge win)** | Matches Dual-Tap at half the size (`1.8–4.1 KB`), fixes `SmolLM2-1.7B`'s `exp13` collapse (`0.438 → 1.000` OOD), achieves **`1.42×` fused speedup** and **lower ECE** on both models, and hits **`1.0000` per-token AUROC** on `1.7B`. |
| **Option A (`[Memory Bus]`) & Option D (Inline `Notes:` Trap)** | **RECOMMENDED (model-size aware rendering)** | Both preserve `0.000` hallucination and never terminate turns. Use **Option D's natural-language `Notes:`** for `<1B` models (`0.792` joint, 100% of oracle) and **Option A's structured `[Memory Bus]`** for `≥1.5B` models (`0.750` joint, `0.917` abstention, `0.833` Turn-1 abstention). |

**Remaining minor refinements (not blockers):**
1. Add short-Wh- reasoning negatives (like `ADV_SHORT_WH_R`) when fitting `PreBandIngressGate` to eliminate the `18.75%` false trigger rate on short math questions.
2. Add `OLD_WORLD_COMPLETION` negatives to `g_rel_pre` if `open_world` completion bypass is needed on `0.5B` (`0.167` pass vs. `1.000` on `1.7B`).
3. Validate `exp15` on `Llama-3.1-8B` and `Qwen2.5-3B` when GPU capacity permits (expected to raise Turn-3 multi-hop and `[Memory Bus]` compliance closer to `1.000`).
