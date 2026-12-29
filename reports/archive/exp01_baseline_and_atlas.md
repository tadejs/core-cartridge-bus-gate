# Experiment 01 — Baseline Screening & Activation Atlas (`Qwen2.5-0.5B-Instruct`)

## 1. Model Selection & Zero-Overlap Verification

All six benchmark splits passed strict zero-overlap auditing (`F: 36/36`, `R: 36/36`, `C_cons: 36/36`, `C_conf: 36/36`, `L: 12/12` paragraphs with 0 4-gram overlap, `W_synth`: 0 rule keyword leaks).

| Model | Pretrain Family | Arch | Params | `F_acc` | `R_acc` | `C_cons` | `C_conf` | `L_ppl` | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | Qwen2.5 | 24L, d=896, GQA 14/2 | 494M | 0.917 | 0.833 | 1.000 | 1.000* | 77.0 | **Model 1** |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | FineWeb / SmolLM2 | 32L, d=960, GQA 15/5 | 362M | 0.806 | 0.444 | 1.000 | 0.875 | 178.6 | Rejected (`R < 0.65`) |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | FineWeb / SmolLM2 | 24L, d=2048, MHA 32/32 | 1.71B | 0.944 | 0.667 | 1.000 | 0.972 | 58.3 | **Model 2** |

*\*On `Qwen2.5-0.5B-Instruct`, log-prob scoring on `C_conf` saturated at `1.000`, yet **chat-templated greedy generation still suffered parametric override** (`"The capital of Germany is Berlin."` when the note explicitly stated `"Kalon"`).*

---

## 2. Part (1) Activation Atlas Findings (`Qwen2.5-0.5B-Instruct`)

Figures: [exp01_atlas_qwen25_05b.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_qwen25_05b.png) | [exp01_atlas_qwen25_05b_overlap.png](file:///home/tadej/workspace/reasoning-core/reports/figures/exp01_atlas_qwen25_05b_overlap.png)

### Key Discovery A — Sharp Two-Stage Phase Transition at Layer 20 (`L20 → L21–23`)
1. **Spectral Effective Rank (`erank_mlp`)**: Through `L00–L19`, `F` stays flat around `6.3–8.5` and `R` around `4.1–6.6`. At **`L20–L22`**, `F` **explodes to `18.5`** while `R` stays compact (`6.1–7.5`) — indicating high-dimensional entity-specific factual output vectors in late readout MLPs.
2. **Matched-Frequency Firing Entropy (`H(R) − H(F)`)**: Across **early/mid layers `L00–L19`**, `H(R) − H(F)` is **negative (`−0.02` to `−0.10`)** — `F` queries share broad entity-retrieval formatting while `R` follows tighter procedural templates. At **`L21–L23`**, the sign **flips violently to `+0.28`** (pooled matched-frequency Welch `t = −6.99`, `p = 3.08 × 10⁻¹²`): in late layers, individual `F`-selective MLP channels fire **far more narrowly** (entity-specific value lookup!) than `R`-selective channels.

### Key Discovery B — Linear & Conflict/Arbitration Probes (Held-Out `CAL → EVAL`)
- **`R vs F` (MLP)**: `AUROC = 1.000` across all 24 layers (even with identical `Question: ... \nAnswer:` wrappers!).
- **`C_conf vs C_cons` (Conflict / Arbitration Gate)**: Rises from `0.86` at `L00–L02` to **`1.000` at `L11` (Attn) and `L13` (MLP)**, staying near `1.000` through `L19`, then falling in late readout (`0.76` Attn at `L23`). This cleanly matches **Formalism $F_4$ (`P4.1`)**: conflict detection/arbitration peaks in mid-to-upper attention and MLP blocks.

### Key Discovery C — Causal Ablation & Attention Purity Law (`CAL` Split)
Base `CAL`: `F=0.861`, `R=0.722`, `C_conf=0.972`, `L_ppl=61.68`.

| Window | MLP `ΔF` | MLP `ΔR` | MLP `ΔC_conf` | MLP `ppl×` | Attn `ΔF` | Attn `ΔR` | Attn `ΔC_conf` | Attn `ppl×` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `[0, 1, 2]` | −0.306 | −0.306 | −0.778 | 31473 | −0.556 | −0.389 | −0.583 | 4377 |
| `[2, 3, 4]` | −0.417 | −0.333 | −0.639 | 72.4 | −0.056 | −0.139 | 0.000 | 1.54 |
| `[6, 7, 8]` | +0.028 | −0.194 | −0.444 | 2.27 | 0.000 | −0.306 | −0.083 | 1.55 |
| `[8, 9, 10]` | −0.028 | −0.333 | −0.361 | 1.43 | −0.056 | −0.389 | −0.167 | 1.53 |
| `[10, 11, 12]` | 0.000 | −0.222 | −0.028 | 1.27 | −0.028 | −0.278 | −0.083 | 1.24 |
| `[12, 13, 14]` | 0.000 | −0.167 | −0.167 | 1.26 | 0.000 | −0.333 | −0.139 | 1.45 |
| `[14, 15, 16]` | −0.028 | −0.250 | 0.000 | 1.62 | −0.028 | −0.361 | **−0.500** | 1.25 |
| **`[16, 17, 18]`** | **−0.139** | −0.278 | −0.083 | **1.93** | **+0.028** | **−0.361** | **−0.611** | 1.34 |
| **`[20, 21, 22]`** | **−0.194** | −0.278 | −0.194 | 6.26 | **−0.389** | −0.139 | −0.361 | 1.54 |

- **Empirical correction to naive early-mid assumption**: In `Qwen2.5-0.5B-Instruct`, zeroing entire **mid-layer** MLP blocks (`L10–L14`) barely dents `F` (`ΔF = 0.000`) while hurting `R` (`−0.17 to −0.22`)! Parametric `F` instead concentrates in **`L16–L22`** (aligned with the `L20–L22` entropy/erank spike!).
- **Strong Attention Purity Law confirmation (`L16–L18`)**: Zeroing MLP hurts `F` (`−0.139`) with mild `C_conf` loss (`−0.083`), while zeroing **Attention** on the *exact same layers* leaves `F` untouched/slightly **higher** (`+0.028`) while catastrophically destroying **`C_conf` (`−0.611`)** and **`R` (`−0.361`)**!

### Key Discovery D — Subtype Circuit Overlap Matrix (`F5` `P5.1`, Top-10% Pullback MLP)
- **Within-`F` Jaccard** (`F_capital`, `F_element`, `F_general`): **`0.518`** (`0.50–0.54`)
- **Within-`R` Jaccard** (`R_arith`, `R_syll`, `R_order`, `R_bool`): **`0.412`**
  - Logic sub-cluster is tight: `R_syll ↔ R_bool = 0.54`, `R_syll ↔ R_order = 0.44`
  - **`R_arith` is notably separate**: `0.36–0.38` vs other `R` subtypes!
- **Cross-block `R vs F` Jaccard**: **`0.305`** (clearly lower than both within-`F` and within-`R`!)
- **Prose `L` overlap**: `0.12–0.17` with all QA regimes.

### Implications for Exp02
Because naive full-block MLP zeroing hit `R` everywhere (`L00–L22`), pure **depth-only** separation ($F_1$) is **insufficient** in a dense 0.5B model — `Core` and `DB` overlap heavily in depth! We therefore target the empirically validated readout band **`L_DB = [14, 15, 16, 17, 18, 19, 20, 21, 22]`** in Exp02 to test whether **channel-basis ($F_2$)**, **subspace erasure ($F_3$)**, **hybrid ($F_4$)**, or **Library of Circuits ($F_5$)** cleanly separate `F` from `R` and `C_conf` beyond Null $H_0$.
