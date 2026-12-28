# CCBG Navigation Map: Equations, Diagnostics, Layer Bands & Literature

Reference sheet for working with **Core–Cartridge–Bus–Gate (CCBG)** and navigating causal Transformer knowledge representations.

## 1. Three Core CCBG Equations

### A. Cartridge Compilation Objective & Key Similarity (`s_key`)
On profiled mid-layers `ℓ ∈ L_bind`, freeze the Core and optimize low-rank factors across MLP projections (**default `arch="gate_up_down"`: `gate_proj + up_proj + down_proj`**, 0% attention touched; `up_down` / `down_only` optional via `--arch`), scaled by `sqrt(16 / r) / sqrt(#projs)`:

```text
L = L_val-CE(y_ans + "\n" | x_train)
  + λ_KL  · D_KL(p_core(· | x_prose) || p_spliced(· | x_prose))
  + λ_neg · mean_{ℓ,p} ||ΔW_p^(ℓ) · a_p^(ℓ)(x_neg)||_2^2
```

- **Value-masked CE** supervises only `" " + value + "\n"` so prompt templates are not memorized.
- **KL anchor** evaluates the last `16` tokens across prose and all reasoning subtypes (`ppl× ≈ 1.00`).
- **Negative-relation anchor** suppresses cartridge activation on `(known_entity, unstored_relation)` and `CAL_NULL` prompts.
- **`s_key(x)`** measures cosine similarity between query activation at `ent_pos` and compile-time `K_train` entity activations (never evaluated against itself). For `gate_up_down` / `up_down`, `K_train` is captured at the **pre-MLP residual input `mlp_u`** (dim `d`, `~5.4×` smaller than `d_ff` and invariant to `gate_proj`/`up_proj` edits); `down_only` retains `mlp_act` (dim `d_ff`) for legacy v1 `.pt` compatibility.
- **Iso-param `exp15 minimal3k` (`Qwen2.5-0.5B`, `N=3,072`, `518,400` params):** `gate_up_down (r=6)` reaches **`0.686`** unseen recall vs `up_down (r=9)` `0.568` vs `down_only (r=18)` `0.211` (**+47.6 pp**, `1.0065×` ungated prose `ppl×`, `0.0` exact restore diff).

### B. Two-Stage Gate (Ingress `g_rel` + Egress `c_DB`) & Platt Calibration
A cartridge mounts reversibly as `W_down^(ℓ) ← W_down^(ℓ) + γ · g_rel(x) · ΔW_down^(ℓ)`:

- **Ingress (`g_rel`, `3.5–8 KB` fp16):**
  `g_rel(x) = σ(T · (wᵀ [h_pre; h_mid] + b - τ_g))`
  Trained strictly on `CAL_NULL` entities with identical template frames for positive (stored) and negative (`cal_neg`) relations. Off-schema queries skip both cartridge writes (`ΔKL = 0.000`) and the second counterfactual pass.
- **Egress (`q_DB × c_DB`):**
  ```text
  c_DB(x) = σ(w1·g_top1(x) + w2·Δ_KL(x) + w3·s_key(x) - b1)   # Gate 2A: provenance
          × σ(w4·m_{1-2}^vocab(x) - w5·H_out(x) - b2)        # Gate 2B: sharpness
  U(x) = q_DB(x) · (1 - c_DB(x))
  Abstain(x) ⇔ (q_DB(x) ≥ τ_q) ∧ (c_DB(x) < τ_c)
  ```
  `g_top1(x) = log p_spliced(ŷ_1 | x) - log p_core(ŷ_1 | x)` uses EOS-masked logits. Platt scaling `σ(a · m_{1-2}^vocab(x) + b)` is fitted on calibration answered items and evaluated globally across all pools.

### C. Two-Pass Bus Handoff & Attention Purity
```text
Pass 1 (retrieve): v̂ = argmax_v p(v | x_atom;        γ = g_rel(x))
Pass 2 (reason):   ŷ = argmax_y p(y | [x_rule; v̂];   γ = 0)
```
Pass 2 executes only when Egress accepts Pass 1 (`¬Abstain(x_atom)`). Parallel wiring (`W_down(x) + γ · B(A(x))`) at `γ = 0` equals unmounting with zero weight mutation or `fp16` rounding drift.

**Attention Purity Constraint:** `Π_B(op(M)) = Π_B(M)` — leave 100% of self-attention projections untouched.

## 2. Forward-Only Diagnostic Toolkit

Operate with zero weight reads via `ForwardOnlyModelWrapper` against a pre-saved healthy `atlas.json` baseline:

- **Input-Normalized Gain-Drop (`exp06_v2`):** Compare live sublayer gain `||Δ_mod|| / ||h_in||` against healthy calibration baseline to cancel downstream cascade drift (`IoU 0.88–0.99` vs. naive residual-stream drift `0.11–0.20`; `0.0%` spatial FA).
- **Channel Scoring Laws:**
  - **Pullback / Local-L2 / Loudness:** Rank MLP channels by L1-normalized sensitivity scores `S_combo^(ℓ) = max(0, Σ_k w_k Ê_k^(ℓ))`.
  - **Removal Signature & Hydra Redundancy:** `δ_t(S) = u_t(M) - u_t(M \ S)`; units act as redundant backups when `I_t(u, v) = δ_t({u, v}) - δ_t(u) - δ_t(v) ≫ 0`.
- **Channel Carving:** Zero-SGD structured mask `W_down ← W_down diag(m)`. Watch out on tiny `0.5B` models where aggressive carving hurts unseen recall (`0.896 → 0.438`).
- **Subspace Erasure vs. Projection:** `W_down ← (I - τ U_DB U_DBᵀ) W_down` preserves fluency (`ppl× = 1.04–1.15`), while projecting *onto* a low-rank reasoning probe explodes perplexity (`32.6–115.6×`) — distinguishing regime *address* from high-dimensional *contents*.
- **Closed-Form Ridge Refit:** `W_kept ← W_full Aᵀ A_k (A_kᵀ A_k + λ I)^(-1)` is rank-deficient when `N_tok ≲ k = ρ d_ff`; enable only when `N_tok ≥ 5 d_ff` with `λ ≥ 5e-2 · tr(A_kᵀ A_k) / k`.

## 3. Cross-Family Layer Bands & `r=16` Footprint Table

| Model | Depth | Default `L_bind` | Target Matrix | `r=16` Params | `r=16` Size (fp16) | `%` of Base |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `Qwen2.5-0.5B-Instruct` | 24L | `L04–08` | `mlp.down_proj` | 460.8K | `900 KB` | `0.09%` |
| `Llama-3.2-1B-Instruct` | 16L | `L03–06` *(4L)* / `L02–06` *(5L)* | `mlp.down_proj` | 655.4K–819.2K | `1.3–1.6 MB` | `0.07%` |
| `SmolLM2-1.7B-Instruct` | 24L | `L04–08` | `mlp.down_proj` | 819.2K | `1.6 MB` | `0.05%` |
| `Llama-3.1-8B-Instruct` | 32L | `L06–10` | `mlp.down_proj` | 1.47M | `2.8 MB` | `0.02%` |
| `Qwen4-3B Reasoning Core` | 36L | `L06–12` | `shared_expert.down_proj` | 286.7K | `560 KB` | `0.01%` |

*Attribution for `Qwen4-3B Reasoning Core`: Shonu Sengupta (`ParkingSoman` on GitHub, `ParkingSoman/Cale_Experimentation`, 2026), extracted zero-SGD from `Qwen/Qwen4-35B-A3B` (Qwen Team / Alibaba Cloud).*

*Sidecar sizes:* `q_DB` (`ModelProfile`, shared once per model) `≈ 0.9–1.8 MB`; `g_rel` (per cartridge) `≈ 3.5–8 KB`; `c_DB` Platt scalars `< 1 KB`; `K_train` (`raw_fp16` `~0.5–1.5 MB` → `jl_proj_64` / `adapter_A_proj` `~1–15 KB`).

## 4. Key Literature Anchors

- **MLPs as K/V Memory & Editing:** Geva et al. (2021); Meng et al. (2022, ROME/MEMIT).
- **Induction Heads & Context–Memory Conflict:** Olsson et al. (2022); Yu et al. (2023); Ortu et al. (2024).
- **Multi-Hop Editing Gap:** Zhong et al. (2023, MQuAKE); Cohen et al. (2024).
- **Causal Subspaces & Illusions:** Geiger et al. (2023, DAS); Wu et al. (2023; 2024 ReFT); Park et al. (2024/2025); Makelov et al. (2024).
- **2026 Mechanistic Interpretability Survey:**
  - Tan, Du & Feng (2026, `arXiv:2607.21351`) — LoRA capacity ceiling `2.0–3.4 bits/param` (MLPs > Attn).
  - Xu et al. (2026, `arXiv:2605.30260`) — verbatim recall phase transition.
  - Nguyen et al. (NeurIPS 2026, `arXiv:2609.32964`) & Itai et al. (2026, `arXiv:2611.20441`) — commit-abstain circuits & abstention directions.
  - Agarwal (ICML 2026 MI Workshop, `arXiv:2609.17537`) — relation-before-entity deferred commitment.
  - Yang et al. (ICLR 2026, `arXiv:2510.07896`, ACE) — multi-hop Q–V alignment motivation.
