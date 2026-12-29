# Experiment 17c Summary — Gated `Old Ret`, Upgraded MEMIT v2 & Hybrid/Dense RAG

All 3 models ran on Colab GPU (`snapshot_sha256 = e5a384d21f9f4267...`, strict RFC 8259 JSON, `nonfinite_sanitized_count = 0`, `max_abs_restore_diff = 0.0` on all 15/15 checkpoints) and passed the independent Neon post-run audit ([exp17c_neon_review.md](exp17c_neon_review.md), verdict: **`PASS_WITH_CAVEATS`**).

---

## 1. CCBG Gated `Old Ret` (`OLD_WORLD_POPULAR`, `N=24` / 96 prompts)

| Model | Config | Eval EM | Ungated `Old Ret` | **Gated `Old Ret`** | Gate Abstain Rate | `au_1s` / `au_2s` (1-pass) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.2-1B** | `early_mid r=2` | `0.899` | `0.622` | **`1.022`** | **`97.9%`** | `0.9981` / `0.9076` |
| **Llama-3.2-1B** | `late_mid r=2` | **`0.944`** | `0.311` | **`0.978`** | `72.9%` | `0.9583` / **`0.9670`** |
| **Llama-3.2-1B** | `early_mid r=4` | `0.928` | `0.622` | **`1.000`** | **`99.0%`** | `0.9981` / `0.9077` |
| **Qwen2.5-1.5B** | `early_mid r=2` | `0.719` | `1.000` | **`1.000`** | **`94.8%`** | `0.9896` / `0.9683` |
| **Qwen2.5-1.5B** | `late_mid r=2` | `0.817` | `0.737` | `0.737` | `0.0%` | `0.5818` / `0.6180` |
| **Qwen2.5-1.5B** | `early_mid r=4` | **`0.849`** | `1.263` | **`1.368`** | **`81.2%`** | `0.9896` / `0.9709` |
| **Qwen2.5-0.5B** | `early_mid r=2` | `0.701` | `None` *(base=0)* | `None` *(base=0)* | **`100.0%`** | `0.9959` / `0.9941` |
| **Qwen2.5-0.5B** | `late_mid r=2` | `0.382` | `None` *(base=0)* | `None` *(base=0)* | `11.5%` | `0.5380` / `0.6030` |
| **Qwen2.5-0.5B** | `early_mid r=4` | **`0.860`** | `None` *(base=0)* | `None` *(base=0)* | **`93.8%`** | `0.9959` / `0.9943` |

*Takeaway:* Gating completely closes the ungated `Old Ret` drop on `Llama-3.2-1B` (`0.311–0.622` → **`0.978–1.022`**) and `Qwen2.5-1.5B` `early_mid` (**`1.000–1.368`**). Stage-2 cosine egress performs virtually all `OLD_WORLD_POPULAR` abstention (`old_g_rel_open_rate = 0.948–1.000`); `late_mid` egress fails on Qwen (`au_1s = 0.538–0.582`), reinforcing decoupled causal tap depths.

---

## 2. Upgraded MEMIT v2 (`cov_scale=15000`, KL `0.0625`, `l_cal_only` `C_0`)

> **Important caveat (Neon audit):** Because `colab_sync.py` omits `docs/` and Colab had no pre-cached HF `wikitext`, all 6 MEMIT v2 runs fell back to **`cov_source="l_cal_only"`** (`12` texts, **`545–557` tokens** inside `d_in ∈ {4864, 8192, 8960}`), NOT a 512-text WikiText `C_0`.

| Model | Band | Eval EM (`rf / ef`) | Alias EM | PPL× (ung) | `R_ret` | `Old Ret` | `fro` | `z_target_nll` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.2-1B** | `early_mid` | `0.004` (`0.008 / 0.000`) | `0.006` | `14.148` | `0.680` | `0.022` | `0.558` | `4.069 → 0.040` |
| **Llama-3.2-1B** | `late_mid` | `0.018` (`0.031 / 0.006`) | `0.010` | `1.762` | `0.760` | `0.022` | `0.410` | `4.069 → 0.093` |
| **Qwen2.5-1.5B** | `early_mid` | **`0.331`** (`0.539 / 0.122`) | `0.119` | `1.052` | `1.032` | `1.632` | `0.231` | `3.826 → 0.192` |
| **Qwen2.5-1.5B** | `late_mid` | `0.018` (`0.028 / 0.008`) | `0.020` | `1.085` | `0.936` | `0.579` | `0.278` | `3.826 → 1.527` |
| **Qwen2.5-0.5B** (`fp32`) | `early_mid` | `0.007` (`0.014 / 0.000`) | `0.000` | `1.684` | `0.600` | `None` | `0.525` | `4.394 → 0.045` |
| **Qwen2.5-0.5B** (`fp32`) | `late_mid` | `0.000` (`0.000 / 0.000`) | `0.000` | `1.417` | `0.600` | `None` | `0.514` | `4.394 → 0.661` |

*Takeaway:* `float32` completely eliminated Exp 17b's `Qwen2.5-0.5B` `NaN` overflow, and `cov_scale=15000` + KL turned `Qwen2.5-1.5B early_mid` from `0.000` into a working **`0.331` EM** (`R_ret=1.032`). Even on that working MEMIT run, CCBG `early_mid r=4` (**`0.849` EM**) beats it by **+51.8 pp** at ~100× smaller footprint.

---

## 3. Stronger RAG v2 (`hybrid_bm25_entity` & `dense_model`)

| Model | Retriever | `k1` EM (`alias`) | `k3` EM (`alias`) | OOD AU / Abs@90 | `POOL5` AU / Abs@90 | `Old Ret` (g, `k1/k3`) | `prose_ft` / `r_ft` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3.2-1B** | `hybrid_bm25_entity` | `0.917` (`0.452`) | **`0.993`** (`0.500`) | `0.979 / 0.967` | **`1.000 / 1.000`** | **`1.000 / 1.000`** | `0.000 / 0.000` |
| **Llama-3.2-1B** | `dense_model` | `0.900` (`0.389`) | `0.993` (`0.488`) | `0.845 / 0.083` | `0.929 / 0.017` | `0.756 / 0.578` | `0.000 / 0.000` |
| **Qwen2.5-1.5B** | `hybrid_bm25_entity` | `0.589` (`0.329`) | `0.624` (`0.415`) | `0.979 / 0.967` | **`1.000 / 1.000`** | **`1.000 / 1.000`** | `0.000 / 0.000` |
| **Qwen2.5-1.5B** | `dense_model` | `0.583` (`0.270`) | `0.529` (`0.286`) | `0.809 / 0.175` | `0.767 / 0.167` | `0.947 / 1.211` | `0.000 / 0.000` |
| **Qwen2.5-0.5B** | `hybrid_bm25_entity` | `0.087` (`0.059`) | `0.100` (`0.030`) | `0.979 / 0.967` | **`1.000 / 1.000`** | `None / None` | `0.000 / 0.000` |
| **Qwen2.5-0.5B** | `dense_model` | `0.089` (`0.040`) | `0.129` (`0.040`) | `0.825 / 0.133` | `0.862 / 0.033` | `None / None` | `0.000 / 0.000` |

*Caveats:* `hybrid_bm25_entity` `1.000` `POOL5` relies on exact-keyword closed-schema matching (zero leakage, fragile to paraphrased queries); `dense_model` uses uncentered raw decoder hidden states + `cal_qas` template shift, collapsing abstention despite `0.77–0.93` AUROC; small Qwen-Instruct models emit verbose answers under raw `Context:` prompts (`k3 recall@3 = 1.000` vs `EM = 0.10–0.62`).

---

## 4. Synthesis & Next-Step Recommendations (Exp 17 → 17b → 17c)

`N=360` Wikidata evaluation is complete and merged on `main` (`780b057`). Do **not** run additional `N=360` sweeps — every core claim is already established:
- **Gating closes `Old Ret`:** `Llama-3.2-1B` jumps from `0.311–0.622` (ungated) to **`0.978–1.022`** (gated, `73–99%` abstain); `Qwen2.5-1.5B early_mid` holds **`1.000–1.368`** (`81–95%` abstain).
- **CCBG beats iso-param LoRA** on `eval_em`, `ent_first`, `alias_em`, `R_ret`, and causal 1-pass gating across all 3 models.
- **CCBG beats working MEMIT v2** (`Qwen2.5-1.5B early_mid`: `0.849` vs `0.331` EM, **+51.8 pp** at ~100× smaller footprint) and beats even strong `hybrid_bm25_entity` RAG on `Qwen2.5-1.5B` (**+22.5 pp**) and `Qwen2.5-0.5B` (**+76.0 pp**).

### Recommended Next Steps
1. **Wait for `exp21` (decoupled causal tap depths) before running more Wikidata sweeps.** On `Qwen2.5-1.5B`, `early_mid` gives `au_1s = 0.990` (`95%` abstain on `OLD_WORLD`) while `late_mid` gives better `eval_em` (`0.817` vs `0.719`) and `alias_em` (`0.339` vs `0.177`) but opens `100%` (`au_1s = 0.582`) — direct empirical motivation for `l_key < l_rel < L_write`.
2. **Scale up on real data (`N=2K–10K`) after `exp21` lands** using `exp20`'s recipe (`lr=2.5e-3`, stop on `ce < 0.01`, generous rank headroom) + decoupled tap depths, since `N=360` already saturates `Llama-3.2-1B` (`0.944` EM).
3. **One targeted reviewer-proofing run (if submitting to a venue):** on `Llama-3.2-1B` only, re-run **MEMIT v2 with a real WikiText `C_0`** (instead of `l_cal_only` `545–557` tokens) and compare against a **contrastive dense retriever (BGE/E5)** to close the two remaining Neon caveats in [exp17c_neon_review.md](exp17c_neon_review.md).
4. **Housekeeping:** push local `main` when ready to back up Exp 17b, Exp 17c, and the `ccbg/gcp.py` TPU scope fix (`2abcac0`).
