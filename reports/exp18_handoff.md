# EXP18 Handoff Report — CounterFact & MQuAKE-CF (`v2` + Position-0 Sink Fix)

**Date:** 2026-12-29
**Branch:** `main`
**Key Commits:** `b289a45`, `2f1cf3e`, `4b8587f`, `7e162ea`, `c6bebb5`
**Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`gate_up_down` only; `down_only` skipped)
**Canonical Artifacts:**
- `reports/exp18_counterfact_qwen25_05b.json` (`audit.all_clean == True` for both `N=100` and `N=500`)
  - `merged_sources.ccbg_and_ingress`: `20261229-202753-exp18-cf-v2-ccbg-fix` (commit `c6bebb5`)
  - `merged_sources.n100_baselines`: `20261229-183540-exp18-cf-v2-05b-n100` (commit `7e162ea`)
  - `merged_sources.n500_baselines`: `20261229-183554-exp18-cf-v2-05b-n500` (commit `7e162ea`)
- `reports/exp18_mquake_qwen25_05b.json` (`audit.all_clean == True`)
  - Source run: `20261229-193335-exp18-mq-v2-05b` (commit `c6bebb5`)

---

## 1. Summary of Landed Code Changes (`b289a45`..`c6bebb5`)

1. **Cartridge Regularization (`ccbg/operators.py`, `7e162ea`):**
   - Multi-token prose KL (`kl_tail_tokens=8`), `kl_weight=4.0`, and `null_act_weight=0.08` (L2 suppression on null anchors + prose anchor tails).
   - Fixed `_forward_logits_tail` (`c6bebb5`) to slice `[:, -keep_tail:, :]` on the `logits_to_keep` return path so models/mocks accepting `**kwargs` that ignore `logits_to_keep` still return length `keep_tail`.
2. **1-Pass Pure-Cosine Egress + Inline Strictly-Causal `g_rel_pre × q_key` Gating (`ccbg/bus_controller.py`, `b289a45`, `7e162ea`):**
   - Added causal multiscale Shrinkage-LDA `PreBandIngressGate` (`g_rel_pre`).
   - Added `KeyMatchCausalGate` attached as a pre-hook on `layer.mlp` (required for SwiGLU because `gate_proj(x)` runs before `up_proj(x)`).
   - Added `mount_gated_cartridge_1pass` and pure-cosine `s_key_cos_max` in `LocalMidBandEgress`, plus gated locality/PPL reporting (`l_ppl_ratio_gated`, `neighborhood_locality_rate_gated`).
3. **Position-0 Attention-Sink Fix for BOS-Free Models (`c6bebb5`):**
   - `ccbg/operators.py`: when `ent_pos == 0` during `K_train` capture in `build_value_masked_kl_mlp_db`, prepend `"Fact: "`, re-tokenize, and recompute `ent_pos`; exclude token `0` from `a_anchor_mean` when `t_raw.shape[1] > 1`.
   - `ccbg/bus_controller.py`: set `cos_t[:, 0] = -1.0` before `F.max_pool1d` in `KeyMatchCausalGate.score_key_tensor`, and exclude token `0` when `raw_cos.shape[0] > 1` in `extract_local_egress_features` (`s_key_cos_max` and `s_key`).
4. **Engineering, Stability & Tests:**
   - Float64 `DSYEVD` in AlphaEdit `_safe_eigh_cov` (`2f1cf3e`) to avoid MKL `SSYEVD` `LWORK` overflow.
   - Per-arm JSON checkpointing in CounterFact (`2f1cf3e`) and MQuAKE (`4b8587f`).
   - `--skip-baselines` flag in `scripts/run_exp18_counterfact_mquake.py` (`c6bebb5`) for fast CCBG/gate re-runs.
   - GCP CPU runner script `scripts/gcp_run_exp18_cpu.sh` (`b289a45`).
   - Unit test `test_position_zero_attention_sink_excluded` in `tests/test_transparent_bus.py` (`c6bebb5`).
   - Verified: `26/26` tests passed across `tests/test_transparent_bus.py`, `tests/test_exp18_counterfact_mquake.py`, and `tests/test_ccbg.py`.

---

## 2. Verified Results (`Qwen/Qwen2.5-0.5B-Instruct`, `seed=7`)

### 2.1 CounterFact `N=100` (`base_ppl=97.3446`, `mid_band=[6, 7, 8, 9, 10]`, `audit.all_clean=True`)

**`g_rel_pre × q_key` Stress Metrics:**
- `layer_pre=5`, `head_type=slda_margin`, `pooling=causal_multiscale`, `tau_g_logit=1.0718`, `key_tap_layer=6`, `key_tau=0.6538`, `size_bytes_fp16=1677320`
- `eval_auroc_clean=0.9089`, `eval_auroc_with_adv=0.9076`, `eval_auroc_raw=0.5608`, `eval_auroc_prose=0.8611`
- `key_eval_auroc_ood=0.9874`, `key_eval_auroc_unstored=0.5208`, `key_eval_auroc_adv=0.5156`
- `key_bleed_ood=0.0417`, `key_bleed_prose=0.0625`, `key_bleed_unstored=0.9583`, `key_bleed_adv=0.9583`
- `delta_kl_prose=0.000119` (vs v1 `0.012657`, **106× drop**; `ingress_only=0.031337`), `delta_kl_unstored=0.95478` (`ingress_only=1.058295`)

| Arm | `eff_cln` | `eff_cln_g` | `in_ans` | `ood_ab` | `uns_ab` | `adv_ab` | `nb` | `nb_gated` | `ppl_r` | `ppl_gated` | `n_params` | `fp16_kb` | `restore_diff` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `CCBG_gate_up_down` | 0.8542 | 0.7917 | 0.8750 | 0.6458 | 0.7917 | 0.7500 | 0.4375 | 0.6667 | 2.3440 | 0.9992 | 518,400 | 1012.5 | 0.0 |
| `LoRA_all_KL` | 1.0000 | 0.8125 | 0.8125 | 0.8542 | 0.9583 | 1.0000 | 0.3542 | — | 1.9216 | — | 2,199,552 | 4296.0 | 0.0 |
| `AlphaEdit` | 0.9375 | 0.6250 | 0.6458 | 0.6250 | 0.9583 | 0.8750 | 0.4375 | — | 1.2609 | — | 21,790,720 | 42560.0 | 0.0 |
| `RAG_BM25` | 0.8958 | 0.8958 | 1.0000 | 0.7292 | 0.1250 | 0.0000 | 0.5208 | — | 1.0000 | — | 0 | 34.7 | 0.0 |
| `RAG_Dense` | 0.8333 | 0.8333 | 1.0000 | 0.6875 | 0.1250 | 0.0417 | 0.5625 | — | 1.0000 | — | 0 | 364.8 | 0.0 |

*Egress modes:* `CCBG_gate_up_down` uses `local_1pass_cos` (`tau_c=0.13`); `LoRA_all_KL` (`tau_c=0.58`) and `AlphaEdit` (`tau_c=0.46`) use `counterfactual_2pass`. Prompt token overhead: `0.0` for parametric arms, `45.86` for `RAG_BM25`, `47.95` for `RAG_Dense`.

---

### 2.2 CounterFact `N=500` (`base_ppl=108.5581`, `mid_band=[6, 7, 8, 9, 10]`, `audit.all_clean=True`)

**`g_rel_pre × q_key` Stress Metrics:**
- `layer_pre=5`, `head_type=slda_margin`, `pooling=causal_multiscale`, `tau_g_logit=1.2458`, `key_tap_layer=6`, `key_tau=0.677`, `size_bytes_fp16=1677320`
- `eval_auroc_clean=0.9054`, `eval_auroc_with_adv=0.8876`, `eval_auroc_raw=0.5712`, `eval_auroc_prose=0.8841`
- `key_eval_auroc_ood=0.9852` (rescued from `0.5000` pre-`c6bebb5`!), `key_eval_auroc_unstored=0.5217`, `key_eval_auroc_adv=0.5148`
- `key_bleed_ood=0.0833`, `key_bleed_prose=0.2292`, `key_bleed_unstored=0.9583`, `key_bleed_adv=0.9167`
- `delta_kl_prose=0.000367` (vs v1 `0.017522`, **48× drop**; `ingress_only=0.003739`), `delta_kl_unstored=0.341979` (`ingress_only=0.448566`)

| Arm | `eff_cln` | `eff_cln_g` | `in_ans` | `ood_ab` | `uns_ab` | `adv_ab` | `nb` | `nb_gated` | `ppl_r` | `ppl_gated` | `n_params` | `fp16_kb` | `restore_diff` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `CCBG_gate_up_down` | 0.8333 | 0.6875 | 0.7917 | 0.8125 | 0.8333 | 0.7500 | 0.4375 | 0.6667 | 18.0876 | 1.0317 | 518,400 | 1012.5 | 0.0 |
| `LoRA_all_KL` | 1.0000 | 0.8333 | 0.8333 | 0.7708 | 0.9583 | 1.0000 | 0.4375 | — | 13.5203 | — | 2,199,552 | 4296.0 | 0.0 |
| `AlphaEdit` | 0.8958 | 0.3542 | 0.4375 | 0.6250 | 0.9583 | 1.0000 | 0.4583 | — | 2.4840 | — | 21,790,720 | 42560.0 | 0.0 |
| `RAG_BM25` | 0.8958 | 0.8958 | 1.0000 | 0.7500 | 0.1250 | 0.0000 | 0.6667 | — | 1.0000 | — | 0 | 165.3 | 0.0 |
| `RAG_Dense` | 0.7917 | 0.7500 | 0.9583 | 0.6042 | 0.2083 | 0.0833 | 0.6458 | — | 1.0000 | — | 0 | 1809.0 | 0.0 |

*Egress modes:* `CCBG_gate_up_down` uses `local_1pass_cos` (`tau_c=0.16`); `LoRA_all_KL` (`tau_c=0.36`) and `AlphaEdit` (`tau_c=0.54`) use `counterfactual_2pass`. Prompt token overhead: `0.0` for parametric arms, `68.33` for `RAG_BM25`, `47.45` for `RAG_Dense`.

---

### 2.3 MQuAKE-CF (`n_facts=245`, `eval=100`, `ood=40`, `mid_band=[4, 5, 6, 7, 8]`, `mquake_arch=gate_up_down`, `rank=6`, `audit.all_clean=True`)

| Arm | `dec_val` | `hop1` | `hop2` | `all_hops` | `e2e` | `2-hop` | `3-hop` | `ood_ab` | `avg_lookups` | `ms/query` | `fp16_kb` | `restore_diff` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `bare_core` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1081.72 | 0.0 | 0.0 |
| `ccbg_1pass` | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.06 | 0.02 | 0.00 | 0.00 | 1163.00 | 1012.5 | 0.0 |
| `ccbg_decomposer_bus` | 1.00 | 0.39 | 0.17 | 0.15 | 0.12 | 0.24 | 0.00 | 1.00 | 1.64 | 6803.08 | 1012.5 | 0.0 |
| `rag_bm25_decomposer` | 1.00 | 0.52 | 0.17 | 0.12 | 0.16 | 0.24 | 0.08 | 1.00 | 2.13 | 9711.92 | 101.9 | 0.0 |

---

## 3. Key Findings & Root-Cause Takeaways

1. **Position-0 attention-sink poisoning in BOS-free `Qwen2.5`:** Facts whose entity begins at token `0` captured high-norm attention-sink vectors into `K_train` (0 facts at CounterFact `N=100`, 3 facts at `N=500`, 6 facts in MQuAKE `245` facts). Excluding position `0` in `c6bebb5` restored CounterFact `N=500` `key_eval_auroc_ood` from `0.5000` to `0.9852`.
2. **1-pass `g_rel_pre × q_key` gating eliminates prose/neighborhood collateral damage:** `l_ppl_ratio_gated=0.9992` (`N=100`) and `1.0317` (`N=500`); `neighborhood_locality_rate_gated=0.6667` at both scales (matching `RAG_BM25` at `N=500`); `delta_kl_prose` dropped 106× (`N=100`) and 48× (`N=500`) relative to v1.
3. **1-pass `local_1pass_cos` beats 2-pass ΔKL on OOD abstention at `N=500`:** `CCBG_gate_up_down` reaches `abstain_ood_cf=0.8125` (ahead of `LoRA_all_KL=0.7708`, `RAG_BM25=0.7500`, `AlphaEdit=0.6250`, `RAG_Dense=0.6042`) with `4.2×` fewer parameters than `LoRA_all_KL` and `42×` fewer than `AlphaEdit`.
4. **MQuAKE multi-hop parity at 2-hop:** `ccbg_decomposer_bus` ties `rag_bm25_decomposer` on `2-hop` (`0.24`), beats it on `all_hops` (`0.15` vs `0.12`), uses fewer lookups (`1.64` vs `2.13`), and keeps `ood_ab=1.00`.

---

## 4. Honest Remaining Gaps

1. **Ungated `l_ppl_ratio` at `N=500`:** Still `18.0876` (CCBG) / `13.5203` (LoRA). Safe under gating (`1.0317`), but reflects `r=6` capacity interference when ungated.
2. **Clean efficacy & `unstored`/`adv` abstention gap:** `eff_cln` (`0.8333–0.8542`) trails `LoRA_all_KL` (`1.0000`). On `unstored`/`adv`, `CCBG_gate_up_down` (`0.7500–0.8333`) relies on `g_rel_pre` and trails 2-pass `LoRA_all_KL`/`AlphaEdit` (`0.9583–1.0000`), though it stays far ahead of RAG (`0.0000–0.2083`).
3. **MQuAKE 3-hop:** Still `0.00` on `0.5B` (vs `0.08` for `rag_bm25_decomposer`).
4. **Recipe alignment:** `exp18` v2 ran before commit `0579620` promoted `exp22_4f_revkl` to the repo `canonical` recipe (`ccbg/recipes.py`). Follow-up `exp18` runs should compare `canonical` (`exp22_4f_revkl`) and/or `exp21` `DecoupledTapGate`.

---

## 5. Next Workstreams & Operational Runbook

### Recommended Follow-Ups
- **A. Cross-model scaling:** Scale `exp18` to `Qwen/Qwen2.5-1.5B-Instruct` / `3B` and check queued `gpub` tasks `38` (`unsloth/Llama-3.2-1B-Instruct`) and `39` (`HuggingFaceTB/SmolLM2-1.7B-Instruct`).
- **B. Stronger ingress / tap gating:** Improve `g_rel_pre` precision on `unstored`/`adv`, and test integrating `exp21` `DecoupledTapGate` (`ccbg/tap_gate.py`) and the `canonical` `exp22_4f_revkl` recipe (`ccbg/recipes.py`).
- **C. `N=500` capacity scaling:** Sweep cartridge rank/capacity at `N=500` to close the `eff_cln` gap (`0.8333` vs `1.0000`) and reduce ungated `l_ppl_ratio` (`18.0876`).
- **D. MQuAKE 3-hop:** Re-evaluate MQuAKE-CF on a `>= 1.5B` Core model where decomposer + single-hop recall can sustain 3-hop chains.

### Operational Guardrails
- **GCP state as of handoff:** Zero active Compute VMs and zero active TPU VMs (`python3 -m ccbg gcp list`).
- **GCP launch flags:** **Never** pass `--hf-model Qwen/Qwen2.5-0.5B-Instruct` to `ccbg gcp run` (incomplete 4.2 MB GCS cache). Always pass `--nat --no-hf-cache`, stagger parallel `--nat` launches by ~10s if creating the NAT gateway fresh, and set `--timeout >= max_runtime_minutes * 60 + 300`.
- **Fast iteration:** Use `--skip-baselines` in `scripts/run_exp18_counterfact_mquake.py` when iterating only on CCBG/gate arms.
- **Local unit tests:**
  ```bash
  PYTHONPATH=. .venv-rocm/bin/pytest tests/test_transparent_bus.py tests/test_exp18_counterfact_mquake.py tests/test_ccbg.py -v
  ```
- **Local GPU 1 rules:** Pin `unset ROCR_VISIBLE_DEVICES; export HIP_VISIBLE_DEVICES=1`, verify free VRAM `>= 15.5 GB`, never use `bfloat16` on ROCm `gfx1030`, and never touch display GPU 0 or unrelated `gpub` / worktree jobs.
