# Experiment 24 (`exp24`): Cross-Model Cartridge & Gate Transfer

**Status:** Design spec (pre-run red-team audited)
**Target repo:** `/home/tadej/workspace/reasoning-core` (`main` @ `7920b18`)
**Roadmap source:** [docs/12_FUTURE_RESEARCH_DIRECTIONS.md](12_FUTURE_RESEARCH_DIRECTIONS.md) §5 (Phases 0–2: Parallel Mini-SwiGLU Sidecar, Plato's Key Alignment, Zero-Shot Gate & Cartridge Rotation + Fast Snap)

---

## 1. Objective, Hypotheses & Explicit Falsifiers

Test whether a CCBG knowledge cartridge and its ingress gate compiled **once** on a Source Model $A$ can be transferred to a different Target Model $B$ — both **same-family cross-width/depth** (`Qwen2.5-0.5B → 1.5B / 3B`) and **cross-family / cross-tokenizer** (`Qwen2.5-1.5B → Llama-3.2-1B`, `SmolLM2-1.7B`) — using only fact-disjoint generic calibration data (`CAL_ALIGN`, **0 cartridge facts**).

| Hypothesis | Statement | Falsifier (What Rejects It) |
|---|---|---|
| **H0 (Phase 0 — Sidecar Parity)** | A rotation-equivariant pre-norm residual `ParallelSwiGLUSidecar` (`d_cart = 64`, 0% attention touched, `restore_diff == 0.0`) matches canonical `gate_up_down r=4` CCBG on `Qwen2.5-0.5B` Wikidata `N=360` (`4-frame`, `exp22_4f_revkl`). | `eval_em < 0.85` OR gated `L_eval PPL_ratio > 1.05` on both `early_mid` and `late_mid` (after checking `d_cart = 128` if needed). |
| **H1 (Stage 2A — Zero-Shot Gate & Key Transfer)** | Generic-corpus alignment (`CAL_ALIGN`, 0 target facts, 0 target gradient steps) transfers `PreBandIngressGate` (`binary` & `slda_margin`) and early `l_key=1` (`pos >= 1`, `ABTT-3`) entity provenance from $A$ to $B$. | Best alignment achieves `g_rel_pool5_auroc < 0.80` or fails to beat bare/random rotation on `Pool5` & `OOD` separation. |
| **H2 (Stage 2B — Zero-Shot Payload Transfer)** | Folding `(T_in, T_out, μ_A, μ_B)` directly into `SidecarLayer` weights yields **0-step** Wikidata recall above Target $B$ bare baseline and random-rotation negative control. Compare 4 solvers: `procrustes`, `ridge`, `hybrid_vocab`, and `causal_kl`. | None of the 4 solvers beats both `bare_target` and `random_rotation` by `>= +0.15` MCQ on `Qwen2.5-0.5B → 1.5B`. |
| **H3 (Stage 2C — Fast Target-Only `W_down` Snap)** | Freezing transferred keys (`W_gate, b_gate, W_up, b_up` + Gate) and adapting **only** `W_down` for `K ∈ {5, 15, 30}` steps on Target $B$ converges substantially faster than a **matched-step from-scratch `ParallelSwiGLUSidecar`** on Target $B$ (same `K` steps, batch, lr, recipe). | At `K=30`, `W_down`-only snap fails to beat matched-step from-scratch `ParallelSwiGLUSidecar` by `>= +0.15` EM on `Qwen2.5-0.5B → 1.5B`. |

---

## 2. Architecture & Exact Folding Math

### 2.1 `ParallelSwiGLUSidecar` (`ccbg/sidecar.py`)
At each write layer $\ell \in \mathcal{L}_{\text{write}}$, tap the raw **pre-norm** residual $h^{(\ell)} \in \mathbb{R}^d$ entering `post_attention_layernorm` (identical across `Qwen2DecoderLayer` and `LlamaDecoderLayer`) and add the sidecar update to the `mlp` output:

$$u = \alpha_{\text{in}}\, h^{(\ell)}, \qquad \Delta h^{(\ell)} = \gamma(t) \cdot \alpha_{\text{out}} \cdot W_{\text{down}} \Big(\operatorname{SiLU}(W_{\text{gate}} u + b_{\text{gate}}) \odot (W_{\text{up}} u + b_{\text{up}})\Big)$$

- Pure linear scalar conditioning buffers $\alpha_{\text{in}} = 1 / \operatorname{RMS}_{\text{cal}}(h^{(\ell)})$ and $\alpha_{\text{out}} = \max(0.5, 0.125 \cdot \operatorname{RMS}_{\text{cal}}(h^{(\ell)}))$ keep internal SwiGLU activations $\mathcal{O}(1)$ and AdamW updates scale-balanced across widths/depths **without** inserting any axis-aligned RMSNorm (which would break affine folding).
- Initialization: $W_{\text{gate}}, W_{\text{up}} \sim \mathcal{N}(0, 1/d)$, $b_{\text{gate}} = b_{\text{up}} = 0$, $W_{\text{down}} = 0$ (exact identity at step 0).
- Zero-drift guarantee: scalar $\gamma = 0$ short-circuits cleanly; unmounting removes hooks with `max_abs_restore_diff == 0.0`.
- Training objective: canonical `ccbg.recipes` `exp22_4f_revkl` (`FOUR_FRAMES`, value-masked CE on `" " + value + "\n"`, trailing stop token supervision, last-16-token KL prose anchor divided by `T` per `safe_kl_div`, reverse-KL OOD silence, cosine LR, `weight_decay=0.0`, `min_steps=450`, `batch_size=48`).

### 2.2 Exact Affine Transfer Folding (`ccbg/alignment.py`)
Given per-layer alignment $(\mu_A, \mu_B, T_{\text{in}}: \mathbb{R}^{d_B} \to \mathbb{R}^{d_A}, T_{\text{out}}: \mathbb{R}^{d_A} \to \mathbb{R}^{d_B})$:

$$h_A \approx \mu_A + T_{\text{in}}(h_B - \mu_B), \qquad \Delta h_B = T_{\text{out}} \Delta h_A$$

Exact weight folding into Target $B$ with target conditioning scalars $(\alpha_{\text{in}, B}, \alpha_{\text{out}, B})$:

$$W_{\text{gate}}^B = \frac{\alpha_{\text{in}, A}}{\alpha_{\text{in}, B}}\, W_{\text{gate}}^A T_{\text{in}}, \qquad b_{\text{gate}}^B = b_{\text{gate}}^A + \alpha_{\text{in}, A}\, W_{\text{gate}}^A (\mu_A - T_{\text{in}} \mu_B)$$
$$W_{\text{up}}^B = \frac{\alpha_{\text{in}, A}}{\alpha_{\text{in}, B}}\, W_{\text{up}}^A T_{\text{in}}, \qquad b_{\text{up}}^B = b_{\text{up}}^A + \alpha_{\text{in}, A}\, W_{\text{up}}^A (\mu_A - T_{\text{in}} \mu_B)$$
$$W_{\text{down}}^B = \frac{\alpha_{\text{out}, A}}{\alpha_{\text{out}, B}}\, T_{\text{out}} W_{\text{down}}^A$$

Zero extra inference parameters, zero extra hooks.

### 2.3 Four Zero-Shot Alignment Solvers (0 Cartridge Facts)
All fitted strictly on `CAL_ALIGN` (`80%` fit / `20%` val split, zero entity/template overlap with Wikidata `in_db`, `ood`, `old_world`, `wiki_alias`, `EVAL_FRAMES`, `L_eval`):

1. **`procrustes`:** Centered rectangular Orthogonal Procrustes via SVD of $(H_B^c)^\top H_A^c$, with optimal isotropic scale $s$ (`T_out = s R`, `T_in = s^{-1} R^T`).
2. **`ridge`:** Independent SVD Ridge maps $T_{\text{in}}$ ($B \to A$) and $T_{\text{out}}$ ($A \to B$), choosing $\lambda$ on `align_val` $R^2$.
3. **`hybrid_vocab`:** Ridge $T_{\text{in}}$ + closed-form $T_{\text{out}}$ jointly minimizing shared-vocabulary unembedding matching and activation ridge:
   $$\min_{T_{\text{out}}} \|U_B T_{\text{out}} - U_A\|_F^2 + \beta \|H_B^c - H_A^c T_{\text{out}}^\top\|_F^2 + \lambda \|T_{\text{out}}\|_F^2$$
   over exact decoded-string matched vocabulary tokens $S$ (full vocab for same-tokenizer Qwen2.5; exact string intersection for cross-family Qwen2.5 ↔ Llama-3.2 / SmolLM2).
4. **`causal_kl`:** Ridge $T_{\text{in}}$ + **Perturbation-KL Causal Alignment** optimizing $T_{\text{out}}$ (initialized from the better of `ridge` / `hybrid_vocab`) on frozen Model $B$ to minimize:
   $$\mathbb{E}_{(x, \delta)}\!\left[\operatorname{KL}\!\big(p_A^{(S)}(x; \ell_A \mathrel{+}= \delta) \,\|\, p_B^{(S)}(x; \ell_B \mathrel{+}= T_{\text{out}}\delta)\big)\right] + \lambda_{\text{reg}} \|T_{\text{out}} - T_{\text{out},0}\|_F^2$$
   for random perturbations $\delta$ drawn from `CAL_ALIGN` residual covariance (precomputed on Model $A$, then Model $A$ freed before loading Model $B$).

### 2.4 Negative Controls (Mandatory)
- **`bare_target`:** Target Model $B$ with no cartridge mounted (establishes pre-existing world knowledge floor).
- **`random_rotation`:** Norm-matched random orthogonal `(T_in, T_out)` replacing the fitted alignment (rules out generic perturbation/bias artifacts).
- **`wrong_layer`:** Fitted alignment shifted to an intentionally mismatched layer band (verifies functional layer-map specificity).

---

## 3. Data, Splits & Evaluation Metrics

- **Primary KG:** `data/wikidata_exp17_snapshot.json` (`N=360` facts, 180 entities across Cinema, Literature, Institutions; SHA-256 `e5a384d2...`).
- **OOD-silence pool:** `data/wikidata_exp22_ood_silence_pool.json` (`audit_ood_silence_zero_overlap`).
- **Core / Alignment pool (`CAL_ALIGN`):** Prose prefixes from `L_cal` (multiple word-boundary cuts, `pos >= 1`) + generic non-Wikidata trivia prefixes from `F_cal` (capitals, elements). Verified disjoint against every Wikidata split and `L_eval` via `audit_alignment_disjointness()`.
- **Disjoint templates:** `FOUR_FRAMES` (train) / `DEFAULT_CAL_FRAMES` (gate cal) / `DEFAULT_EVAL_FRAMES` (eval) / `wiki_alias_items` (alias eval).
- **Metrics per arm:**
  - *Accuracy:* `eval_mcq` (forced choice over active domain values; bare Target $B$ logged), `eval_em` (greedy exact match, `rel_first` and `ent_first` separately), `eval_first_tok_acc`, `eval_bits_gain` ($\Delta \log P$ gold value vs bare Target $B$), `alias_em`.
  - *Fluency:* `ppl_ratio_ungated`, `ppl_ratio_gated`, `delta_kl_prose_ungated`, `delta_kl_prose_gated` on `L_eval`.
  - *Gate & Provenance:* `g_rel_pool5_auroc`, `g_rel_prose_block_rate`, `g_rel_in_pass_rate`, `ood_auroc` (0-KB rev-KL output margin + transferred `l_key=1` `ABTT-3` `pos >= 1` bank), `old_world_delta_kl`.
  - *Invariants:* `max_abs_restore_diff == 0.0`, `bad_finite == 0`, `nan_grad_skips == 0`, `audit_disjointness.all_clean == True`.
- **Statistics:** Exact two-sided McNemar test for binary EM/MCQ comparisons and paired entity-clustered bootstrap 95% CIs (2,000 reps) for AUROC differences; 3 seeds (`7, 42, 101`) on primary pair `Qwen2.5-0.5B → 1.5B`, 2 seeds (`7, 42`) on `0.5B → 3B`, and cross-family `1.5B → Llama-3.2-1B` / `SmolLM2-1.7B`.

---

## 4. Compute & Hardware Plan

- **Local GPU 1 (`RX 6800 XT`, 17.16 GB):** All runs queued via `ccbg queue add` (pueue group `gpub`, serialized behind tasks 42/43). Never touch GPU 0. Never use `bfloat16` on ROCm `gfx1030`.
- **Single-model-on-GPU invariant:** Source Model $A$ → extract & save cartridge + `CAL_ALIGN` activations + `causal_kl` targets to `/mnt/storage/tadej/reasoning-core-cache/exp24/` (keyed by `model_id`, `dtype`, `band`, `recipe`, `seed`) → unload Model $A$ → load Target Model $B$.
- **Dtypes:** `float32` for `<= 1.7B` models; `float16` frozen backbone + `float32` sidecar for `Qwen2.5-3B-Instruct`.
- **Checkpointing:** Per-arm/per-stage strict JSON saves via `save_json_atomic` + `--skip-existing`.

---

## 5. Pre-Run Red-Team Audit

### Process-Level Checklist (`ccbg-experiment-protocol/redteam_checklist.md`)
| # | Check | Status / Mitigation |
|---|---|---|
| 1 | Falsifier stated | PASS — §1 table gives explicit numeric falsifiers for H0–H3. |
| 2 | Matched control in same run | PASS — Phase 0 includes `gate_up_down r=4`; Stage 2B includes `bare_target`, `random_rotation`, `wrong_layer`; Stage 2C includes matched-step from-scratch sidecar + full-budget Target oracle. |
| 3 | Strong baselines | PASS — Target $B$ bare, `gate_up_down` canonical CCBG, full-budget Target sidecar oracle, and 4 alignment solvers head-to-head. |
| 4 | Real data | PASS — Real Wikidata snapshot (`N=360`) + `wiki_alias_items` + `L_eval`. |
| 5 | ≥3 seeds or caveat | PASS — 3 seeds on primary `0.5B → 1.5B`; single-seed pilot clearly flagged before sweep. |
| 6 | Exact tests for small n | PASS — Two-sided exact McNemar + entity-clustered bootstrap CIs. |
| 7 | Train/cal/eval/align disjointness | PASS — `audit_four_frame_disjointness` + `audit_alignment_disjointness` (entity, prefix, template, `L_cal` vs `L_eval`). |
| 8 | Non-tautological metric | PASS — Forced-choice MCQ over full active relation value pool (~50–60 choices, chance < 0.02) + bare Target $B$ baseline + greedy EM + `ΔlogP` bits gain. |
| 9 | Canonical recipe / diff | PASS — All training uses `ccbg.recipes.resolve_recipe(args)` logged via `recipe.record()`; `ccbg recipe diff` run before GPU. |
| 10 | dtype/hardware plan | PASS — `float32` on ROCm (`float16` backbone only for 3B); cache keys include `dtype`. |
| 11 | Smoke + compute estimate | PASS — CPU `--smoke` exercises all stages + checkpointing; GPU 1 pilot sizes full sweep. |
| 12 | Fluency constraint | PASS — `L_eval PPL_ratio` and `ΔKL_prose` logged ungated and gated on every arm. |
| 13 | Claim wording drafted | PASS — Claims scoped to exact tested pairs, bands, solvers, and step counts in `docs/16_lab_report_10_cross_model_transfer.md`. |

### Code-Level Checklist (`ccbg-transformer-knowledge/references/redteam_checklist.md`)
- **#1 Unstratified slicing:** Log `rel_first` and `ent_first` separately across all `2N` eval prompts (no head-only truncation).
- **#2 Dead templates:** Verify all `FOUR_FRAMES` enter `train_sidecar_cartridge`.
- **#3 Self-match leakage in `K_train`:** Extract `K_train` from train canonical prompts (`pos >= 1`, `ABTT-3`) and query with disjoint `EVAL` prompts; assert `mean_max_cos_in < 0.9999`.
- **#4 Padding side indexing:** Use explicit left-padding for generation/CE/KL tails (`logits[:, -k:, :]`) and explicit `seq_len - 1` indexing for right-padded prefix activation extraction (`collect_prefix_activations`).
- **#5 KL reduction on `[B, T, V]`:** Always use `ccbg.env.safe_kl_div` which divides by `B * T` (never raw `F.kl_div(..., reduction="batchmean")`).
- **#6 Base-cache key collisions:** Hash exact prompt list via SHA-1 in cache/activation keys.
- **#7 Active value set:** MCQ candidates restricted to active stored values per relation (`{f["val"] for f in facts if f["relation"] == rel}`).
- **#9 Step/batch matching:** Stage 2C matched scratch control uses identical `batch_size`, `lr`, `K` steps, and recipe as `W_down` snap.
- **#11 Conditioning / scaling catch (pre-run fix):** Added linear scalar buffers `in_scale`, `out_scale` to `SidecarLayer` so AdamW steps are well-conditioned across residual RMS scales without breaking affine folding.
- **#12 Ingress calibration:** Train `PreBandIngressGate` on `CAL_NULL` with identical positive/negative frames; calibrate `tau_g_logit` out-of-template on disjoint `CAL_FRAMES`.

**Audit verdict:** `GO` (all blocking items resolved in design before implementation).
