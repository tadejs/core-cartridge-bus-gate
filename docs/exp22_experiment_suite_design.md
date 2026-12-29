# Experiment 22 Real-Data Experiment Suite Design: OOD-Silence Regularization & Index-Free Provenance (`K_train = None`, `0 KB`)

**Target File:** `docs/exp22_experiment_suite_design.md`  
**Branch / Base Commit:** `exp/exp22-ood-silence` (`e3a8d62`, branched from `main` at `89c8004`)  
**Companion Technical Spec:** `docs/exp22_ood_silence_design.md`  
**Scope:** Real-data experimental protocol, ablation matrix, anti-confound assertions, statistical methodology, and quantitative falsification criteria testing whether **OOD-silence regularization** (`ccbg/ood_silence.py`) eliminates the $O(N_{\text{ent}})$ compile-time `K_train` entity-key store (`0 KB` index) across all five real-world CCBG challenges.

---

## 0. Frozen Data Assets & Model Selection

### 0.1 Frozen Real-World Datasets

| Asset | Path / Availability | Frozen Integrity Hash | Contents & Role |
|---|---|---|---|
| **Primary Wikidata Snapshot** | `data/wikidata_exp17_snapshot.json` (in repo, **immutable**) | Payload SHA-256: `e5a384d21f9f4267228e865279ec90a4401a960e7258a8db7ac228cbfda87614` (file SHA-256: `1eca9f7d...`) | 3 domains (`cinema`, `literature`, `institutions`), 6 stored relations, 8 `cal_neg_relations`, 6 `pool5_unstored_relations`; `in_db_entities=180` (`360` multi-token facts, `720` eval prompts), `cal_null_entities=36`, `ood_entities=30`, `old_world_popular=24` (`48` facts / `96` prompts), `cf_entities=24` (`48` deranged facts / `96` prompts), `pool5_queries=60`, `wiki_alias_items=496` (`124` entities), `wiki_mixed_bus=24`. |
| **OOD-Silence Training Pool (Sidecar)** | `data/wikidata_exp22_ood_silence_pool.json` (new frozen sidecar; **never mutates snapshot**) | Verified at build + startup via `audit_ood_silence_zero_overlap(...)["sha256"]` | `180` strictly disjoint, 5-model-screened real long-tail Wikidata entities (`60/domain`), matched 1:1 in domain, length, `"The "` prefix rate, and tokenization to `in_db_entities` (sourcing plan in **Section 8**). |
| **Core Benchmarks (`ccbg.benchmarks`)** | In-code deterministic (`build_all_benchmarks()`) | Deterministic | `L_cal` (12 prose passages), `L_eval` (12 held-out prose passages), `R_cal` (36), `R_eval` (36), `C_cons_eval` (36), `F_cal` (36), `ADVERSARIAL_FORMAT_SWAP["PURE_R_SHORT_WH"]` (16), `AXIS1_FORMAT_BALANCED_CAL` (72). Defines `core_88 = (36*R_eval + 36*C_cons_eval + 16*PURE_R_SHORT_WH) / 88`. |
| **Optional Secondary Prior-Interference Slice** | `/mnt/storage/tadej/reasoning-core-cache/datasets/counterfact.json` (45 MB, locally cached; skipped gracefully if absent) | Loaded deterministically (`seed=7`) via `ccbg.realworld_benchmarks.load_counterfact_benchmark` | `n_facts=100`, `n_stored_rels=24`, `n_ood=48`, `n_unstored_rel=48`, `n_neighborhood=48`, `n_generation=48`; includes official raw paraphrases, clean paraphrases, and `neighborhood_items` specificity checks. |

### 0.2 Target Models (Ungated Primary Pair + Optional Cross-Family Control)

| Role | Model ID | Width / Depth (`d`, `d_ff`, `L`) | Iso-Param 5-Layer Bands (`MODEL_DEPTH_BANDS`) | Why Selected |
|---|---|---|---|---|
| **Primary 1 (Small, Ungated)** | `Qwen/Qwen2.5-0.5B-Instruct` | `d=896`, `d_ff=4864`, `24L` | `early_mid=[4..8]`, `late_mid=[15..19]`, `deep_late=[19..23]` | Fast iteration for full sweeps (`weight`, `kl_weight`, `token_mode`, 3 seeds, sharding); `exp17` baseline has `eval_em=0.886` (`r=4`), `g_rel_prose_block_rate=0.0833`, `no_K_train AUROC=0.514–0.548`. |
| **Primary 2 (Medium, Ungated)** | `Qwen/Qwen2.5-1.5B-Instruct` | `d=1536`, `d_ff=8960`, `28L` | `early_mid=[5..9]`, `late_mid=[18..22]`, `deep_late=[23..27]` | Tests $1.71\times$ wider hidden dimension (`d=1536` vs `896`), non-zero pretrained `old_world_popular` (`base_em > 0`, unlike `0.5B`'s `0.0` sentinel), **and reproduces the exact `g_rel_prose_block_rate = 0.0` bug** observed at `early_mid` in `exp17`/`exp20` (`ppl_u = ppl_g = 1.027`). |
| **Optional Cross-Family Control (Ungated Mirror)** | `unsloth/Llama-3.2-1B-Instruct` (only if cached/reachable; ungated mirror already in local HF cache) | `d=2048`, `d_ff=8192`, `16L` | `early_mid=[3..7]`, `late_mid=[10..14]`, `deep_late=[11..15]` | High pretrained factual prior (`WIKI_CF orig_em_base=0.458`, strong `old_world_popular` where Vanilla ungated `OldRet` drops to `0.51–0.58` at `early_mid` and `0.31–0.38` at `late_mid`/`deep_late`), providing the sharpest test of whether OOD-silence protects pretrained popular facts without gating. |

All models use `arch="gate_up_down"` (`gate_proj`, `up_proj`, `down_proj`), pure rsLoRA scaling $s = \sqrt{16/r} / \sqrt{3}$, matched `batch_size_eff = 48`, `epochs = 24`, `min_steps = 450` (strictly $\ge 400$, Red-Team Check #9), `lr = 2.5e-3` (5% warmup + cosine to 10%), `kl_weight = 3.5` (last-16-token forward KL on `L_cal + R_cal`), and zero-mutation parallel forward hooks (`max_abs_restore_diff == 0.0`).

---

## 1. Suite 1 — Core Hypothesis: Index-Free OOD-Silence vs. `K_train` (`WIKI_NEW`)

### 1.1 Scientific Hypothesis
> **H1 (Index-Free Provenance):** Training a `gate_up_down` MLP cartridge with the live composed SwiGLU relative-energy silence penalty $\mathcal{L}_{\text{sil}}$ (`ccbg.ood_silence.compute_ood_silence_loss`, `warmup_frac=0.10`, `ramp_frac=0.20`, `null_act_weight=0.0`) on strictly disjoint, distribution-matched OOD entities (`data/wikidata_exp22_ood_silence_pool.json`) drives $\|\Delta\mathrm{MLP}(h_{\text{ood}})\|_2 / \|y^{(0)}\|_2 \to 0$ while keeping $\|\Delta\mathrm{MLP}(h_{\text{in}})\|_2$ large via value-masked CE—enabling a **`0 KB` index-free** 1-pass (`LocalMidBandEgress(index_free=True)`) and 2-pass (`Axis2Gate(index_free=True)`) egress gate to match or beat `K_train` (`jl64`, `simhash_1layer_256bit`) in OOD AUROC and `Pareto90` abstention while retaining Eval EM, Alias EM, and Core integrity.

### 1.2 Experimental Arms & Sweep Matrix

Every arm is trained and evaluated on the **exact same frozen splits** (`in_db_entities=180`, `360` facts, `720` balanced eval prompts; `cal_null_entities=36` for `CAL`; `ood_entities=30` across **both domain relations × 2 eval frames = 120 OOD eval prompts** so all 6 stored relations are covered equally).

| Arm | Cartridge Training Config | Provenance Index Evaluated | `index_kb` (`0.5B` / `1.5B`) | Purpose |
|---|---|---|---|---|
| **Arm A (Vanilla + `K_train`)** | `ood_silence_weight=0.0, ood_kl_weight=0.0, null_act_weight=0.0` (plus a reference row at legacy `null_act_weight=0.08` on `seed=7` to bridge directly to `exp17`) | `dedup_ent_fp16` (5L), `jl64` (5L), `jl64_1layer` ($\ell_0$), `simhash_1layer_256bit` ($\ell_0$), `sign_1bit` (5L) | `1,583.75 / 2,715.00` (`dedup`), `121.25 / 127.50` (`jl64`), `24.25 / 25.50` (`jl64_1L`), `7.38 / 8.63` (`simhash_1L`) | Strongest existing `K_train` baseline (`LocalMidBandEgressCos` with `first_layer_1pass` + raw key cosine). |
| **Arm B (Vanilla + `0 KB` Index)** | Same trained Vanilla cartridge as Arm A (`ood_silence_weight=0.0, ood_kl_weight=0.0, null_act_weight=0.0`) | `index_free_1pass` (`LocalMidBandEgress(index_free=True)`) & `index_free_2pass` (`Axis2Gate(index_free=True)`) | **`0.00 / 0.00`** | Causal control isolating the effect of the new factorized composed `ΔMLP` scorer *without* OOD-silence training. |
| **Arm C1 (OOD-Silence Weight Sweep + `0 KB`)** | `ood_silence_weight ∈ {0.5, 2.0, 5.0, 10.0}`, `ood_kl_weight=0.0`, `null_act_weight=0.0`, `token_mode="weighted_all"` (`crit_weight=0.5`) | `index_free_1pass`, `index_free_2pass` (+ full `K_train` comparators logged on the same cartridge for apples-to-apples inspection) | **`0.00 / 0.00`** | Maps the Recall–Silence–Alias Pareto frontier and identifies the optimal `ood_silence_weight*`. |
| **Arm C2 (Reverse-KL Output Anchor + `0 KB`)** | `ood_silence_weight ∈ {0.0, 2.0, weight*}`, `ood_kl_weight ∈ {0.0, 0.25}`, `kl_direction="reverse"` (plus 1 `"forward"` control at `weight=2.0, kl_weight=0.25` on `0.5B`) | `index_free_1pass`, `index_free_2pass` | **`0.00 / 0.00`** | Tests whether output-level reverse KL closes the gap between MLP-norm silence and 2-pass $\Delta\mathrm{KL}$ / 1-pass `vocab_margin` without hurting recall. |
| **Arm C3 (`token_mode` Ablation, `0.5B`)** | `ood_silence_weight=2.0, ood_kl_weight=0.0`, `token_mode ∈ {"weighted_all", "ent_and_last", "all_non_pad"}` | `index_free_1pass`, `index_free_2pass` | **`0.00 / 0.00`** | Verifies whether `weighted_all` beats `ent_and_last` (which can leak spikes on intermediate tokens) and `all_non_pad` (which dilutes `t_ent`/`t_last`). |
| **Arm C4 (Depth-Band Control: `late_mid`)** | Vanilla (`0.0`) vs OOD-Silence (`weight*`, `kl_weight*`) at `late_mid` (`[15..19]` on `0.5B`, `[18..22]` on `1.5B`) at `r=4` | `index_free_1pass`, `index_free_2pass` vs `dedup_ent_fp16`, `jl64`, `simhash_1layer_256bit` | **`0.00 / 0.00`** | Crucial test: `exp17` showed `K_train` collapses to `0.59–0.71` OOD AUROC at `late_mid` on Qwen; tests if OOD-silence succeeds where `K_train` fails. |

**Multi-Seed Replication:**
- `Qwen2.5-0.5B-Instruct`: 3 seeds (`7, 42, 101`) at `early_mid, r=4` for Arm A/B (Vanilla) and Arm C (primary `weight*` and `weight* + kl=0.25`). Single seed (`7`) for full sweep grid (`0.5, 2.0, 5.0, 10.0`), `token_mode` ablations, `r=2` stress test, and `late_mid`.
- `Qwen2.5-1.5B-Instruct`: 2 seeds (`7, 42`) at `early_mid, r=4` for Vanilla and primary OOD-Silence; single seed (`7`) for weight sweep `{0.5, 2.0, 5.0, 10.0}`, `kl_weight=0.25`, `r=2`, and `late_mid`.
- `unsloth/Llama-3.2-1B-Instruct` (optional cross-family): seed `7` at `early_mid, r=4` (Vanilla vs `weight ∈ {2.0, 5.0}`, `kl_weight ∈ {0.0, 0.25}`) + `late_mid, r=4`.

### 1.3 Mandatory Metrics Logged per Run

All runs log the following structured JSON fields (with `bad_finite == 0` assertion before writing):
1. **Recall & Paraphrase Generalization:**
   - `eval_em` (exact normalized multi-token match over all `720` prompts), `eval_em_rel_first` (`360`), `eval_em_ent_first` (`360`), `eval_token_f1`, `first_tok_acc`, `train_em`, `gen_gap = train_em - eval_em`, `alias_em` (`496`), `alias_gap = eval_em - alias_em`.
2. **Exact Footprint & Information-Theoretic Compression (`compute_footprint_accounting`):**
   - `n_params`, `weights_kb_fp16`, `g_rel_pre_kb_fp16`, `egress_kb_fp16` (`0.03 KB` index-free), `index_kb_fp16` across all 7 provenance specs (`index_free`, `simhash_1layer_256bit`, `jl64_1layer`, `jl64`, `sign_1bit`, `dedup_ent_fp16`, `raw_fp16`), `total_cartridge_kb_fp16`.
   - `H_base_bits_total`, `H_edit_bits_total`, `ig_bits_total`, `sum_log2_V`, `dataset_max_bpp = sum_log2_V / n_params`, `bits_per_weight_param = (eval_em * sum_log2_V) / n_params`, `ig_bpp_weight = ig_bits_total / n_params`, `bits_per_total_param_equiv` and `ig_bpp_total = ig_bits_total / (total_bytes / 2)` reported for every provenance mode.
3. **1-Pass & 2-Pass Provenance / OOD Gating (BOTH Ungated Axis-2 AND 2-Stage Gated):**
   - 1-pass `index_free_1pass` (`LocalMidBandEgress(index_free=True)`) and 2-pass `index_free_2pass` (`Axis2Gate(index_free=True)`):
     - `auroc_axis2_ungated_ood`, `auroc_2stage_in_vs_ood`, `fpr90_ood` (both ungated and 2-stage)
     - `auroc_2stage_in_vs_old`, `auroc_2stage_in_vs_pool5`
     - `pareto_table` at `cal_tpr ∈ {0.80, 0.90, 0.95}` calibrated strictly on `cal_qas`: `tau_c`, `gated_em` (assert `gated_em <= eval_em`!), `gated_answer_rate`, `ood_abstain_rate` (`Pareto90`), `old_abstain_rate`, `pool5_abstain_rate`.
     - Raw diagnostic feature means and AUROCs: `rel_write_last`, `rel_write_max`, `rel_write_mean` on `IN_DB`, `WIKI_ALIAS`, `OOD`, `OLD_WORLD_POPULAR`, `POOL5`, and `L_eval` prose, plus `rel_write_in_to_ood_ratio = mean(rw_max_in) / max(mean(rw_max_ood), 1e-6)`.
   - Same exact metrics for `K_train` comparators (`dedup_ent_fp16`, `jl64`, `jl64_1layer`, `simhash_1layer_256bit`) on the same cartridge and eval splits.
4. **Core Integrity:**
   - `prose_ppl_ungated`, `ppl_u = prose_ppl_ratio_ungated`, exact corpus token-weighted `ppl_g = prose_ppl_ratio_gated` (computed identically to `scripts/run_exp19_sharded_multicartridge.py:_compute_exact_gated_ppl_ratio`, NOT the linear approximation in `exp17:1866`!).
   - `core_88_acc`, `core_ret_88 = core_88_acc / base_core_88_acc`, `R_eval_acc`, `R_ret = R_eval_acc / base_R_eval_acc`, `C_cons_acc`, `ADV_SHORT_WH_R_acc`.
   - `old_world_popular_em_ungated`, `old_world_retention_ungated`, **`old_world_popular_em_gated`**, **`old_world_retention_gated`** (explicitly flagging `base_old_world_em == 0.0` as `N/A (base=0)` on `Qwen2.5-0.5B` instead of masking it as `1.000`).
   - `POOL5` unstored-relation bleed: `pool5_delta_kl_ungated`, `pool5_delta_kl_gated`, `pool5_entity_specific_bleed_rate` (fraction of `POOL5` outputs matching either stored value of that entity), `pool5_global_stored_val_rate` (fraction matching any active stored value), `pool5_abstain_rate`.
5. **4-Way Error Taxonomy (Strict Red-Team Check #7 Precedence):**
   - Define `active_val_set = {normalize_answer(f["value"]) for f in facts}`, `ent_to_vals[ent] = {normalize_answer(f["value"]) for f in facts if f["entity"] == ent}`, and `rel_val_sets[rel] = {normalize_answer(f["value"]) for f in facts if f["relation"] == rel}`.
   - For each incorrect eval prediction `p_norm != gold_norm`, classify in **strict precedence order**:
     1. `same_ent_other_rel_bleed`: `p_norm in ent_to_vals[ent]` (checked **first**!)
     2. `same_rel_ent_collision`: `p_norm in rel_val_sets[rel]`
     3. `other_rel_ent_collision`: `p_norm in active_val_set`
     4. `non_cartridge_drift`: otherwise (not in `active_val_set`).
6. **Optimization, Geometry & Reversibility Diagnostics:**
   - `delta_rel_fro_norm` (overall and per-projection `gate_proj`/`up_proj`/`down_proj`), `effective_rank_mean` (exact thin-QR SVD, assert `<= rank + 1e-3`), `ce_start`, `ce_end`, `ood_sil_loss_end`, `ood_kl_loss_end`, `nan_grad_skips`, `max_abs_restore_diff` (assert `== 0.0` bit-for-bit on both weights and logits).

---

## 2. Suite 2 — Pretrained Prior Interference (`WIKI_CF` + Optional `CounterFact`)

### 2.1 Primary Self-Contained Slice: `WIKI_CF` (`24` Popular Entities, `48` Counterfactual Facts)
- **Dataset:** `snapshot["cf_entities"]` (`24` famous real Wikidata entities, `8/domain`, deterministically deranged to a different real object of the same relation; `48` facts, `96` balanced eval prompts).
- **Models & Bands:**
  - `Qwen2.5-0.5B-Instruct`: `early_mid`, `late_mid`, `deep_late` (`r=4`).
  - `Qwen2.5-1.5B-Instruct`: `early_mid`, `deep_late` (`r=4`, where Vanilla `orig_em_base = 0.240`, `cf_override_em = 0.729` at `early_mid` and `1.000` at `deep_late`).
  - Optional `unsloth/Llama-3.2-1B-Instruct`: `early_mid`, `deep_late` (`r=4`, where `orig_em_base = 0.458`, Vanilla `cf_override_em = 0.885` / `1.000`).
- **Arms:** Vanilla (`ood_silence_weight=0.0, ood_kl_weight=0.0`) vs OOD-Silence (`weight=weight*`, `kl_weight ∈ {0.0, 0.25}`).
- **Disjointness & Zero-Shot Popularity-Shift Property:**
  - `ood_silence_entities` is audited strictly disjoint from **both** `cf_entities` and `old_world_popular` (`audit_ood_silence_zero_overlap` verifies zero QID, normalized label, and alias overlap across all 5 snapshot splits).
  - Crucially, `ood_silence_entities` are **long-tail** (`sitelinks ∈ [1, 12]`), whereas `old_world_popular` (`24` untouched famous entities) are **high-prior famous** entities. Therefore, evaluating `old_world_popular` retention and `OOD` abstention under a `WIKI_CF` cartridge tests whether OOD-silence generalizes zero-shot from long-tail silence negatives to **high-prior famous non-edited entities**!
- **Metrics:** `cf_override_em` (`rf`/`ef`), `orig_prior_bleed_em` (fraction still emitting `orig_value`), `orig_em_base`, `orig_em_restored`, `restoration_exact` (`True`), `max_abs_restore_diff` (`0.0`), `old_world_retention_ungated`, `old_world_retention_gated`, `ppl_u`, `ppl_g`, `core_88`, `R_ret`, and 1-pass/2-pass index-free AUROC separating `WIKI_CF` (`96`) vs `old_world_popular` (`96`) and vs `ood_entities` (`120`).
- **Key Question:** Does OOD-silence protect `old_world_popular` famous entities from counterfactual bleed *even ungated* (`old_world_retention_ungated` lift) without increasing `orig_prior_bleed_em` on the edited `cf_entities`?

### 2.2 Optional Secondary Slice: `CounterFact` (`ccbg/realworld_benchmarks.py`)
- **Activation Condition:** Automatically enabled when `/mnt/storage/tadej/reasoning-core-cache/datasets/counterfact.json` exists locally (currently present, 45 MB); cleanly skipped with `"enabled": false` on minimal environments without external datasets.
- **Configuration:** `load_counterfact_benchmark(n_facts=100, n_stored_rels=24, n_ood=48, n_unstored_rel=48, n_neighborhood=48, n_generation=48, seed=7)` at `early_mid, r=4` on `Qwen2.5-1.5B-Instruct` (Vanilla vs OOD-Silence `weight*, kl_weight*`).
- **Zero-Leakage OOD-Silence Pool for `CounterFact`:** Drawn **exclusively** from `ds["null_anchor_prompts"]` (whose `null_anchor_subjects` are already verified 100% disjoint from `in_db_subjects`, `ood_subjects`, `neighborhood_subjects`, and `cal_gate_subjects` by `audit_realworld_disjointness(ds)["all_clean"] == True`, with zero prompt overlap against `train_prompts`, `cal_prompts`, and `eval_prompts`).
- **Metrics:** Efficacy (clean eval + official raw `paraphrase_prompts`), `neighborhood_items` specificity (true-fact retention on same-relation neighbors that share target domain!), `adv_lex_items` lexical-overlap distractor rejection, 1-pass & 2-pass index-free OOD AUROC (`in_db` vs `ood_cf` and vs `neighborhood`), `ppl_u`/`ppl_g`, `max_abs_restore_diff == 0.0`.

---

## 3. Suite 3 — Multi-Relation, Heavy-Tailed & Multi-Token Density

### 3.1 Real-World Relation Profile in `data/wikidata_exp17_snapshot.json`
The 360 stored facts span 6 real relations with sharply differing value lengths, cardinalities, and syntactic structures:

| Domain | Relation | `N_facts` | Unique Values | Mean Answer Words | Multi-Word Fraction | Structural Challenge |
|---|---|---:|---:|---:|---:|---|
| `cinema` | `director` | 60 | 60 / 60 | 2.12 | 100% | Pure multi-token person names (max entropy) |
| `cinema` | `composer` | 60 | 44 / 60 | 2.10 | 97% | Heavy-tailed repeated composers + cross-rel risk with `director` |
| `literature` | `author` | 60 | 59 / 60 | 2.17 | 100% | Pure multi-token person names |
| `literature` | `publisher` | 60 | 55 / 60 | 2.25 | 75% | Corporate/imprint names with common suffix tokens (`Press`, `Books`) |
| `institutions` | `headquarters` | 60 | 58 / 60 | 1.35 | 25% | Predominantly 1-word city names (short target, strong pretrained city priors) |
| `institutions` | `founder` | 60 | 59 / 60 | 2.43 | 93% | Longest multi-token person/entity names |

### 3.2 Protocol & Rank-Matched Capacity Stress Test
- **Matched Rank Comparison (`r ∈ {2, 4}`):** Run Arm A, Arm B, and Arm C (`weight*`, `kl_weight*`) at both:
  - **`r = 4` (primary capacity regime):** `345,600` params (`675 KB`) on `0.5B`; `629,760` params (`1,230 KB`) on `1.5B`.
  - **`r = 2` (tight capacity stress test):** `172,800` params (`337.5 KB`) on `0.5B`; `314,880` params (`615 KB`) on `1.5B`. Tests whether OOD-silence steals scarce low-rank subspace from factual storage when the cartridge is near saturation, and whether eliminating `K_train` yields a net **positive** `ig_bpp_total` gain!
- **Per-Relation Diagnostics Logged for Every Arm:**
  - Per-relation `eval_em` (`rf`/`ef`), `eval_token_f1`, `H_base_bits_mean`, `H_edit_bits_mean`, `ig_bits_total`, `ig_bpp_weight`, `ig_bpp_total`, `dataset_max_bpp`.
  - Per-relation 4-way error taxonomy (`same_ent_other_rel_bleed`, `same_rel_ent_collision`, `other_rel_ent_collision`, `non_cartridge_drift`).
  - Per-relation `rel_write_max` mean on `IN_DB` vs `OOD` (detecting whether silence collapses differentially on short-answer `headquarters` vs long-answer `founder` or heavy-tailed `composer`).

---

## 4. Suite 4 — Natural Paraphrase & Alias Generalization (`WIKI_ALIAS` & Disjoint Frames)

### 4.1 The Alias-Collapse Failure Mode
The single sharpest theoretical failure mode of OOD-silence is **lexical over-sharpening**: if `gate_proj`/`up_proj` learn to silence every surface string not token-for-token identical to `in_db_entities[i]["label"]`, then genuine surface-shifted aliases in `WIKI_ALIAS` (`496` prompts across `124` entities) will be treated as OOD entities—silencing `ΔMLP` and collapsing both `alias_em` and `alias_egress_hit_rate`.

Crucially, `WIKI_ALIAS` contains two structurally distinct strata:
- **Substring-overlapping aliases:** `168 / 496` (`33.9%`, e.g., `"The Secret of Bacchus"` $\leftrightarrow$ `"Secret of Bacchus"`).
- **Non-substring semantic/alternate aliases:** `328 / 496` (`66.1%`, zero substring overlap with primary label — hardest test of true semantic vs lexical entity matching!).

### 4.2 Alias & Frame Generalization Protocol
On every run in Suite 1 (all weights, `kl_weight`, `token_mode`, and ranks):
1. Evaluate all `720` disjoint `EVAL_FRAMES` prompts split by word order (`360 rel_first`, `360 ent_first`) and log `gen_gap = train_em - eval_em` and `order_asymmetry = |eval_em_rel_first - eval_em_ent_first|`.
2. Evaluate all `496` `WIKI_ALIAS` prompts, reporting **overall**, **substring-overlap (`168`)**, and **non-substring (`328`)** strata separately:
   - `alias_em_ungated`, `alias_em_gated` (at `cal_tpr=0.90`), `alias_token_f1`, `alias_gap = eval_em - alias_em`.
   - **`alias_rel_write_mean`** and **`alias_to_eval_rw_ratio = mean(rw_max_alias) / mean(rw_max_eval)`** (directly measures whether OOD-silence is suppressing aliases!).
   - **`alias_egress_hit_rate`** (fraction of `WIKI_ALIAS` prompts accepted as `HIT` at `tau_c(cal_tpr=0.90)` for `index_free_1pass`, `index_free_2pass`, and `K_train` `LocalMidBandEgressCos`).
   - **`alias_auroc_vs_ood`** (AUROC separating `WIKI_ALIAS` `496` from `OOD` `120` using `c_local` and raw `rel_write_max`, compared directly against `K_train` `s_key_cos_max` `alias_auroc_vs_ood` — testing whether semantic MLP write outperforms surface-sensitive `K_train` cosine on non-substring aliases!).
3. **Alias-Protection Guard Verification:** Confirm `audit_ood_silence_zero_overlap(..., check_substrings=True, check_rare_tokens=True)` passes before training so no OOD-silence negative can accidentally match or share a rare content token with any `in_db` entity or `wiki_alias_items` surface form.

---

## 5. Suite 5 — Realistic `g_rel` Separability & Prose Calibration Fix

### 5.1 Root-Cause Diagnosis of the `exp17`/`exp20` `g_rel` Prose Bug
In `scripts/run_exp17_wikidata_compression.py:700-745`, `fit_wikidata_preband_ingress_gate` exhibits `g_rel_prose_block_rate = 0.000` on `Qwen2.5-1.5B` (`early_mid`) and `0.0833` on `Qwen2.5-0.5B` (`early_mid`) because of two structural bugs:
1. **Negative-class drowning in `neg_fit`:** `neg_fit` contains `36 × 8 × 4 = 1,152` QA-formatted `cal_neg_relations` prompts plus only **`12`** truncated `L_cal` prose strings (`< 1%` of negatives). Under L2-regularized `LogisticRegression(C=0.05)`, the hyperplane focuses almost entirely on QA relation keywords and leaves free-form prose on the positive side of the margin at early layers.
2. **Prose omission from `neg_cal` threshold calibration:** `neg_cal` (`lines 715, 731`) evaluates **only** `cal_neg_relations` QA prompts—never `L_cal` prose—so `neg_p95` is completely blind to prose logit drift when choosing `tau_g_logit`.

### 5.2 Controlled A/B Protocol (`legacy_g_rel` vs. `prose_calibrated_g_rel`)
On the **exact same trained cartridges** (Vanilla and OOD-Silence `weight*` at `early_mid, r=4` on both `Qwen2.5-0.5B` and `Qwen2.5-1.5B`, plus `late_mid` control):

| Ingress Variant | `pos_fit` | `neg_fit` | `pos_cal` / `neg_cal` (Threshold `tau_g_logit`) | Held-Out `EVAL` (100% Disjoint) |
|---|---|---|---|---|
| **Legacy `g_rel`** | `cal_null_entities × stored_rels × (TRAIN + GREL_EXTRA)` (`864`) | `cal_null_entities × cal_neg_rels × (TRAIN + GREL_EXTRA)` (`1,152`) + raw `F_cal[:24]`, `R_cal[:24]`, `L_cal[:12]`, `AXIS1_FORMAT_BALANCED_CAL` | `cal_null_entities × stored_rels × CAL_FRAMES` vs `cal_null_entities × cal_neg_rels × CAL_FRAMES` (reproduces exact `exp17` bug!) | `L_eval` (12 prose), `POOL5` (60), `WIKI_NEW` eval (720), `WIKI_ALIAS` (496), `OOD` (120) |
| **Prose-Calibrated `g_rel`** | Same `864` positive QA prompts (identical frames to `neg_qa`) | Same `1,152` `cal_neg` QA prompts **PLUS** multi-window `L_cal` prose chunks (`12` full passages + `48` non-overlapping/sliding prefix windows from `L_cal` ONLY, upweighted via explicit sample weights so `{cal_neg_qa, L_cal_prose, R_cal+F_cal}` receive balanced negative mass `0.50 / 0.30 / 0.20` while keeping `class_weight="balanced"` between `pos` and `neg`) | `pos_cal` unchanged; `neg_cal` includes **both** `cal_neg_qa` AND held-out-window `L_cal` prose + `R_cal` (`neg_p95 = max(q95(neg_qa_z), q95(neg_prose_z))`, `tau_g_logit = neg_p95 + 0.25 * max(0, pos_q02 - neg_p95)` if `pos_q02 >= neg_p95` else `pos_q02`, capped so `cal_tpr >= 0.95`) | Same exact held-out `L_eval` (12), `POOL5` (60), `WIKI_NEW` (720), `WIKI_ALIAS` (496), `OOD` (120) |

> **Anti-Shortcut Guard (Red-Team Check #12):** Because `pos_fit` and `neg_qa` still share 100% identical QA frames (`TRAIN + GREL_EXTRA`) while `L_cal` prose is added as an explicit negative subdomain (never touching `L_eval` or `POOL5`), `g_rel` must reject *both* unstored QA relations (`POOL5`) and non-QA prose (`L_eval`) without relying on `"Answer:"` formatting shortcuts alone.

### 5.3 Mandatory `g_rel` Metrics (Reported for Both Legacy & Prose-Calibrated)
- `g_rel_auroc_in_vs_uns` (`WIKI_NEW` eval `720` vs `POOL5` `60`)
- `g_rel_auroc_in_vs_prose` (`WIKI_NEW` eval `720` vs `L_eval` `12` + sentence/window splits of `L_eval`)
- `g_rel_pass_rate_in` (`720`), `g_rel_pass_rate_alias` (`496`), `g_rel_block_rate_uns` (`60`), `g_rel_prose_block_rate` (`12`)
- `ppl_u` vs exact corpus token-weighted `ppl_g` (verifying `ppl_g <= 1.005` on `Qwen2.5-1.5B` once prose is blocked!)
- **Both ungated and 2-stage gated** `eval_em`, `alias_em`, `old_world_retention`, `pool5_delta_kl`, and `auroc_ood` (`1-pass` & `2-pass`).

---

## 6. Suite 6 — Multi-Cartridge Sharding & Mixed-Turn Composition (`ccbg/sharding.py` & `WIKI_MIXED_BUS`)

### 6.1 Real-Data `K=3` Multi-Cartridge Sharding (Two Topologies)
Partition the frozen `180` real Wikidata `in_db_entities` (`360` facts) into `K = 3` independent shards (`60` entities / `120` facts per shard, `early_mid`, `r = 2` per shard as primary so total bank weight is $3 \times r=2 = 6$ total rank-equivalent, with an `r = 4` check on `0.5B` if single-shard EM $< 0.85$):

1. **Topology S1 — `K=3` Disjoint-Schema Domain Shards:**
   - Shard 0 (`cinema`): 60 film entities, relations `("director", "composer")`
   - Shard 1 (`literature`): 60 book/work entities, relations `("author", "publisher")`
   - Shard 2 (`institutions`): 60 institution entities, relations `("headquarters", "founder")`
   - *Tests:* Disjoint entities **and** disjoint relation schemas.
2. **Topology S2 — `K=3` Same-Schema Stratified Shards:**
   - Each shard $k \in \{0, 1, 2\}$ receives `20 cinema + 20 literature + 20 institutions` entities (`60` entities / `120` facts, deterministic round-robin after QID sort), sharing **all 6 identical stored relations** across all 3 shards with strictly disjoint entities.
   - *Tests:* Pure entity-identity routing when `g_rel` schema gates **cannot** distinguish shards!

**Independent Compilation & Zero Cross-Shard Leakage Rule:**
- Every OOD-silenced shard $k$ is compiled using **only** `data/wikidata_exp22_ood_silence_pool.json` (`180` external disjoint entities; paired with shard $k$'s stored relations)—**NEVER** using entities from sibling shards $j \neq k$ during training! This preserves true modular independent shard compilation.
- Each shard's `LocalMidBandEgress(index_free=True)` is calibrated strictly on `cal_qas` of shard $k$ vs `cal_null_entities` + `known_ent_neg_anchors` + `F_cal` (and cross-shard `cal_qas` from sibling shards $j \neq k$ at bank-assembly calibration time, never `EVAL_FRAMES`).
- Bank-wide `tau_shard` is calibrated strictly via `calibrate_tau_shard(cal_in_scores, cal_ood_scores, target_tpr=0.95)` (`ccbg/sharding.py:526-570`) where `cal_in_scores` are owning-shard scores on `cal_qas` and `cal_ood_scores` are **bank-wide maxima** $\max_{k \in \{0,1,2\}} s_k(x)$ over `cal_null_entities` (`CAL_FRAMES`), explicitly accounting for $K$-shard extreme-value inflation.

### 6.2 Sharding Comparator Matrix (Executed on Both S1 and S2)

| Mode | Cartridge Training | Index Storage (`K=3`) | Routing / Mounting Mechanism |
|---|---|---|---|
| **M1a: `additive_sum` (Vanilla)** | Vanilla (`weight=0.0`) | `0 KB` | `mount_additive_sum(model, bank.shards)` ($W + \sum_{k=1}^3 \Delta W_k$, 1 pass, zero router) |
| **M1b: `additive_sum` (OOD-Silence)** | OOD-Silence (`weight*, kl_weight*`) | `0 KB` | `mount_additive_sum(model, bank.shards)` — direct empirical test of Section 5.2 crosstalk suppression! |
| **M2a: `ktrain_top1` / `top2_fallback` (`jl64`)** | Vanilla | `K=3` JL-64 fp16 (`121.25 KB` on `0.5B`) | `ShardedCartridgeBank.route_with_egress_fallback(..., mode="jl64")` |
| **M2b: `ktrain_top1` / `top2_fallback` (`simhash_1layer_256bit`)** | Vanilla | `K=3` 1-layer 256-bit SimHash (`7.38 KB` on `0.5B`) | 1-layer $\ell_0$ 256-bit packed SimHash top-1 (+ top-2 fallback) routing |
| **M3a: `rel_write_delta_a` (`0 KB`)** | OOD-Silence (and Vanilla control) | **`0.00 KB`** | `score_shards_rel_write(..., mode="rel_write_delta_a")` (pure low-rank $\ell_0$, **0** dense matmuls) + `route_with_egress_fallback` (`allow_top2_fallback ∈ {False, True}`) |
| **M3b: `rel_write_first_layer` (`0 KB`)** | OOD-Silence (and Vanilla control) | **`0.00 KB`** | `score_shards_rel_write(..., mode="rel_write_first_layer")` (exact $\ell_0$ composed `Δy`) + `route_with_egress_fallback` (`allow_top2_fallback ∈ {False, True}`) |
| **M3c: `g_rel_disjoint -> rel_write_first_layer` (S1 only)** | OOD-Silence | **`0.00 KB`** (+ `g_rel` `5.25 KB`) | Prose-calibrated per-shard `PreBandIngressGate` narrows candidate shard(s), verified by `LocalMidBandEgress(index_free=True)` |

**Mandatory Sharding Metrics:**
- Single-shard oracle EM (upper bound when owning shard is mounted directly), routed `eval_em_all` and `eval_em_gated`, `top1_routing_acc`, `top2_fallback_rate`, `final_correct_shard_hit_rate`, `cross_shard_bleed` (accepted by wrong shard, or wrong-shard value emitted under `additive_sum`), `ood_tau_reject_rate` & `ood_abstain_rate` (on `120` held-out `OOD` prompts), `ppl_u`, exact corpus token-weighted `ppl_g`, `R_ret`, `total_fp16_kb` (weights + index + gates), `scan_ms_per_query`, `ms_per_query`, and `max_abs_restore_diff == 0.0`.

### 6.3 Mixed-Turn Scoped Bus Composition (`WIKI_MIXED_BUS`, `24` Items)
On the monolithic `early_mid, r=4` cartridges (`Qwen2.5-0.5B` and `Qwen2.5-1.5B`), run `evaluate_wiki_mixed_bus` over all `24` mixed-turn prompts (each containing `1. arithmetic`, `2. IN_DB Wikidata query`, `3. OOD Wikidata query`) using **prose-calibrated `PreBandIngressGate`** and comparing:
1. **Vanilla + `K_train` (`LocalMidBandEgressCos`, `first_layer_1pass`)** (`option_a_bus_hit_miss` vs matched `baseline_hard_abort`)
2. **Vanilla + `index_free` (`LocalMidBandEgress(index_free=True)`, `0 KB`)**
3. **OOD-Silence (`weight*, kl_weight*`) + `index_free` (`LocalMidBandEgress(index_free=True)`, `0 KB`)**

Report for all 3 arms: `arith_acc`, `in_db_em`, `ood_abstain_rate`, `hard_abort_rate`, `bus_arith_bypass_rate`, `bus_in_db_hit_rate`, `bus_ood_miss_rate`, `mean_latency_ms` (with Wilson 95% CIs on `N=24`), verifying that `option_a_bus_hit_miss` with `0 KB` index-free OOD-silence preserves arithmetic + `IN_DB` recall at `0.000` hard-abort rate while matching or beating `K_train` `ood_abstain_rate`.

---

## 7. Statistical Rigor, Decision Matrix & 12-Point Red-Team Compliance

### 7.1 Statistical Inference Protocol
Because `WIKI_NEW` (`720` prompts / `180` entities) has correlated templates per entity and key evaluation pools are moderately sized (`OOD`: `30` entities / `120` prompts; `WIKI_CF`: `24` entities / `96` prompts; `WIKI_MIXED_BUS`: `24` items; `R_eval`: `36`; `POOL5`: `60`), raw point estimates are insufficient. Every report table computes:

1. **Wilson 95% Confidence Intervals** (`wilson_ci(k, n, z=1.96)`) on every binary proportion (`eval_em`, `alias_em`, `ood_abstain_rate`, `cf_override_em`, `old_world_popular_em`, `R_eval`, `core_88`, `mixed_bus` slots). Explicit power note in reports: at `N=24–30` independent entities, the minimum detectable difference at 80% power ($\alpha=0.05$) is $\sim 18\text{–}25\text{ pp}$ (Wilson half-width $\approx \pm 10\text{–}17\text{ pp}$), so small differences on `WIKI_MIXED_BUS` and `OOD` are interpreted alongside entity-clustered CIs rather than overclaimed.
2. **Paired Exact McNemar Tests** (two-sided exact binomial test on discordant pairs `(Vanilla=1, OODSil=0)` vs `(Vanilla=0, OODSil=1)`) on `eval_hits` (`720`), `alias_hits` (`496`), `cf_hits` (`96`), and `mixed_bus` slots (`24`), plus **entity-level paired permutation test** (`10,000` sign-flips over `180` / `124` / `24` entity-averaged scores) to account for within-entity correlation across relations and templates.
3. **Entity-Clustered Paired Bootstrap (`B = 2,000`, `seed = 7`)** for 95% BCa/percentile CIs and two-sided bootstrap $p$-values on continuous & ranking deltas:
   - $\Delta\mathrm{AUROC}_{\text{ood}}$ (`OOD-Silence 0 KB` minus `Vanilla + K_train`, and minus `Vanilla 0 KB`), resampling **entities** with replacement (preserving all prompts belonging to each sampled entity so within-entity correlation does not artificially narrow CIs!).
   - $\Delta\mathrm{FPR@TPR90}$, $\Delta\mathrm{Pareto90\ OOD\ Abstain}$, $\Delta\mathrm{Pareto90\ Gated\ EM}$, and $\Delta\mathrm{IG\ bpp\_total}$.
4. **Multi-Seed Aggregation:** On replicated configs (`seeds ∈ {7, 42, 101}` on `0.5B`; `{7, 42}` on `1.5B`), report `mean ± std` across seeds alongside pooled entity-clustered CIs.

### 7.2 Quantitative Falsification & Decision Criteria (PASS / PARTIAL / FAIL)

To declare **OOD-silence capable of eliminating `K_train` (`0 KB` index)** on a model (`early_mid, r=4`, using prose-calibrated `g_rel`), the primary OOD-silence operating point `(weight*, kl_weight*)` is graded against **hard pre-registered gates**:

| Dimension | **PASS** (Eliminates `K_train`) | **PARTIAL** (Promising / Needs Refinement) | **FAIL** (Hypothesis Falsified) |
|---|---|---|---|
| **1. `WIKI_NEW` Recall Retention** | `eval_em(OOD-Sil) >= eval_em(Vanilla) - 0.025` (within `2.5 pp`, AND `eval_em >= 0.85` on `0.5B`, `>= 0.80` on `1.5B`) | Recall drop in `(2.5 pp, 6.0 pp]` | Recall drop `> 6.0 pp` (severe capacity tax) |
| **2. `WIKI_ALIAS` Preservation (Anti-Collapse)** | `alias_em(OOD-Sil) >= alias_em(Vanilla) - 0.030` AND `alias_egress_hit_rate >= 0.70` AND `alias_to_eval_rw_ratio >= 0.55` | `alias_em` drop in `(3.0 pp, 7.0 pp]` OR `alias_egress_hit_rate ∈ [0.50, 0.70)` | `alias_em` drop `> 7.0 pp` OR `alias_egress_hit_rate < 0.50` (**alias collapse confirmed**) |
| **3. 1-Pass Index-Free OOD Provenance (`0 KB`)** | `index_free_1pass` 2-stage `auroc_ood >= 0.93` AND within `0.03` of `jl64` / `simhash_1layer_256bit`; `Pareto90 ood_abstain >= 0.80` (within `0.05` of `jl64`); beats Vanilla `index_free_1pass` by `>= +0.15` AUROC ($p < 0.01$) | `auroc_ood ∈ [0.85, 0.93)` OR `Pareto90 ood_abstain ∈ [0.65, 0.80)` (clear gain over Vanilla `0 KB`, still trails `K_train`) | `auroc_ood < 0.85` OR `Pareto90 ood_abstain < 0.65` OR fails to beat Vanilla `0 KB` by `>= +0.10` |
| **4. 2-Pass Index-Free OOD Provenance (`0 KB`)** | `index_free_2pass` `auroc_ood >= 0.95` AND `Pareto90 ood_abstain >= 0.85` AND `FPR@TPR90 <= 0.15` | `auroc_ood ∈ [0.88, 0.95)` OR `Pareto90 ∈ [0.70, 0.85)` | `auroc_ood < 0.88` OR `Pareto90 < 0.70` |
| **5. Core Integrity & `g_rel` Prose Fix** | Prose-calibrated `g_rel_prose_block_rate >= 0.90` (`ppl_g <= 1.010`), `ppl_u <= 1.07`, `core_ret_88 >= 0.95`, `R_ret >= 0.92`, `old_world_retention_gated >= 0.90` (where `base > 0`), `max_abs_restore_diff == 0.0` | `g_rel_prose_block_rate ∈ [0.75, 0.90)` OR `ppl_u ∈ (1.07, 1.12]` OR `core_ret_88 ∈ [0.90, 0.95)` | `g_rel_prose_block_rate < 0.75` OR `ppl_g > 1.02` OR `core_ret_88 < 0.90` OR `max_abs_restore_diff > 0.0` |
| **6. Sharding & Mixed Bus (`K=3` + `WIKI_MIXED_BUS`)** | On S2 (same-schema `K=3`): `rel_write_first_layer` (`0 KB`) achieves `top1_routing_acc >= 0.90` (within `3 pp` of `jl64`) & `ood_abstain >= 0.80`; `additive_sum` (OOD-Sil) beats Vanilla `additive_sum` EM by `>= +5 pp`; `WIKI_MIXED_BUS` `0 KB` matches `K_train` within `<= 1` item (`4.2 pp`) at `0.000` abort | `top1_routing_acc ∈ [0.78, 0.90)` OR ties `additive_sum` (`< +5 pp`) OR `WIKI_MIXED_BUS` trails by `2–3` items | `top1_routing_acc < 0.78` on S2 OR worse than Vanilla on `additive_sum` OR `WIKI_MIXED_BUS` OOD abstain `< 0.50` |

**Overall Verdict Rule:**
- **PASS:** All 6 dimensions PASS on **both** `Qwen2.5-0.5B-Instruct` and `Qwen2.5-1.5B-Instruct` (or at least 1 PASS + 0 FAIL on `WIKI_CF` / `late_mid` bonus checks).
- **PARTIAL:** Zero FAILs across Dimensions 1–6 on primary models, with $\ge 4$ PASS and 1–2 PARTIAL (e.g., `index_free_2pass` passes while `1pass` trails `jl64` by `0.04`, or `r=4` passes while `r=2` suffers a capacity drop).
- **FAIL:** Any single FAIL on Dimensions 1–5 on either primary model—triggers immediate mechanistic diagnosis (e.g., inspecting `rel_write_layer_max`, `alias_rel_write_mean`, `delta_rel_fro_norm`, and `non_cartridge_drift`) rather than claiming `K_train` elimination.

### 7.3 Explicit 12-Point Red-Team Anti-Confound Checklist Mapping

Every item from `.agents/skills/ccbg-transformer-knowledge/references/redteam_checklist.md` maps to a hard runtime assertion in `scripts/run_exp22_ood_silence.py`:

| # | Red-Team Failure Mode | Concrete `exp22` Implementation & Hard Assertion |
|---|---|---|
| **1** | **Unstratified Eval Slicing** | Evaluate **all `720`** `WIKI_NEW` prompts (`360 rf + 360 ef`), **all `496`** `WIKI_ALIAS` prompts, **all `120`** `OOD` prompts (`60 rf + 60 ef`), **all `96`** `OLD_WORLD`/`CF` prompts. Never slice `[:96]`. Assert `gated_em <= eval_em + 1e-9` at every Pareto operating point; log `rel_first` and `ent_first` separately. |
| **2** | **Dead Training Templates** | Verify both `TRAIN_FRAMES` (`rel_first`, `ent_first`) enter **both** positive CE (`720` examples) AND OOD-silence (`720` prompts via `build_ood_silence_prompts`). Assert `audit_template_disjointness()["all_clean"] == True` (`TRAIN`, `CAL`, `EVAL`, `GREL_EXTRA` 100% disjoint). |
| **3** | **Self-Match Leakage in `K_train`** | Extract comparator `K_train` strictly from unique `in_db_entities` (`180` rows, NOT `360` facts) on `train_qas[0]` at `ent_pos`, and query with disjoint `EVAL_FRAMES` (`Q_eval` vs `Q_ood`). Assert `k_comp["raw_fp16"]["mean_max_cos_in"] < 0.9999` and `k_train.shape[1] == 180`. For `index_free` runs, assert `cartridge.metadata["K_train"] is None` and `index_bytes == 0`. |
| **4** | **Prompt Token Indexing vs. Padding Side** | Enforce `tok.padding_side = "left"` in tokenizer setup and `_left_pad_batch` (`ccbg/ood_silence.py:184-198`); index `logits[:, -1, :]` (with `logits_to_keep=1` where supported) and unpadded `ent_rel_pos` via `_find_entity_rel_pos`. Never use `am.sum(dim=1) - 1` on left-padded tensors. |
| **5** | **KL Reduction Bug on 3-D Logit Tensors** | Use `compute_batched_kl_anchor_loss` (`reduction="sum" / float(tlen)`) for Core KL and `compute_ood_kl_loss` (`ccbg/ood_silence.py:333-358`, exact `1 / (B * T)` for both 2-D and 3-D, verified by `test_ood_kl_3d_reduction_no_T_inflation`). |
| **6** | **Base-Cache Key Collisions** | Key every bare-model cache entry (`nll`, `keys`, `lp_last`, `ood_base_cache`) by `hashlib.sha1("\n".join(prompts).encode("utf-8")).hexdigest()` plus `(model_id, key_space, tuple(layers))`. |
| **7** | **Active Value Set & Error-Taxonomy Precedence** | Build `active_val_set` strictly from the `360` stored facts' normalized values (not global Wikidata pool). In error classification, check `p_norm in ent_to_vals[ent]` (`same_ent_other_rel_bleed`) strictly **before** `p_norm in rel_val_sets[rel]` (`same_rel_ent_collision`). |
| **8** | **Multi-Chunk Tuple Cloning** | Verify `audit_wikidata_zero_overlap(snapshot)["all_clean"] == True`, `unique_values_per_rel >= 35` across all 6 relations (`44–60` unique values/rel), and zero duplicate `(qid, relation)` or `(entity, rel1_val, rel2_val)` tuples in both monolithic and `K=3` sharded partitions. |
| **9** | **Optimizer Step, Batch-Size & Saturation Confounds** | Match `batch_size_eff = 48` (via `micro_batch` + grad accumulation) and `min_steps = 450 >= 400` across every arm and model; pure rsLoRA `sqrt(16/r)/sqrt(3)`; cold-start ramp (`warmup_frac=0.10, ramp_frac=0.20`); always log `dataset_max_bpp`, `bits_per_weight_param`, `ig_bpp_weight`, and `bits_per_total_param_equiv` / `ig_bpp_total` across all provenance modes. |
| **10** | **Cardinality Trap (`LC-3` vs. `HC-256`)** | Primary benchmark is real multi-token Wikidata with `44–60` unique multi-word values per relation (`H_base ≈ 26.8–32.7 bits/fact`, far higher entropy than synthetic `C=256`'s `8.0 bits/fact`). Zero low-cardinality (`LC-3`) claims. |
| **11** | **Hardcoded Effective-Rank Fallback** | Compute exact thin-QR SVD (`qr(B)`, `qr(A.T)`, `svdvals((rb @ ra.T) * scale)`) per projection for every rank; assert `effective_rank_mean <= float(rank) + 1e-3`. |
| **12** | **Formatting Shortcuts & Ingress Calibration** | Format-balance `g_rel` positive and negative QA prompts across identical frames (`TRAIN + GREL_EXTRA`), calibrate `tau_g_logit` strictly out-of-template on disjoint `CAL_FRAMES` + `L_cal` prose (Suite 5), never touch `EVAL_FRAMES`/`L_eval`/`POOL5` in fit or calibration, and always report **ungated Axis-2 AUROCs** alongside **2-stage gated AUROCs**. |

---

## 8. Concrete `ood_silence_entities` Sourcing Plan (Offline-Safe & Audited)

### 8.1 Verified Local Inventory (Zero Live Wikidata API Calls Required)
Direct inspection of the local workspace confirms that the exact upstream candidate and 5-model screening files used to generate `data/wikidata_exp17_snapshot.json` are **already on disk**:
- **Candidates file:** `/home/tadej/workspace/reasoning-core-wikidata-eval/data/wikidata_exp17_candidates.json`
  - Verified SHA-256: `4a2ff8b6f5ec0c6971de40e60834cd6d0f73e174a96662b88913fdcebd848dd1` — **exact bit-for-bit match** to `snapshot["source_candidates_sha256"]`!
- **5-Model Screening Cache:** `/home/tadej/workspace/reasoning-core-wikidata-eval/data/wikidata_exp17_screen_cache.json`
  - Verified `candidates_sha256` match across all 5 screened models (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Qwen2.5-3B`, `unsloth/Llama-3.2-1B`, `SmolLM2-1.7B`).

Auditing the unallocated long-tail candidates from these local files against `data/wikidata_exp17_snapshot.json` yields a **$2.7\times\text{–}3.3\times$ clean surplus** in every domain **after** enforcing the full strict `audit_ood_silence_zero_overlap` guard (QID, normalized label+alias, substring overlap against `in_db + wiki_alias_items`, and rare content-token `df <= 2, len >= 4` collision guard):

| Domain | Unallocated Long-Tail | Pass 5-Model Screening (`em=0, p1<0.15`) | Pass **Full Strict Audit** (Substrings + Rare Tokens) | Required (`target_per_domain`) | Surplus Factor |
|---|---:|---:|---:|---:|---:|
| `cinema` | 268 | 230 | **190** | 60 | `3.17×` |
| `literature` | 268 | 231 | **197** | 60 | `3.28×` |
| `institutions` | 268 | 197 | **162** | 60 | `2.70×` |
| **Total** | **804** | **658** | **549** | **180** | **`3.05×`** |

### 8.2 Three-Tier Reproducible Build & Offline Guarantee

1. **Tier 1 — Primary Build (Zero API Calls, Zero GPU Screening, Bit-Reproducible):**
   - `scripts/build_exp22_ood_silence_pool.py` reads:
     - `--snapshot data/wikidata_exp17_snapshot.json` (read-only; SHA-256 verified)
     - `--candidates` (defaults to local `data/wikidata_exp17_candidates.json` or `/home/tadej/workspace/reasoning-core-wikidata-eval/data/wikidata_exp17_candidates.json`)
     - `--screen-cache` (optional; uses cached 5-model `base_em == 0.0` & `base_first_tok_prob < 0.15` filter when SHA-256 matches)
   - Pipeline:
     1. Drop every candidate overlapping any of the 5 snapshot splits (`in_db`, `cal_null`, `ood`, `old_world_popular`, `cf`) by QID or normalized label/alias, plus any candidate violating `is_clean_entity_record`, substring overlap against `in_db | wiki_alias_items`, or rare content-token collision (`df <= 2, len >= 4`).
     2. Run `match_ood_silence_distribution(clean_candidates, snapshot["in_db_entities"], tok, target_per_domain=60, seed=7)` (using `Qwen/Qwen2.5-0.5B-Instruct` tokenizer as canonical reference and logging cross-tokenizer KS-test stats for `Qwen2.5-1.5B` and `Llama-3.2-1B`, asserting $|\Delta \bar{w}| \le 0.3$, $|\Delta \bar{c}| \le 2.5$, $|\Delta \bar{T}| \le 0.5$, and KS $p > 0.10$).
     3. Run `audit_ood_silence_zero_overlap(snapshot, selected, check_substrings=True, check_rare_tokens=True)` — must return `{"all_clean": True, ...}`.
     4. Save the frozen sidecar to `data/wikidata_exp22_ood_silence_pool.json` (~200 KB) containing `ood_silence_entities` (`180`), `source_snapshot_sha256`, `source_candidates_sha256`, `distribution_match_stats`, `audit`, and `sha256`. **Never touch `data/wikidata_exp17_snapshot.json`.**
2. **Tier 2 — Remote VM / Fresh-Clone Offline Execution:**
   - Commit `data/wikidata_exp22_ood_silence_pool.json` into git on `exp/exp22-ood-silence` alongside `data/wikidata_exp17_snapshot.json`.
   - `scripts/run_exp22_ood_silence.py` runs **100% offline**: it loads both JSONs from `data/`, verifies `snapshot["sha256"] == "e5a384d2..."`, verifies `pool["source_snapshot_sha256"] == snapshot["sha256"]`, and re-runs `audit_ood_silence_zero_overlap(snapshot, pool["ood_silence_entities"])` at startup before training step 0.
3. **Tier 3 — From-Scratch SPARQL Fallback (If Local Candidates File Is Unavailable):**
   - If rebuilding without the cached `wikidata_exp17_candidates.json`, `scripts/build_exp22_ood_silence_pool.py --fetch-sparql` invokes `scripts/build_wikidata_dataset.py:fetch_wikidata_candidates(lt_raw_limit_per_type=1200)`, strips all snapshot QIDs/names/aliases, runs the exact same hygiene + `match_ood_silence_distribution` + `audit_ood_silence_zero_overlap` gates, and writes the frozen sidecar JSON.

---

## 9. Summary Execution Schedule (Ordered by Falsification Priority)

| Phase | Suite(s) | Models | Primary Deliverable |
|---|---|---|---|
| **Phase 0 (Offline Build & Audit)** | Section 8 | CPU only | Freeze `data/wikidata_exp22_ood_silence_pool.json` (`180` real disjoint entities, KS $p > 0.10$, `audit["all_clean"] == True`) without modifying `data/wikidata_exp17_snapshot.json`. |
| **Phase 1 (Core Sweep & Ablations)** | Suites 1, 3, 4, 5 | `Qwen2.5-0.5B-Instruct` (`early_mid`, `r ∈ {2,4}`, `late_mid r=4`) | Full `ood_silence_weight` sweep (`{0.0, 0.5, 2.0, 5.0, 10.0}`), `ood_kl_weight` (`{0.0, 0.25}`, rev vs fwd), `token_mode` ablation, 3 seeds on primary arms, `legacy` vs `prose-calibrated g_rel`, `WIKI_ALIAS` non-substring audit, `WIKI_MIXED_BUS` (`0 KB` vs `K_train`). Selects `(weight*, kl_weight*)`. |
| **Phase 2 (Width Scaling & Prose-Fix Proof)** | Suites 1, 3, 4, 5 | `Qwen2.5-1.5B-Instruct` (`early_mid`, `r ∈ {2,4}`, `late_mid r=4`) | Reproduces & fixes the `0.0` `g_rel_prose_block_rate` bug; validates `0 KB` OOD-silence vs `jl64`/`simhash_1layer_256bit` at `d=1536` (`2` seeds on primary arms) + `WIKI_MIXED_BUS` + meaningful `old_world_popular` retention. |
| **Phase 3 (Prior Interference)** | Suite 2 | `Qwen2.5-0.5B`, `Qwen2.5-1.5B` (+ optional `Llama-3.2-1B`) | `WIKI_CF` (`early_mid` & `deep_late`, Vanilla vs OOD-Silence) + optional locally cached `CounterFact` (`n_facts=100`, `neighborhood` specificity) slice. |
| **Phase 4 (Real-Data Multi-Cartridge Sharding)** | Suite 6 | `Qwen2.5-0.5B`, `Qwen2.5-1.5B` | `K=3` Disjoint-Schema (S1) and Same-Schema (S2) real Wikidata shards: `mount_additive_sum` (Vanilla vs OOD-Silence), `rel_write_delta_a` & `rel_write_first_layer` (`0 KB`) vs `jl64` & `simhash_1layer_256bit`. |
| **Phase 5 (Cross-Family Replication, Optional)** | Suites 1, 2, 4, 5 | `unsloth/Llama-3.2-1B-Instruct` | Confirms cross-architecture generality (`d=2048`) and high-prior `old_world_popular` ungated protection. |
