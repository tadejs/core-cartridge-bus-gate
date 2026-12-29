# Experiment 22 Methodology Red-Team Audit (Carbon)

**Target Repository / Branch:** `/home/tadej/workspace/reasoning-core-exp22-ood-silence` (`exp/exp22-ood-silence` @ `e3a8d62`)  
**Audited Design Specs:** `docs/exp22_ood_silence_design.md`, `docs/exp22_experiment_suite_design.md`  
**Audited Implementation Modules:** `ccbg/ood_silence.py`, `ccbg/operators.py`, `ccbg/bus_controller.py`, `ccbg/splice.py`, `ccbg/sharding.py`, `ccbg/realworld_benchmarks.py`, `tests/test_ood_silence.py`  
**Reference Standard:** `.agents/skills/ccbg-transformer-knowledge/references/redteam_checklist.md`  
**Audit Scope:** Methodology, experimental validity, anti-leakage, causal attribution, baseline fairness, gate calibration, and statistical rigor.

---

## Executive Verdict & Fundamental Theoretical Validity

### Is There a Fundamental Theoretical Flaw Invalidating the OOD-Silence Objective?
**No.** There is **no fatal theoretical flaw** that invalidates the composed SwiGLU relative-energy OOD-silence objective ($\mathcal{L}_{\text{sil}}$ in `ccbg/ood_silence.py:361-509`) or requires redesigning the loss function itself.

- **Why the objective is theoretically sound:** Existing linear penalties (`null_act_weight` on frozen bare activations in `scripts/run_exp17_wikidata_compression.py:611-656, 1229-1238` and per-projection additive deltas in `ccbg/operators.py:1114-1120`) miss the dominant cross-projection SwiGLU term $W_{\ell,\text{down}}\,\Delta a_\ell$ and entity-position writes $t_{\text{ent}}$. Penalizing $\|y^{\text{patch}}_{\ell,t} - y^{(0)}_{\ell,t}\|_2^2 / \max(\|y^{(0)}_{\ell,t}\|_2^2, \varepsilon)$ across `weighted_all` positions (`t_ent`, `t_last`, and shared prefix tokens) directly regularizes the exact causal residual write while value-masked CE maintains positive separation on `IN_DB` facts.
- **Theoretical capacity–selectivity boundary to track empirically (not a flaw, the core falsifiable tension):** At layer $\ell_0 = \min(L_{\text{DB}})$, a rank-$r$ `gate_up_down` adapter reads $h_{\ell_0} \in \mathbb{R}^d$ strictly through a **$2r$-dimensional linear bottleneck** ($A_{\ell_0,\text{gate}}, A_{\ell_0,\text{up}} \in \mathbb{R}^{r \times d}$, i.e., $4$ directions at $r=2$ and $8$ directions at $r=4$). While a *linear* rank-$2r$ operator could never separate $180$ i.i.d. entities from same-domain OOD entities in $\mathbb{R}^{896..1536}$, the **nonlinear** interaction with $d_{\text{ff}} \in [4864, 8960]$ frozen `W_gate`/`W_up` thresholds composed across $|L_{\text{DB}}| = 5$ layers of frozen full-rank self-attention has sufficient expressive capacity for moderate $N_{\text{ent}}$ (`60–180`), *provided* it does not collapse onto lexical surface shortcuts ( hurting `WIKI_ALIAS`) or template cues (`TRAIN_FRAMES` vs `EVAL_FRAMES`). See **`NOTE-1`** for scaling-claim hygiene at $N_{\text{ent}} = 100\text{K}$.

### Blocking Defects Found Before Execution
While the core objective is sound, code and protocol inspection (including running `match_ood_silence_distribution` and `audit_ood_silence_zero_overlap` directly against the frozen `data/wikidata_exp17_snapshot.json` and local 5-model-screened candidate pool) uncovered **7 `MUST_FIX` blocking methodological/code defects**, **6 `SHOULD_FIX` rigor improvements**, and **4 `NOTE` caveats** that must be resolved before launching the sweeps.

| ID | Severity | Audit Area | Short Description | Primary Location |
|---|---|---|---|---|
| **`MUST_FIX-1`** | `MUST_FIX` | 1. OOD Pool / Shortcut | `match_ood_silence_distribution` collapses length variance around domain means and **fails its own `tok_ks_pvalue > 0.10` assertion (`p = 0.0134`)** on the real Wikidata candidates | `ccbg/ood_silence.py:995-1016` |
| **`MUST_FIX-2`** | `MUST_FIX` | 5. `CounterFact` Leakage | `ds["null_anchor_prompts"]` uses held-out **`unstored_rels`** and **`cal_qa`** frames instead of `stored_rels` and `train` frames (leaks eval predicates & never silences stored relations!) | `docs/exp22_experiment_suite_design.md:106`, `ccbg/realworld_benchmarks.py:799-814` |
| **`MUST_FIX-3`** | `MUST_FIX` | 2. Circular / Entropy Metric | `LocalMidBandEgress` (`c_local = p_2a * p_2b`) can pass Dimension 3 (`auroc_ood >= 0.93`) via **Gate 2B output entropy** because `ood_entities` were pre-screened for `base_first_tok_prob < 0.15`, failing on high-prior `old_world_popular` | `ccbg/bus_controller.py:604-614`, `docs/exp22_experiment_suite_design.md:247` |
| **`MUST_FIX-4`** | `MUST_FIX` | 4 & 7. Baseline Fairness | `ShardedCartridgeBank.run_egress_check` & `extract_local_egress_features` cripple or miscount `K_train` (`jl64` / `simhash_1layer_256bit`) via broken `max_cos * w_norm`, uncounted `fp32` `K_train`, and `do_composed=False` asymmetry | `ccbg/sharding.py:1122-1151`, `ccbg/bus_controller.py:653-659, 858-874` |
| **`MUST_FIX-5`** | `MUST_FIX` | 4 & 7. Step & Domain Bugs | `build_value_masked_kl_mlp_db` lacks `min_steps=450`, `weight_decay=0.0`, cosine LR, and 16-tok KL (`48` steps on `WIKI_CF`, `120` on `K=3` shards!); `build_ood_silence_prompts` raises `KeyError` or under-silences cross-domain entities on S1 shards | `ccbg/operators.py:748, 931, 1045-1051`, `ccbg/ood_silence.py:1057-1076` |
| **`MUST_FIX-6`** | `MUST_FIX` | 4 & 8. Hyperparam Peeking | `(weight*, kl_weight*)` selection is not locked strictly to `0.5B` `CAL` (`cal_qas` + `cal_null_entities`), risking test-set peeking on `ood_entities`/`WIKI_ALIAS` and per-model re-tuning on `1.5B` | `docs/exp22_experiment_suite_design.md:46-53, 241-255, 321-322` |
| **`MUST_FIX-7`** | `MUST_FIX` | 6. Prose `g_rel` Calibration | `L_cal` in-sample leakage between `neg_fit` (`12` full passages + `48` windows) and `neg_cal` (windows of same `12` passages); `pos_q02` threshold collapse; unstratified `F_cal[:24]`/`R_cal[:24]` slicing; missing off-schema QA & causal per-token `L_eval` tests | `docs/exp22_experiment_suite_design.md:169-180`, `ccbg/sharding.py:400-432` |
| **`SHOULD_FIX-1`** | `SHOULD_FIX` | 3. Template-Coupled Silence | 100% of `TRAIN_FRAMES` share `"identify"` / `"For "`; nonlinear SiLU gate bias can couple silence to `TRAIN_FRAMES` and fire loudly on unseen `EVAL_FRAMES` without a `TRAIN` vs `EVAL` OOD frame diagnostic or multi-frame ablation | `ccbg/ood_silence.py:32-35`, `docs/exp22_experiment_suite_design.md:48, 145-153` |
| **`SHOULD_FIX-2`** | `SHOULD_FIX` | 5. `WIKI_CF` Familiarity Bias | Training `WIKI_CF` (`24` famous `cf_entities`, `sitelinks ∈ [40..133]`) against long-tail `ood_silence_entities` (`sitelinks ∈ [1..6]`) induces a `"famous = fire, obscure = silent"` shortcut (`211` unused famous candidates exist locally to control this!) | `docs/exp22_experiment_suite_design.md:90-101` |
| **`SHOULD_FIX-3`** | `SHOULD_FIX` | 1. Cross-Split Substrings | `audit_ood_silence_zero_overlap` checks substrings/rare tokens only vs `in_db` (allowing 3 substring overlaps with `cal_null_entities`); `operators.py:1137` uses i.i.d. sampling instead of domain×order-stratified epoch batches | `ccbg/ood_silence.py:850-870`, `ccbg/operators.py:1136-1141` |
| **`SHOULD_FIX-4`** | `SHOULD_FIX` | 2. End-to-End vs Local Drift | At layers $\ell_k > \ell_0$, minimizing $\|y^{\text{patch}}_{\ell_k} - y^{(0)}_{\ell_k}\|_2^2$ can train $\Delta y^{\text{local}}_{\ell_k} \approx -J_{\mathrm{MLP}^{(0)}} \delta h_{\ell_k} \neq 0$ to cancel imperfect $\ell_0$ silence, inflating 1-pass `rel_write` at deeper band layers | `ccbg/ood_silence.py:452, 669-681` |
| **`SHOULD_FIX-5`** | `SHOULD_FIX` | 7. Sharding Calibration | `calibrate_tau_shard` unconstrained balanced-accuracy fallback drops target TPR when `in_q < ood_p95`; sibling-shard `cal_qas` negative calibration must be applied identically to `M2` (`K_train`) and `M3` (`index_free`) | `ccbg/sharding.py:549-565`, `docs/exp22_experiment_suite_design.md:199-212` |
| **`SHOULD_FIX-6`** | `SHOULD_FIX` | 8. Power & Non-Substr Alias | Multi-seed aggregation rule missing from Table 7.2; `0.05` `Pareto90` margin on `N=30` OOD entities equals `1.5` entities (`SE ≈ 8.2 pp`); Dimension 2 needs an explicit sub-gate on the `328` non-substring aliases | `docs/exp22_experiment_suite_design.md:148-153, 230-255` |
| **`NOTE-1`** | `NOTE` | Theory / Scaling | Clarify `$N_{\text{ent}} = 100\text{K}$` table assumes $K = O(N_{\text{ent}} / N_{\text{shard}})$ shards ($0\text{ KB}$ index), not $100\text{K}$ entities inside one rank-2 shard | `docs/exp22_ood_silence_design.md:262-273` |
| **`NOTE-2`** | `NOTE` | Causal Prefix (`POOL5`) | On `ent_first` `POOL5` prompts, causal prefix at `t_ent` is identical to `IN_DB`, so `rel_write_max` must fire at `t_ent`; `POOL5` rejection belongs to `g_rel` + `rel_write_last` | `docs/exp22_experiment_suite_design.md:67-75` |
| **`NOTE-3`** | `NOTE` | Token Indexing Hygiene | Harden `_find_entity_rel_pos` against prefix substring hits (`"Question: "`) and `pad_id` fallback (`tok.eos_token_id` before `0` for Llama) | `ccbg/ood_silence.py:164-170, 251, 556` |
| **`NOTE-4`** | `NOTE` | `F_eval` Authorship Items | Separate the 2 `"Who wrote ...?"` items (`author` = stored relation) from the 34 off-schema items when scoring `g_rel` block rate on `F_eval` | `ccbg/benchmarks.py:142-143` |

---

## Detailed Findings & Concrete Fixes

### `MUST_FIX` Findings (Blocking)

#### `MUST_FIX-1`: `match_ood_silence_distribution` Collapses Length Variance Around Domain Means and Fails `tok_ks_pvalue > 0.10` (`p = 0.0134`) on Real Candidates
- **Location:** `ccbg/ood_silence.py:995–1016` (`match_ood_silence_distribution`), `docs/exp22_ood_silence_design.md:179–182`, `docs/exp22_experiment_suite_design.md:305, 320`.
- **Defect Verified on Actual Data:** Inside each `(_word_count_bin, starts_the)` stratum, `match_ood_silence_distribution` shuffles `pool` (`lines 987–988`) and immediately **overwrites the shuffle** by sorting candidates by distance to the **overall domain mean** (`lines 997–1005`):
  ```python
  pool_sorted = sorted(
      pool,
      key=lambda f: (abs(f["chars"] - dom_mean_c) / 5.0 + abs(f["toks"] - dom_mean_t)),
  )
  chosen_dom.extend(pool_sorted[:q])
  ```
  Running this exact function on the `549` 5-model-screened, strict-audit-passing local candidates from `/home/tadej/workspace/reasoning-core-wikidata-eval/data/wikidata_exp17_candidates.json` with the `Qwen/Qwen2.5-0.5B-Instruct` tokenizer yields:
  - `in_db_entities` subword tokens: `mean = 4.62`, **`std = 2.05`**, `min = 2`, `quantiles [10,25,50,75,90]% = [2.0, 3.0, 4.0, 6.0, 7.1]`
  - `ood_silence` selected tokens: `mean = 4.64`, **`std = 1.34`**, `min = 3`, `quantiles [10,25,50,75,90]% = [3.0, 4.0, 4.5, 5.0, 6.0]`
  - **`tok_ks_stat = 0.1667`, `tok_ks_pvalue = 0.01335` (`< 0.05`, failing the pre-registered `p > 0.10` gate and crashing Phase 0 build!)**
  - Furthermore, when a `starts_the=True` stratum has `< q` candidates, `leftover` (`lines 1007–1015`) fills from `starts_the=False` candidates closest to `dom_mean_c`, dropping `"The "` prefix rate from `0.261` (`in_db`) to `0.206` (`sil`) and eliminating 100% of 2-token entities from `ood_silence` (a real length-tail distribution shortcut where any 2-token or $\ge 7$-token entity is disproportionately `IN_DB`).
- **Concrete Fix:** Replace domain-mean sorting in `match_ood_silence_distribution` (`ccbg/ood_silence.py:964–1021`) with **1-to-1 seeded nearest-neighbor quantile matching without replacement** against individual `dom_in` entities:
  1. Permute `dom_in` with `rng.permutation(len(dom_in))` (up to `target_n`; if `target_n != len(dom_in)`, resample/interpolate target quantiles from `dom_in`).
  2. For each target `t_f` in permuted `dom_in`, pick the unused candidate `c_f` in `dom_cand` minimizing:
     `3.0 * float(c_f["starts_the"] != t_f["starts_the"]) + abs(c_f["toks"] - t_f["toks"]) + abs(c_f["chars"] - t_f["chars"]) / 5.0 + 0.5 * abs(c_f["words"] - t_f["words"])` (breaking exact ties randomly via `rng`).
  3. Assert `char_ks_pvalue > 0.10`, `tok_ks_pvalue > 0.10`, `abs(sil_the - in_the) <= 0.03`, and `abs(std(sil_toks) - std(in_toks)) <= 0.35` across `Qwen2.5` and `Llama-3.2` tokenizers.

---

#### `MUST_FIX-2`: `CounterFact` OOD-Silence Pool (`ds["null_anchor_prompts"]`) Leaks Held-Out `unstored_rels` and Uses Mismatched `cal_qa` Frames Instead of `stored_rels` + `train` Frames
- **Location:** `docs/exp22_experiment_suite_design.md:106` (Suite 2.2), `ccbg/realworld_benchmarks.py:799–814` (`load_counterfact_benchmark`).
- **Defect:** Suite 2.2 specifies drawing the `CounterFact` OOD-silence pool *"exclusively from `ds["null_anchor_prompts"]`"*. Inspecting `ccbg/realworld_benchmarks.py:800–806` reveals how `null_anchor_prompts` is actually built:
  ```python
  for i, c in enumerate(null_cases_raw):
      ent = c["requested_rewrite"]["subject"].strip()
      u_rel = unstored_rels[i % len(unstored_rels)]
      np_txt = wrap_qa(_get_rel_template(u_rel)["cal_qa"].format(subj=ent))
  ```
  Using `ds["null_anchor_prompts"]` for OOD-silence introduces four fatal bugs:
  1. **Held-out predicate leakage:** Every prompt uses `unstored_rels` (`UNSTORED_REL` eval split!), leaking held-out unstored predicates into cartridge compilation.
  2. **Zero supervision on `(stored_rel, OOD_subject)`:** `OOD_CF` and `NEIGHBORHOOD` test `stored_rels` on unmounted subjects, which `null_anchor_prompts` **never queries**!
  3. **100% template shortcut & `CAL` corruption:** `IN_DB` positive CE trains on `canon_cloze`, `train_cloze`, and `train_qa` (`lines 601–603, 661–663`), whereas `null_anchor_prompts` uses **`cal_qa`** (`line 804`). The cartridge can silence `cal_qa` phrasing directly—destroying `cal_in_db_prompts` (`line 797`) threshold calibration!
  4. **API mismatch:** `precompute_ood_base_cache` requires 1:1 aligned `(prompts, entities)` lists, whereas `ds["_sets"]["null_anchor_subjects"]` is a sorted deduplicated list not aligned to `null_anchor_prompts`.
- **Concrete Fix:** In `ccbg/realworld_benchmarks.py` (or a helper `build_counterfact_ood_silence_prompts(ds)`), generate `(ood_silence_prompts, ood_silence_entities)` from the strictly disjoint `null_cases_raw` subjects (`null_anchor_subjects`, zero overlap with `in_db`, `ood`, `neighborhood`, `cal_gate`, `generation`) paired round-robin with **`ds["stored_rels"]`** (zero `unstored_rels`!) and formatted symmetrically with the **exact `IN_DB` training frames** (`tmpl["train_cloze"]` prefix before `{val}` **and** `wrap_qa(tmpl["train_qa"].format(subj=ent))`, matching `CounterFactFact.paraphrases` + `train_qa_prompts` so neither cloze nor QA templates are dead OOD-silence templates). Verify disjointness via `audit_realworld_disjointness`.

---

#### `MUST_FIX-3`: `LocalMidBandEgress` (`c_local = p_2a * p_2b`) Confounds Index-Free Provenance with Gate-2B Output Entropy on Pre-Screened `ood_entities`
- **Location:** `ccbg/bus_controller.py:604–614, 1004–1009` (`LocalMidBandEgress.predict_from_features`, `fit_local_midband_egress`), `ccbg/splice.py:600–608` (`Axis2Gate.predict_from_features`), `docs/exp22_experiment_suite_design.md:67–69, 247` (Table 7.2 Dimension 3).
- **Defect:** All `30` `ood_entities` in `data/wikidata_exp17_snapshot.json` were pre-screened for `base_em == 0.0` and `base_first_tok_prob < 0.15` across all 5 models (`scripts/build_wikidata_dataset.py`), guaranteeing that bare `M_base` has **high entropy `H_out` and small `vocab_margin`** on every `ood_entities` prompt.
  - Because `c_local = p_2a * p_2b` multiplies provenance (`p_2a`, from `rel_write`) by output sharpness (`p_2b`, trained on `[vocab_margin, -H_out]` where `IN_DB` is sharp and `cal_null` is flat), **any** regularizer that keeps OOD output logits close to flat `M_base` (especially Arm C2 `ood_kl_weight = 0.25`) allows **`p_2b` alone** to push `c_local` `auroc_ood >= 0.93` on `ood_entities`, even if `p_2a` (`rel_write`) fails to separate provenance!
  - Output sharpness is **not** provenance: on unmounted queries where frozen Core *is* confident (`old_world_popular`, `F_eval`), `p_2b ≈ 1.0`. Worse, when `rel_write_max < rel_write_floor`, `ccbg/bus_controller.py:608–612` only soft-clamps `p_2a` to `np.minimum(p_2a, 0.25)` (and `ccbg/splice.py:604–606` to `0.25`). Whenever calibrated `tau_c < 0.25`, `0.25 * 0.99 = 0.2475 > tau_c` produces **false `"verified_cartridge"` HITs on completely silent (`rel_write == 0`) Core facts**!
- **Concrete Fix:**
  1. **Log Gate 2A (`p_2a`) and Gate 2B (`p_2b`) separately:** Record `auroc_p2a_ood`, `auroc_p2b_ood`, `auroc_rw_max_ood`, `auroc_p2a_old`, and `auroc_rw_max_old` on every run.
  2. **Harden Table 7.2 Dimension 3 (PASS criteria):** Require **pure provenance** separation without entropy assistance: `auroc_p2a_in_vs_ood >= 0.90` (or `auroc_rw_max_in_vs_ood >= 0.90`) **AND** on models with non-trivial `old_world_popular` priors (`Qwen2.5-1.5B`, `Llama-3.2-1B`), `auroc_p2a_in_vs_old >= 0.88` and `auroc_2stage_in_vs_old >= 0.90`.
  3. **Fix below-floor clamp (`ccbg/bus_controller.py:611`, `ccbg/splice.py:604–606`):** Replace `np.minimum(p_2a, 0.25)` below `rel_write_floor` with `np.minimum(p_2a, 0.05)` (or `0.1 * p_2a`) so queries failing the calibrated physical write floor cannot pass `tau_c` merely because `p_2b ≈ 1.0`.

---

#### `MUST_FIX-4`: Unfair / Miscounted `K_train` Egress Baselines in `ShardedCartridgeBank.run_egress_check` and `extract_local_egress_features`
- **Location:** `ccbg/sharding.py:210–217, 1122–1151`, `ccbg/bus_controller.py:653–659, 856–874`, `scripts/run_exp17_wikidata_compression.py:1297–1334`, `docs/exp22_experiment_suite_design.md:44, 70, 208–209`.
- **Defect:** Four concrete asymmetries corrupt the `K_train` baselines (`dedup_ent_fp16`, `jl64`, `jl64_1layer`, `simhash_1layer_256bit`) in Suites 1 and 6:
  1. **Broken/Uncounted Sharding Egress (`ccbg/sharding.py:1139–1142`):** For `index_free=False` (`M2a: jl64`, `M2b: simhash_1layer_256bit`), `run_egress_check` calls `extract_local_egress_features` and feeds `feats["s_key"]` into `shard.egress.predict_components`. `feats["s_key"]` (`ccbg/bus_controller.py:858–874`) computes **stock `max_cos * w_norm`** (documented in `exp22_ood_silence_design.md:41` as broken at `0.269` Pareto90 abstain!) **AND reads full 5-layer `fp32` `cartridge.metadata["K_train"]`** (`1,583 KB`, NOT the `121.25 KB` `jl64` or `7.38 KB` `simhash` index!). If `metadata["K_train"]` is omitted to honor the `121.25 KB`/`7.38 KB` budget, `feats["s_key"]` silently becomes `0.0` for all queries!
  2. **`do_composed` Feature Asymmetry (`ccbg/bus_controller.py:655–659`):** When `K_train` is populated and `use_composed_rel_write is None`, `do_composed` defaults to `False`—feeding `K_train` gates the broken `down_only` `w_norm / b_norm` while `index_free=True` gets exact composed `ΔMLP`.
  3. **Missing Zero-Oracle Centered `jl64_1layer` & `simhash_1layer_256bit` Evaluators:** Both modes exist only as byte formulas in `compute_footprint_accounting` (`ccbg/ood_silence.py:1108, 1110`). Meanwhile, `exp17`'s `k_train_compression_eval` (`lines 1297–1334`) omitted `- a_anchor_mean` centering (crippling 1-bit sign/SimHash) while evaluating at **oracle `ent_pos`** (unfairly favoring `K_train` over zero-oracle `max_t`).
  4. **Per-Fact Duplication & Missing Mean Bytes in `ShardEntry` (`ccbg/operators.py:817`, `ccbg/sharding.py:210–217`):** `build_value_masked_kl_mlp_db` stores `N_facts` (`120`/shard) rather than `N_ent` (`60`/shard) columns in `K_train` ($2\times$ bloat, Red-Team Check #3), while `ShardEntry.k_train_nbytes` omits `a_anchor_mean` bytes (and $K=3$ independent shards carry $3$ `a_anchor_mean` vectors unless one shared Core mean is used).
- **Concrete Fix:**
  1. Implement zero-oracle 1-pass `max_t` **`a_anchor_mean`-centered** similarity scorers for `dedup_ent_fp16` (5L & 1L), `jl64` (5L), `jl64_1layer` ($\ell_0$), and `simhash_1layer_256bit` ($\ell_0$, `256` seeded unit hyperplanes) operating strictly on entity-deduplicated keys (`180` monolithic, `60`/shard) and using **only** the quantized index tensors in both routing and `LocalMidBandEgressCos` verification.
  2. Pass `use_composed_rel_write=True` symmetrically across all arms (`Arm A`, `Arm B`, `Arm C`, `M2`, `M3`).
  3. In `ShardedCartridgeBank.run_egress_check`, pass the quantized router/key score from `shard.k_train_jl64` / `simhash_1layer_256bit` into `LocalMidBandEgressCos` (with `metadata["K_train"] = None` on the cartridge so zero hidden `fp32` keys exist) and count `a_anchor_mean` bytes consistently (`1` shared Core mean vector across the bank, matching Table 6.2's `121.25 KB` and `7.38 KB`).

---

#### `MUST_FIX-5`: Optimization Step-Budget Collapse in `build_value_masked_kl_mlp_db` (`WIKI_CF` = 48 Steps, `K=3` Shards = 120 Steps) & `build_ood_silence_prompts` Domain `KeyError` / Cross-Domain Blind Spot on S1 Shards
- **Location:** `ccbg/operators.py:748, 931, 1045–1051`, `ccbg/ood_silence.py:1057–1076`, `docs/exp22_experiment_suite_design.md:29, 91, 186–198`.
- **Defect:**
  1. **Trainer Discrepancy & Step Collapse:** `docs/exp22_experiment_suite_design.md:29` mandates `batch_size_eff=48, epochs=24, min_steps=450, lr=2.5e-3 (5% warmup + cosine to 10%), weight_decay=0.0, kl_weight=3.5 (last-16-token forward KL)`. However, `ccbg/operators.py:build_value_masked_kl_mlp_db` (updated in `e3a8d62` as the OOD-silence compiler) uses `weight_decay=0.05` (`line 748`), constant LR (`line 1045`), 1-token KL (`line 931`), and **`total_steps = max(1, epochs * steps_per_ep)` (`line 1050`, no `min_steps`!)**. At `batch_size=48, epochs=24`:
     - Monolithic `WIKI_NEW` (`720` examples) runs `360` steps (`< 400`, violating Red-Team Check #9);
     - Suite 6 `K=3` shards (`240` examples/shard) run **`120` steps** ($3.75\times$ under-trained vs `450`-step monolithic);
     - Suite 2 `WIKI_CF` (`96` examples) runs **`48` steps** (trapping zero-initialized `B=0` in the cold-start saddle!).
  2. **S1 Disjoint-Schema Sharding Crash & Unsilenced Cross-Domain Queries (`ccbg/ood_silence.py:1066–1075`):** `build_ood_silence_prompts` looks up `domain_to_rels[ent["domain"]]` and raises `KeyError` (`line 1070`) if passed all `180` `ood_silence_entities` with a single-domain S1 shard dictionary (e.g., `{"cinema": ("director", "composer")}`). Filtering `ood_silence_entities` to `60` `cinema` entities avoids the `KeyError` **but leaves Shard 0 (`cinema`) completely unsilenced on `literature` and `institutions` entities (and unsilenced on `author, publisher, headquarters, founder`)**—causing massive cross-domain crosstalk in S1 `M1b: mount_additive_sum` and `M3a/M3b`!
- **Concrete Fix:**
  1. Add `min_steps: int = 0` (set to `450` across **all** Exp 22 runs: monolithic, `WIKI_CF`, `CounterFact`, and every `K=3` shard), `weight_decay: float = 0.0`, warmup+cosine LR schedule, micro-batch gradient accumulation, and last-16-token KL to `build_value_masked_kl_mlp_db` (or unify behind one shared cartridge trainer used identically across Suites 1–6), asserting `steps_run >= 450` in every run record.
  2. Add `relations_override: Optional[Sequence[str]] = None` to `build_ood_silence_prompts`: when compiling an independent shard $k$ with stored relations $R_k$, pair **all `180` `ood_silence_entities` across all 3 domains** with $R_k$ (`180 × |R_k| × 2` prompts) so shard $k$ silences cross-domain entity types too; for S1 `M1b: mount_additive_sum`, additionally log an ablation silencing `(ood_silence_entities, cal_neg_relations)` (still zero sibling-shard entities and zero sibling-shard relations if schemas are unknown, or per-shard `g_rel`-gated additive sum `sum_k gamma_k(x) ΔW_k`).

---

#### `MUST_FIX-6`: Prevent Test-Set Hyperparameter Peeking & Per-Model Re-Tuning of `(weight*, kl_weight*)`
- **Location:** `docs/exp22_experiment_suite_design.md:46–47, 52–53, 241–255, 321–322`.
- **Defect:** Phase 1 sweeps `ood_silence_weight ∈ {0.5, 2.0, 5.0, 10.0}`, `ood_kl_weight ∈ {0.0, 0.25}` (reverse/forward), and `token_mode` (`~10` configurations) on `Qwen2.5-0.5B-Instruct` to select `(weight*, kl_weight*)`, and Phase 2 (`line 53`) also runs a weight sweep `{0.5, 2.0, 5.0, 10.0}` on `Qwen2.5-1.5B-Instruct`. Selecting `(weight*, kl_weight*)` by inspecting `eval_em` (`EVAL_FRAMES`), `alias_em` (`WIKI_ALIAS`), or `auroc_ood` (`ood_entities`), or picking different `(weight*, kl_weight*)` on `0.5B` vs `1.5B`, leaks the held-out evaluation splits into model selection and inflates family-wise false-positive rates across Table 7.2.
- **Concrete Fix:**
  1. Pre-register a **deterministic `CAL`-only selection rule on `Qwen2.5-0.5B-Instruct` (`seed=7`)**: evaluate `cal_em` (`in_db` facts on `DEFAULT_CAL_FRAMES`) and `cal_p2a_auroc_null` (`cal_in_prompts` vs `cal_null_anchors` on `DEFAULT_CAL_FRAMES`, zero `EVAL_FRAMES`, zero `ood_entities`, zero `WIKI_ALIAS`), and pick the candidate maximizing `cal_p2a_auroc_null` subject to `cal_em >= cal_em(Vanilla) - 0.025` (with `weight=2.0` as deterministic tie-breaker).
  2. **Lock** that single `(weight*, kl_weight*, token_mode="weighted_all")` across all seeds (`7, 42, 101`) and **transfer it frozen (zero re-tuning)** to `Qwen2.5-1.5B-Instruct`, `Llama-3.2-1B-Instruct`, Suite 2 (`WIKI_CF`/`CounterFact`), and Suite 6 (`Sharding`) for all Table 7.2 PASS/PARTIAL/FAIL grading. Report `1.5B` weight-sweep curves strictly as post-hoc sensitivity plots.

---

#### `MUST_FIX-7`: `L_cal` In-Sample Calibration Leakage, `pos_q02` Threshold Collapse, Unstratified `F_cal`/`R_cal` Slicing, and Missing Off-Schema QA / Causal Token-Level `g_rel` Audits in Suite 5
- **Location:** `docs/exp22_experiment_suite_design.md:169–180`, `scripts/run_exp17_wikidata_compression.py:704–743`, `ccbg/sharding.py:400–432`.
- **Defects:**
  1. **`L_cal` Fit-vs-Threshold In-Sample Leakage (`exp22_experiment_suite_design.md:170`):** `_L_CAL` (`ccbg/benchmarks.py:447–460`) has only `12` short 3-sentence paragraphs. Putting all `12` full `L_cal` passages + `48` prefix windows into `neg_fit` and then calibrating `q95(neg_prose_z)` in `neg_cal` on *"held-out-window `L_cal` prose"* from those **same 12 paragraphs** leaks identical prefixes/vocabulary into `neg_cal` in `d = 896..1536`, biasing `neg_prose_z` downward and under-setting `tau_g_logit`. (Similarly, `fit_shard_ingress_gate` in `ccbg/sharding.py:419` sets `neg_cal_logits = tr_logits[len(X_pos):]`—100% in-sample!)
  2. **`pos_q02` Fallback Discards `neg_p95` (`line 170`):** `tau_g_logit = ... if pos_q02 >= neg_p95 else pos_q02` (copied from `exp17:739–742`) throws away `neg_p95` completely whenever 2% of `pos_cal` outliers dip below `neg_p95`, even when `pos_q05 >= neg_p95` (`cal_tpr >= 0.95`!). That fallback is a co-cause of `exp17`'s `0.0` prose block rate.
  3. **Unstratified `F_cal[:24]` / `R_cal[:24]` Slicing (Red-Team Check #1):** `bench["F_cal"]` (`36`) is ordered `[12 capital, 12 element, 12 general]` and `bench["R_cal"]` (`36`) is ordered `[8 syllogism, 8 arithmetic, 8 ordering, 6 boolean, 6 sequence]` (`ccbg/benchmarks.py:157–310`). Slicing `[:24]` (`exp17:704–705`) or `[:16]` (`sharding.py:400–402`) silently drops **100% of `F_cal` general** and **100% of `R_cal` boolean + sequence**!
  4. **Formatting-Shortcut Blind Spot on `"Question: ...\nAnswer:"` & Passage-Final `"."` Perplexity (`exp19:425–438`):** All `pos_fit`/`pos_cal` prompts end in `"\nAnswer:"`, while all `12` full `L_eval` passages end in `"."`. Checking `g_rel` only at the `12` passage-final `"."` tokens (`N = 12`, Wilson 95% CI half-width `±17 pp`) and retroactively assigning `base_nll` to the entire paragraph (`_compute_exact_gated_ppl_ratio`) neither tests causal mid-sentence token gating nor verifies that `g_rel` blocks **off-schema QA prompts that DO end in `"\nAnswer:"`**.
- **Concrete Fix:**
  1. **Strict paragraph split of `L_cal`:** Use `L_cal[:8]` (`8` full passages + `32` prefix windows) exclusively in `neg_fit`, and `L_cal[8:]` (`4` completely unseen paragraphs × `8` prefix/sentence windows = `32` windows) exclusively in `neg_cal` (and pass disjoint `CAL_FRAMES` + `L_cal[8:]` negatives into `fit_shard_ingress_gate` in `ccbg/sharding.py`).
  2. **Stratified `F_cal`/`R_cal` split:** Partition all `36` `F_cal` and `36` `R_cal` items stratified across **every** subtype (`2/3` = `24` stratified into `neg_fit`, `1/3` = `12` stratified into `neg_cal`; zero unstratified `[:24]`/`[:16]` prefix slices).
  3. **Smooth `pos_q05` backoff before dropping `neg_p95`:**
     ```python
     if pos_q02 >= neg_p95:
         tau_g_logit = neg_p95 + 0.25 * (pos_q02 - neg_p95)
     elif pos_q05 >= neg_p95:
         tau_g_logit = neg_p95 + 0.15 * (pos_q05 - neg_p95)
     else:
         tau_g_logit = pos_q05  # Honors cal_tpr >= 0.95 ceiling cleanly
     ```
  4. **Expand Suite 5 held-out evaluation:** Log `g_rel` block rates on **off-schema `wrap_qa` benchmarks** (`F_eval` capitals+elements `24`, `R_eval` `36`, `ADVERSARIAL_FORMAT_SWAP["PURE_R_SHORT_WH"]` `16`), `OLD_WORLD_COMPLETION` (`24`), **and** causal per-token `L_eval` block rate across all `~600` evaluated tokens of `L_eval` alongside both turn-level `ppl_g` and causal token-gated `ppl_g_token`.

---

### `SHOULD_FIX` Findings (Strongly Recommended Rigor Improvements)

#### `SHOULD_FIX-1`: Template-Coupled Silence Trap (`TRAIN_FRAMES` vs. `EVAL_FRAMES`)
- **Location:** `ccbg/ood_silence.py:32–35, 1057–1076`, `docs/exp22_ood_silence_design.md:183–188`, `docs/exp22_experiment_suite_design.md:48, 145–153`.
- **Issue:** Both `DEFAULT_TRAIN_FRAMES` (`"Identify the {rel} of {ent}."` and `"For {ent}, identify the {rel}."`) contain the exact verb `"identify"` (and a single `ent_first` prefix `"Question: For "`), which appear in **0%** of `CAL_FRAMES` and `EVAL_FRAMES` (`"What is..."` / `"Tell me..."`). Because SwiGLU is nonlinear, $\Delta W_{\text{gate}}$ can learn a negative SiLU-dead-zone offset triggered by `"Identify"` / `"For "` (overcome only by positive kicks on `in_db_entities`). On `EVAL_FRAMES`, that negative offset vanishes, potentially causing OOD entities to fire loudly on `EVAL_FRAMES` even when `ood_sil_loss_end` on `TRAIN_FRAMES` is near zero. Currently, `OOD` `rel_write` is never compared across `TRAIN_FRAMES` vs `EVAL_FRAMES`.
- **Concrete Fix:**
  1. Log a `2 × 2` silence generalization diagnostic on every run: `mean(rel_write_max)` across `{ood_silence_entities, ood_entities} × {DEFAULT_TRAIN_FRAMES, DEFAULT_EVAL_FRAMES}` to separate **entity generalization gap** from **template-coupling gap**.
  2. Add one controlled `0.5B` ablation (`Arm C3b`) training **both** positive CE and OOD-silence on `DEFAULT_TRAIN_FRAMES + DEFAULT_GREL_EXTRA_FRAMES` (`4` diverse frames: `"Identify..."`, `"For..."`, `"State..."`, `"Give..."` — still 100% disjoint from `CAL_FRAMES` and `EVAL_FRAMES`!) to test whether multi-verb framing eliminates template-coupled silence.

#### `SHOULD_FIX-2`: Famous-vs-Long-Tail Familiarity Shortcut in Suite 2 (`WIKI_CF`)
- **Location:** `docs/exp22_experiment_suite_design.md:90–101`.
- **Issue:** In `WIKI_CF`, 100% of positive edited entities (`cf_entities`, `N=24`) are **famous high-prior entities** (`sitelinks ∈ [40..133]`, mean `73.2`), whereas 100% of `ood_silence_entities` (`N=180`) are **obscure long-tail entities** (`sitelinks ∈ [1..6]`, mean `3.0`). Early-mid Transformer representations linearly separate famous from obscure entities; pairing famous positives against long-tail silence negatives allows `gate_proj`/`up_proj` to learn `"famous = fire, obscure = silent"`. This simultaneously **inflates** `WIKI_CF vs ood_entities` (`sitelinks ∈ [1..6]`) AUROC via familiarity while **undermining** ungated silence on `old_world_popular` (`sitelinks ∈ [39..125]`). Direct inspection of `/home/tadej/workspace/reasoning-core-wikidata-eval/data/wikidata_exp17_candidates.json` confirms **`211` unused famous Wikidata entities** (`84 cinema, 84 literature, 43 institutions`) are already cached locally.
- **Concrete Fix:** Build a disjoint `famous_ood_silence_entities` sidecar slice (`36` or `48` entities, `12–16/domain`, audited via `audit_ood_silence_zero_overlap` against all 5 snapshot splits) from the `211` unused famous candidates. Run `WIKI_CF` with (a) long-tail OOD-silence (labeled explicitly as zero-shot cross-popularity transfer) and (b) popularity-matched / stratified `(24 famous + 24 long-tail)` OOD-silence, and evaluate `WIKI_CF` provenance primarily against popularity-matched `old_world_popular` (`96` prompts).

#### `SHOULD_FIX-3`: Cross-Split Substring Guard in `audit_ood_silence_zero_overlap` & Stratified Epoch Batching for OOD-Silence
- **Location:** `ccbg/ood_silence.py:850–870`, `ccbg/operators.py:1136–1141`.
- **Issue:** `audit_ood_silence_zero_overlap` only checks `check_substrings` (`lines 850–858`) and `check_rare_tokens` (`lines 860–870`) against `in_db_entities | wiki_alias_items`, permitting `3` real substring overlaps against `cal_null_entities` (`'venetia' <-> 'a venetian reckoning'`, `'solvay process company' <-> 'process'`) and shared content tokens with `ood_entities` (`'angels', 'dream', 'turn', 'vita'`), which can leak subword suppression into `CAL`/`EVAL`. Meanwhile, `ccbg/operators.py:1137` draws `ood_idxs` i.i.d. per step (`~1.1%` of prompts unsampled) instead of stratified without-replacement epoch batches (`exp22_ood_silence_design.md:157`).
- **Concrete Fix:** Extend `check_substrings=True` in `audit_ood_silence_zero_overlap` to guard `s_ood` against normalized labels/aliases of **all 5 snapshot splits + `wiki_alias_items`** (`549` clean candidates still leave `>2.9×` surplus!), and iterate over `ood_cache` via domain×frame-stratified epoch permutations without replacement (`4 rel_first + 4 ent_first` per batch of 8).

#### `SHOULD_FIX-4`: End-to-End Training (`y_patch - y0`) vs. Local 1-Pass Inference (`Δy_local`) Cascade-Cancellation Check
- **Location:** `ccbg/ood_silence.py:452, 669–681`, `docs/exp22_ood_silence_design.md:62–68, 226–229`.
- **Issue:** At $\ell_0 = \min(L_{\text{DB}})$, $y^{\text{patch}}_{\ell_0} - y^{(0)}_{\ell_0} \equiv \Delta y^{\text{local}}_{\ell_0}$ identically. At deeper band layers $\ell_k > \ell_0$, $y^{\text{patch}}_{\ell_k} - y^{(0)}_{\ell_k} = \Delta y^{\text{local}}_{\ell_k}(h^{\text{patch}}_{\ell_k}) + [\mathrm{MLP}^{(0)}_{\ell_k}(h^{\text{patch}}_{\ell_k}) - \mathrm{MLP}^{(0)}_{\ell_k}(h^{(0)}_{\ell_k})]$. If layer $\ell_0$ has small nonzero OOD drift $\delta h_{\ell_k}$ (e.g., on unseen `EVAL_FRAMES`), minimizing $\|y^{\text{patch}}_{\ell_k} - y^{(0)}_{\ell_k}\|_2^2$ trains $\Delta y^{\text{local}}_{\ell_k} \approx -J_{\mathrm{MLP}^{(0)}_{\ell_k}} \delta h_{\ell_k} \neq 0$ to cancel upstream drift, making 1-pass `||Δy_local||_2` *larger* than true 2-pass `||y_patch - y0||_2` at $\ell_k > \ell_0$.
- **Concrete Fix:** Log layer-0 `rel_write_layer_max[:, 0]` AUROC (which has **zero** upstream-drift discrepancy!) alongside 5-layer mean `rel_write_max` AUROC and 2-pass `||y_patch - y0|| / ||y0||` on `OOD` so any cascade-cancellation gap is directly diagnosed (and `LocalMidBandEgress(index_free=True)` already receives `rel_write_layer_max[:, 0..4]`, allowing `clf_2a` to upweight $\ell_0$ automatically).

#### `SHOULD_FIX-5`: `calibrate_tau_shard` Target-Sensitivity Floor & Cross-Shard `CAL` Parity
- **Location:** `ccbg/sharding.py:549–565`, `docs/exp22_experiment_suite_design.md:199–200, 208–212`.
- **Issue:** When `in_q < ood_p95`, `calibrate_tau_shard` (`lines 555–564`) maximizes unconstrained balanced accuracy despite its comment claiming `"while honoring near-target sensitivity"`, which can collapse `cal_tpr` to `0.50–0.70` on overlapping score distributions (e.g., Vanilla `rel_write` control) and compare routers at mismatched recall operating points. In addition, Suite 6 (`line 199`) adds sibling-shard `cal_qas` negatives to `LocalMidBandEgress(index_free=True)` without stating that `M2a`/`M2b` (`K_train`) receive the exact same sibling-shard `cal_qas` negatives.
- **Concrete Fix:** Restrict `cands` in the `in_q < ood_p95` branch of `calibrate_tau_shard` to thresholds with `np.mean(in_s >= t) >= max(0.0, target_tpr - 0.05)` (falling back to `in_q` if empty), and pass identical `CAL` negative sets (both with and without sibling `cal_qas`, logged separately) to `M2` and `M3` shard egress gates.

#### `SHOULD_FIX-6`: Multi-Seed Gate Aggregation, `N = 30` Entity-Clustered Margin Realism, and Non-Substring `WIKI_ALIAS` Sub-Gate
- **Location:** `docs/exp22_experiment_suite_design.md:148–153, 230–255`.
- **Issue:**
  1. Table 7.2 does not specify whether PASS/PARTIAL/FAIL thresholds are evaluated on **multi-seed means** (`seeds {7, 42, 101}` on `0.5B`; `{7, 42}` on `1.5B`) or `seed=7`.
  2. Across `N = 30` independent `ood_entities` (`120` correlated prompts, `1` entity = `3.33 pp`), a `5.0 pp` point-estimate tolerance (`"Pareto90 ood_abstain within 0.05 of jl64"`) is **`1.5` entities** (`SE ≈ 8.2 pp` when 6 entities are discordant, giving `>25%` single-seed flip risk under exact null parity).
  3. `WIKI_ALIAS` (`496` items) comprises `168` substring aliases (`33.9%`) and `328` non-substring aliases (`66.1%`). An overall `alias_em` drop `<= 3.0 pp` in Dimension 2 could hide a larger drop on the `328` non-substring aliases if substring aliases improve.
- **Concrete Fix:**
  1. Specify that all Table 7.2 gates on primary arms are evaluated on the **multi-seed mean** (`3` seeds on `0.5B`, `2` seeds on `1.5B`), with Holm–Bonferroni correction across any multi-arm comparisons.
  2. Pair the `N=30` `OOD` `Pareto90` gate with a pooled unmounted-entity provenance check across `OOD (30) + OLD_WORLD_POPULAR (24) = 54` independent entities (`216` prompts) and require the entity-clustered 95% bootstrap CI not to exclude `-0.02` (`jl64` parity) while beating Vanilla `0 KB` at $p < 0.01$.
  3. Add an explicit non-substring alias sub-gate to Dimension 2: `non_substr_alias_em(OOD-Sil) >= non_substr_alias_em(Vanilla) - 0.040` and `non_substr_alias_to_eval_rw_ratio >= 0.50`.

---

### `NOTE` Findings (Minor Caveats & Interpretation Guidelines)

- **`NOTE-1` (Asymptotic Packing vs. `$0\text{ KB}$` Index Table at `$N_{\text{ent}} = 100\text{K}$`, `docs/exp22_ood_silence_design.md:262–273`):** State explicitly in Section 4.5 and paper tables that `$0.00\text{ KB}$` index RAM at `$N_{\text{ent}} = 100\text{K}$` assumes **sharded scaling** $K = O(N_{\text{ent}} / N_{\text{shard}})$ with fixed $N_{\text{shard}} \approx 60\text{–}200$ per rank-$r$ shard (trading $O(N_{\text{total}})$ key RAM for $O(K)$ router compute), rather than packing $100\text{K}$ entities into one fixed-rank-$2$ adapter.
- **`NOTE-2` (Causal Prefix Identity on `ent_first` `POOL5` Queries, `docs/exp22_experiment_suite_design.md:67–75`):** Because `ood_silence` sets `null_act_weight = 0.0` and trains only on `(ood_silence_entity, stored_rel)`, an `ent_first` `POOL5` prompt (`"Question: Tell me The Secret of Bacchus's genre.\nAnswer:"`) has a **bit-for-bit identical causal prefix up to `t_ent`** as a valid `IN_DB` prompt (`"...'s director"`). Thus `rel_write_max` *must* fire at `t_ent` on `ent_first` `POOL5`; rejecting `POOL5` is causally the role of Stage-1 `g_rel` (and `rel_write_last`), not `rel_write_max`.
- **`NOTE-3` (`_find_entity_rel_pos` Prefix Guard & `Llama` `pad_id` Fallback, `ccbg/ood_silence.py:164–170, 251, 556`):** Search for `entity` after `"Question: "` (or pass character span offsets from `build_ood_silence_prompts`) so synthetic/CounterFact entities overlapping template words cannot match early, and fall back to `tok.eos_token_id` before `0` when `tok.pad_token_id is None`.
- **`NOTE-4` (`F_eval` Authorship Overlap in `g_rel` Off-Schema Audit, `ccbg/benchmarks.py:142–143`):** `F_eval` items `F_eval_gen_0` (`"Who wrote Pride and Prejudice?"`) and `F_eval_gen_1` (`"Who wrote The Divine Comedy?"`) express the stored `literature` relation `author`. Score off-schema `g_rel` block rate on the `24` `capital`+`element` items (or `34` non-authorship items) separately from those `2` in-schema authorship queries.

---

## Complete 12-Point `redteam_checklist.md` Verification Matrix

| # | Red-Team Failure Mode | Current Exp 22 Status | Required Action Before Launch |
|---|---|---|---|
| **1** | **Unstratified Eval Slicing** | **Partial Defect (`MUST_FIX-7`)** | `WIKI_NEW` (`720`), `WIKI_ALIAS` (`496`), `OOD` (`120`), `CF`/`OLD` (`96`) are evaluated in full (good), **but** `F_cal[:24]` / `R_cal[:24]` (`exp17:704–705`) and `[:16]` (`sharding.py:400–402`) drop 100% of `F_cal` general and `R_cal` boolean/sequence subtypes. Replace with subtype-stratified splits over all 36 items. |
| **2** | **Dead Training Templates** | **Partial Defect (`MUST_FIX-2`)** | Clean on `WIKI_NEW` (`DEFAULT_TRAIN_FRAMES` in both CE and OOD-silence). Broken on `CounterFact` if `ds["null_anchor_prompts"]` (`cal_qa`) is used while CE trains on `train_cloze` + `train_qa`. Match both `train_cloze` and `train_qa` in `CounterFact` OOD-silence. |
| **3** | **Self-Match Leakage in `K_train`** | **Partial Defect (`MUST_FIX-4`)** | Clean in `exp17` monolithic (`180` unique entities on `train_qas[0]`, `mean_max_cos_in < 0.9999`), **but** `build_value_masked_kl_mlp_db` (`operators.py:817`) stores `N_facts` (`2×` duplicate entity columns) if called for `M2a`/`M2b` shards. Deduplicate shard `K_train` to `60` unique entities/shard. |
| **4** | **Prompt Token Indexing vs. Padding Side** | **Pass (`NOTE-3`)** | `_left_pad_batch` (`ood_silence.py:184–198`) indexes `[:, -1, :]` and `bi, pad:`; `extract_local_egress_features` / `compute_splice_features` / `extract_query_cache` construct explicit right-padded tensors and index `[bi, slen - 1, :]` / `[bi, :slen]`. No `am.sum()-1` left-pad bug. |
| **5** | **KL Reduction Bug on 3-D Logit Tensors** | **Pass (Check `MUST_FIX-5`)** | `compute_ood_kl_loss` (`ood_silence.py:333–358`) divides by exact `B * T` for both 2-D and 3-D (`reverse` & `forward`, unit-tested). Ensure Core KL uses 16-token `compute_batched_kl_anchor_loss` (`sum / float(tlen)`) everywhere rather than `operators.py:931` 1-token KL. |
| **6** | **Base-Cache Key Collisions** | **Pass (Enforce in runner)** | Spec (`exp22_experiment_suite_design.md:268`) keys all base caches by `(model_id, key_space, tuple(layers), sha1("\n".join(prompts)))`. Ensure `model_id` is included in `base_cache` keys (fixing `exp17:1030, 1665` which omitted `model_id`). |
| **7** | **Active Value Set & Error-Taxonomy Precedence** | **Pass** | Spec (`lines 77–83, 269`) restricts `active_val_set` to active stored values and checks `ent_to_vals[ent]` strictly before `rel_val_sets[rel]`. Add `cross_shard_val_bleed` category in Suite 6 sharding. |
| **8** | **Multi-Chunk Tuple Cloning** | **Pass** | Real Wikidata snapshot (`44–60` unique values/relation, `audit_wikidata_zero_overlap` clean). |
| **9** | **Optimizer Step, Batch-Size & Saturation Confounds** | **Blocking Defect (`MUST_FIX-5`)** | `ccbg/operators.py:1050` lacks `min_steps=450` (running `48` steps on `WIKI_CF` and `120` on `K=3` shards!), uses `weight_decay=0.05`, and lacks cosine warmup. Enforce `min_steps=450, batch_size_eff=48, weight_decay=0.0` across every cartridge in Suites 1–6. |
| **10** | **Cardinality Trap (`LC-3` vs. `HC-256`)** | **Pass** | High-entropy multi-token Wikidata (`44–60` unique values/rel, `H_base ≈ 26.8–32.7 bits/fact`). |
| **11** | **Hardcoded Effective-Rank Fallback** | **Pass** | Thin-QR SVD (`qr(B)`, `qr(A.T)`, `svdvals((rb @ ra.T) * scale)`) asserted `<= rank + 1e-3` (compute before discarding `(A, B)` or via full `svdvals(dw)` on exported `DBCartridge`). |
| **12** | **Formatting Shortcuts & Ingress Calibration** | **Blocking Defect (`MUST_FIX-3`, `MUST_FIX-7`)** | Fix `L_cal[:8]` vs `L_cal[8:]` paragraph split, `pos_q05` threshold backoff, off-schema `wrap_qa` (`F_eval`, `R_eval`, `PURE_R_SHORT_WH`) + causal token-level `L_eval` `g_rel` checks, and separate Gate-2A (`p_2a`) provenance from Gate-2B (`p_2b`) entropy on pre-screened `ood_entities`. |
