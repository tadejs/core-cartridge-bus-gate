# CCBG Experiment 17 — Independent Red-Team Audit (`exp17_neon_review.md`)

**Audit Date:** 2026-12-28  
**Reviewer Model:** Gemini Neon (High) (independent, read-only)  
**Audit Scope:** `/home/tadej/workspace/reasoning-core-wikidata-eval`  
**Artifacts Audited:**
- `reports/exp17_wikidata_compression_summary.md`
- Raw JSON reports (5 files, 90 runs): `exp17_wikidata_qwen25_05b.json` (30), `exp17_wikidata_qwen25_1p5b.json` (24), `exp17_wikidata_qwen25_3b.json` (24), `exp17_wikidata_llama32_1b.json` (6), `exp17_wikidata_smollm2_1p7b.json` (6)
- Snapshot & screening cache: `data/wikidata_exp17_snapshot.json`, `data/wikidata_exp17_screen_cache.json`, `logs/exp17_screen_models*.log`
- Code & plotting scripts: `scripts/run_exp17_wikidata_compression.py`, `scripts/analyze_exp17_results.py`, `scripts/build_wikidata_dataset.py`, `ccbg/bus_controller.py`
- Figures (all 3 present & visually inspected): `reports/figures/exp17_h1_scale_compression.png`, `reports/figures/exp17_h2_depth_pareto.png`, `reports/figures/exp17_gating_and_cf.png`

---

## Verdict: `PASS_WITH_CAVEATS`

**Bottom line:** The raw experimental execution is numerically clean (`90/90` runs complete, zero NaNs/grad-skips, exact zero-mutation weight/logit restoration on all 83 non-CF runs, zero table-vs-JSON arithmetic discrepancies, and strong real-world Wikidata recall at `N=360` facts). **However, the current summary, figures, and several evaluation paths contain major statistical, methodological, and reporting caveats that would draw immediate reviewer rejection if promoted unedited:**
1. **H1 ("larger models compress facts more efficiently") is NOT supported**—it is falsified/reversed across iso-rank and all `|L|=5` iso-parameter buckets, and its Spearman `p=0.000` (`n=3`) and `p=0.037` (`n=5`) values are invalid asymptotic t-approximations (exact two-sided permutation `p = 0.333` and `p = 0.083`, respectively).
2. **`LocalMidBandEgressCos` breaks strict 1-pass fusion on `|L|=5`** (running on bare unmounted `M_base` in a separate forward pass), while the summary omits stock Pareto90 failures and **Figure 3 Panel A silently plots stock Pareto90** in contradiction to the summary tables.
3. **`WIKI_MIXED_BUS` `baseline_hard_abort` has an unfairness bug**: on non-aborted turns (`Base Abort < 1.0`), it evaluates the bare unmounted model without attaching the cartridge, artificially forcing `Base IN_DB = 0.000` across all 8/8 runs.
4. **Several metrics suffer from severe ceiling/floor or baseline artifacts**: vacuous `OldRet = 1.000` on `Qwen2.5-0.5B` (`base_old_em = 0.000`), format-alignment inflation (`OldRet` up to `2.087`, clipped off the top of Figure 2), weak `WIKI_CF` base priors (`orig_em_base = 0.010–0.240` with Llama-1B/SmolLM2 omitted), and `total_cartridge_kb_fp16` mislabeling chance-level `adapter_A_proj` (`3.5 KB`, AUROC `0.456–0.548`) as `best_k_train_kb_fp16`.

---

## 1. Invariant Verification Table

| Invariant / Check | Scope | Expected | Observed | Status |
|---|---|---|---|---|
| Total run count | 5 JSON reports | `90` (`30/24/24/6/6`) | `90` (`30/24/24/6/6`), 0 duplicate `run_id`s | **PASS** |
| Snapshot integrity (`sha256`, split overlaps) | All 5 reports & snapshot | Identical hash, 0 overlaps | `e5a384d2...` on 5/5; `audit.all_clean = True` | **PASS** |
| `max_nan_grad_skips == 0` | 90/90 runs | `0` | `0` across all 90 runs | **PASS** |
| `max_abs_restore_diff == 0.0` | 83 non-CF runs | `0.0` | `0.0` on 83/83 (note: 7 `P3_CF` runs do not log this field) | **PASS** *(minor omission on CF)* |
| `effective_rank_mean <= rank` | 90/90 runs | All `<= rank` | 0 violations (all `<= rank`) | **PASS** |
| Finite numeric values | 5 full JSON trees | 0 `NaN`/`Inf` | 0 non-finite floats | **PASS** |
| `cf_restoration_exact == True` | 7/7 `P3_CF` runs | `True` | `True` on 7/7 (note: only checks EM equality, not logit diff) | **PASS** *(caveat)* |
| `K_train` self-match anti-leakage (`mean_max_cos_in < 0.9999`) | 83 non-CF runs | `< 0.9999` | Max `0.9864` (`qwen2p5_3b_instruct`) | **PASS** |
| `base_em == 0.0` & `base_first_tok_prob < 0.15` on `WIKI_NEW` (`N=360`) | 5 models in `screen_cache` | `0` hits, `0` above `0.15` | `0/360` EM hits, `0/360` `p1 >= 0.15` (max `0.1336`) across 5/5 models | **PASS WITH CAVEAT** *(Qwen-3B screened in eager fp16, not sdpa)* |
| Wilson 95% CIs (`eval_em_ci95`, `n=720`) | 83 non-CF runs | Exact match (`z=1.96`) | 0/83 mismatches | **PASS** |
| Internal compression/recall formulas | 83 non-CF runs | Exact consistency | 0/83 mismatches (`ig_bpp`, `ig_frac`, `ig_100k`, `rec_bpp`, `gen_gap`, `rf/ef` avg) | **PASS** |
| Summary MD table cells vs raw JSONs | All tables in summary MD | Exact match | 0 cell discrepancies | **PASS** *(see §2 for statistical/omission issues)* |
| Required figures exist | `reports/figures/` | 3 PNGs | All 3 exist (`216 KB`, `309 KB`, `206 KB`) | **PASS** *(visual/plotting defects in §2)* |

**Screening backend caveat on `Qwen2.5-3B`:** `build_wikidata_dataset.py` screened `Qwen/Qwen2.5-3B-Instruct` in `float16` **eager** attention (`logs/exp17_screen_models.log`), which avoided NLL NaNs (unlike `1.5B`, which triggered float32 re-screening in `logs/exp17_screen_models_rescore.log`) but degraded left-padded greedy generation (`OLD base_em = 0.0625`, `CF base_em = 0.0417` in `screen_cache` vs. `0.2396` and `0.2083` under `sdpa` in `exp17_wikidata_qwen25_3b.json`). Right-padded `H_base_bits_total` matches closely (`12,049.2` eager vs. `12,047.6` sdpa) and max `base_first_tok_prob = 0.1336 < 0.15`, so `WIKI_NEW` is genuinely unlearned—but `WIKI_NEW base_em == 0.0` was never directly re-verified under `sdpa`.

---

## 2. Summary-vs-Raw-JSON Discrepancies, Omissions & Figure Defects

**Exact arithmetic / rounding cell mismatches:** **None found** (every printed table cell and multi-seed mean±std using `ddof=1` in `exp17_wikidata_compression_summary.md` reproduces the 5 raw JSONs exactly).

**However, 7 substantive statistical, reporting, and figure discrepancies were found:**

1. **Invalid Spearman p-values (`p=0.000` at n=3; `p=0.037` at n=5):**  
   `analyze_exp17_results.py` prints `scipy.stats.spearmanr`'s Student-t asymptotic p-value. For n=3 (all Qwen-only Spearman lines and `r=8`), |ρ|=1.000 triggers division by √(1-ρ²)=0 ⇒ `p=0.000`, whereas the **exact two-sided permutation p-value is 2/3! = 0.3333**. For n=5, |ρ|=0.900 is printed as `p=0.037` (apparently significant at α=0.05), whereas the **exact two-sided permutation p-value is `0.0833`** (NOT significant at α=0.05).
2. **3B LR sensitivity run silently omitted from summary:**  
   `P1_L1_early_r2_ep24_s7_lr0p0015` (`lr=0.0015`, 1 of the 90 runs) is filtered out by `_is_default_lr()` and never reported anywhere in `exp17_wikidata_compression_summary.md`. Raw comparison on `Qwen2.5-3B L1_early r=2 (seed=7)`:
   - `lr=0.0025` (seed 7): `eval_em=0.2194`, `train_em=0.7472`, `ig_bpp=0.11352`, `ig_100k=0.9423`, `ppl_ung=1.0169`, `erank=1.60`, `fro=0.1481`, `auroc_ood (stock/cos) = 0.548/0.949`
   - `lr=0.0025` (seed 42): `eval_em=0.2569`, `train_em=0.8000`, `ig_bpp=0.11734`, `ig_100k=0.9739`, `ppl_ung=1.0087`, `erank=1.77`, `fro=0.1467`, `auroc_ood (stock/cos) = 0.558/0.941`
   - `lr=0.0015` (seed 7): `eval_em=0.1875` (`-3.2pp`), `train_em=0.6278` (`-11.9pp`), `ig_bpp=0.10967`, `ig_100k=0.9103`, `ppl_ung=1.0175`, `erank=1.46`, `fro=0.1106`, `auroc_ood (stock/cos) = 0.569/0.953`
   - **Verdict on 3B LR check:** Lowering LR to `0.0015` clearly under-trains `L1_early r=2` (no sign of instability at `lr=0.0025`). However, LR sensitivity was **not** tested on `early_mid r=2` where `Qwen-3B` shows a huge seed swing (`0.6736` on seed 7 vs. `0.8069` on seed 42, `std=0.0943`).
3. **Summary omits stock `LocalMidBandEgress` Pareto90 numbers, while Figure 3 Panel A plots ONLY stock Pareto90:**  
   H2 tables print `AUROC (stock/cos)` side by side, but the Pareto90 column prints **only** `Pareto90 EM/OOD (cos)` (omitting stock Pareto90 OOD abstention, which averages `0.269` across 83 runs and drops to `0.133–0.367` on `early_mid` for Qwen-1.5B/3B and SmolLM2-1.7B). Conversely, `plot_gating_cf_bus()` (`analyze_exp17_results.py:337`) plots **stock** `pareto_table["cal_tpr_90"]` in Figure 3 Panel A with generic title `"Gating Pareto (cal_tpr=0.90)"`, pooling all 83 runs (including `L1`, `center_mid`, `down_only`, and non-default LR) as unlabeled blue dots.
4. **Figure 2 (`exp17_h2_depth_pareto.png`) clips `OldRet > 1.05` off the chart:**  
   Hardcoding `ax.set_ylim(0.0, 1.05)` cuts off `OldRet` curves reaching `1.105–1.816` (`qwen2p5_1p5b`, `qwen2p5_3b`, `smollm2_1p7b`), while plotting `qwen2p5_0p5b`'s vacuous `0.0/0.0 → 1.000` as a flat line at `1.0` and letting legends occlude `center_mid` and `L1_early` points.
5. **Figure 3 Panel C omits `OptA OOD Abs`:**  
   Hides the collapse of `late_mid` OOD abstention (`0.083–0.167`) while legend text overlaps `OptA Arith = 1.000` bars.
6. **Iso-parameter bucket Spearman stats and `r=8` H2 safety metrics are omitted from summary:**  
   `r=8` runs (`early_mid`, 3 Qwen models) appear in H1 but are omitted from H2 tables (`for rk in (1, 2, 4)`), and iso-param buckets lack correlation summaries.
7. **Misleading `best_k_train_kb_fp16` in raw JSONs (`run_exp17_wikidata_compression.py:1873`):**  
   Hardcodes `best_k_kb = k_comp["adapter_A_proj_fp16"]["kb"]` (`3.5 KB`), even though `adapter_A_proj_fp16` fails completely (`s_key_auroc_ood = 0.456–0.548`, chance level!). The smallest *working* compressed key stores are `jl_proj_64_fp16` (`112.5 KB`, AUROC `0.989–0.995`) and `sign_1bit` (`98.4–225.0 KB`, AUROC `0.991–0.998`)—**28×–64× larger** than the reported `best_k_train_kb_fp16`.

---

## 3. Critical Scientific Verdict

### 3.1 H1 (Model Scale vs. Compression Efficiency): **FALSIFIED / NULL AT ISO-RANK & `L5` ISO-PARAM; WEAK MIXED SIGNAL ONLY AT UNDER-PARAMETERIZED `L1`**
- **Iso-Rank (`early_mid`):** `ig_bits_per_param`, `ig_fraction_per_100k`, and `recall_bits_per_param` all **decrease** with scale (ρ = -0.50 to -1.00). This is largely a **mechanical saturation denominator**: `H_base_bits_total` for 360 facts is bounded (`9,787–12,586` bits, already `92.8%–98.3%` captured at `r=2..8` on `Qwen-0.5B`), whereas fixed-rank cartridge size grows 2.27× with model width (`86.4K → 195.8K` at `r=1`). Even on raw `eval_em`, `Llama-3.2-1B` (`1.24B`) beats all Qwen and SmolLM2 models at `r=1,2,4` (`0.800 / 0.900 / 0.942`), and within Qwen, `0.5B` **outperforms `1.5B` and `3B`** at `r=4` (`0.886 > 0.829 > 0.782`) and `r=8` (`0.944 > 0.872, 0.883`).
- **Iso-Parameter Buckets:** Recomputing Spearman across the 5 buckets reveals a split regime—still **NOT** supporting positive compression scaling in practical regimes:
  - `L1_~35K` (`n=3` Qwen only): `eval_em` increases (`0.052 → 0.062 → 0.176`), `ig_100k` ticks up (`1.702 → 1.716 → 1.816`), **but** `3B` has `+24%` more params than `1.5B` (`39.2K` vs. `31.5K`) and `EM` is unusable (`<0.18`).
  - `L1_~70K` (`n=5`): Qwen `eval_em` rises (`0.132 → 0.134 → 0.238`), but all-model `ig_bpp` (ρ=-0.30) and `ig_100k` (ρ=-0.50, Qwen `0.981 → 0.970 → 0.958`) still decrease, and `3B` gets `+27.5%` more params than Llama/SmolLM2 (`78.3K` vs. `61.4K`).
  - **`L5_~175K`, `L5_~350K`, `L5_~690K` (`n=5` each):** ALL metrics (`eval_em`, `ig_bpp`, `ig_100k`) trend **negatively** with scale! In `L5_~690K`, `eval_em` drops strictly monotonically (`0.944 → 0.942 → 0.829 → 0.819 → 0.782`, ρ = -1.000, exact `p=0.0167`) despite `3B` having `+13.3%` more cartridge params than `0.5B` (`783K` vs. `691K`).
- **Confounders in iso-param buckets:** Bucket tolerance is ±30% (actual parameter spread up to `27.5%`), rank varies within each bucket (changing rsLoRA `scale = sqrt(16/r)/sqrt(3)`), and `Qwen-3B early_mid r=2` exhibits a `13.3pp` seed swing (`0.6736` vs. `0.8069`, `std=0.0943`), undermining single-seed rankings (`n_seeds=1` on `r=1,4,8` and all Llama/SmolLM2 runs).
- **Honest scientific takeaway for H1:** Larger pretrained backbones do **not** act as better low-rank parametric compressors at `N=360`; parameter-normalized bits/param scales inversely with backbone width once capacity approaches `H_base`, and architecture/pretraining family (`Llama-3.2-1B` vs. `Qwen2.5`) matters more than raw parameter count.

### 3.2 `gate_up_down r=2` vs. `down_only r=6`: **GENUINELY STRONG WIN FOR `gate_up_down`, WITH ONE GATING TRADEOFF**
- **Fairness check:** **Exact iso-parameter** (`172,800` on 0.5B; `314,880` on 1.5B) and **exact iso-rsLoRA-scale** (`sqrt(16/2)/sqrt(3) = sqrt(16/6)/1 = 1.6330`). Minor reporting asymmetry: summary compares multi-seed `GUD` mean (`3` / `2` seeds) against single-seed `down_only` (`seed=7`), though matched-seed (`seed=7`) advantage is actually *larger*:
  - `Qwen-0.5B`: `eval_em = 0.744` (`0.734` 3-seed) vs. `0.525` (`+21.9pp`), `ppl_ung = 1.044` vs. `1.068`, `fro = 0.152` vs. `0.278`.
  - `Qwen-1.5B`: `eval_em = 0.696` (`0.691` 2-seed) vs. `0.278` (`+41.8pp`), `ppl_ung = 1.027` vs. `1.048`, `fro = 0.089` vs. `0.175`.
- **Mechanism:** `down_only r=6` reaches `train_em = 0.978` (0.5B) and **`1.000` (1.5B)**—its failure is **severe template overfitting** (`gen_gap = 0.722` on 1.5B), proving SwiGLU `gate_proj`/`up_proj` adaptation is essential for paraphrase generalization across unseen templates.
- **Hidden tradeoff:** `down_only` leaves `gate/up` unperturbed and therefore **beats `GUD` on stock `LocalMidBandEgress` OOD AUROC** (`0.947` vs. `0.834` on 0.5B; `0.911` vs. `0.658` on 1.5B). Also, `Qwen-3B` lacks a `down_only` control run.

### 3.3 H2 (Layer Depth Profile, `|L|=5` & `|L|=1`): **REAL BIMODAL DEPTH TRADEOFF, BUT `OldRet` IS CONFOUNDED**
- **Bimodal recall profile (robust across Qwen 0.5B/1.5B/3B):** `center_mid` (`~50%` depth) collapses on both `|L|=5` (`0.075–0.454` EM) and `|L|=1` (`0.010–0.044` EM), whereas both `early_mid` and `late_mid`/`deep_late` achieve high EM (`0.63–0.94` at `L5`). `|L|=5` dominates `|L|=1` even at matched parameter counts (`L5_~70K` vs `L1_~70K`, e.g., `L1_early r=4` = `0.132–0.364` EM vs `early_mid r=1` = `0.403–0.800`).
- **Fundamental Ingress-vs-Egress depth tension (key finding!):**
  - At **`early_mid`**, pre-MLP entity keys yield strong OOD separation (`s_key_cos_auroc_ood = 0.982–0.998`, `Pareto90 OOD cos = 0.500–1.000`), **but `PreBandIngressGate` (`g_rel`) fails on unstored `Pool5` relations** (`uns_blk = 0.017` on Qwen-0.5B, `0.300` on Qwen-1.5B/3B; `Pool5 ΔKL gated = 2.41–4.77`!) and fails to block prose on Qwen-0.5B/1.5B (`g_rel_prose_block_rate = 0.083 / 0.000`).
  - At **`late_mid`/`deep_late`**, `g_rel` succeeds (`g_rel AUROC = 0.90–0.98`, `Pool5 AUROC = 0.85–0.97`, `prose_block = 0.75–1.00`), **but entity-key OOD separation collapses on Qwen and SmolLM2** (`s_key_cos_auroc_ood = 0.557–0.769`, `Pareto90 OOD cos = 0.017–0.367`, except `Llama-3.2-1B` which stays `0.936–0.957`!).
  - **Implication:** No single band simultaneously achieves high `g_rel` schema isolation AND high entity-key OOD rejection on Qwen/SmolLM2. This points directly toward decoupled multi-depth tapping (late `g_rel` or early entity-key tap + chosen write band).
- **`OldRet` metric is severely confounded:**
  - `Qwen-0.5B` has `base_old_em = 0.0000` → vacuous `OldRet = 1.000` on all 27 runs.
  - `Qwen-1.5B/3B` and `SmolLM2-1.7B` show `OldRet = 1.11–2.09` at `early_mid`/`L1_early` because training on concise `" " + value + "\n"` aligns output formatting and boosts exact-match over verbose base instruct answers.
  - On `Llama-3.2-1B` (the only model with solid base `old_world_popular_em = 0.4688`), ungated mounting drops `OldRet` to `0.51–0.58` (`early_mid`) and `0.31–0.38` (`late_mid`/`deep_late`), exposing substantial ungated interference on famous entities when `g_rel` fires on matching stored relations!

### 3.4 `LocalMidBandEgressCos` vs. Stock `LocalMidBandEgress`: **NECESSARY FIX, BUT NOT 1-PASS ON `|L|=5` AND MUST BE REPORTED HONESTLY**
- **Stock failure is severe:** Across all 83 non-CF runs, stock `LocalMidBandEgress` (`s_key = max_t mean_l (max_k cos * w_norm)`) averages only `0.684` OOD AUROC and **`0.269` Pareto90 OOD abstain** (`0.133–0.367` on `early_mid r=2..4` for Qwen-1.5B/3B and SmolLM2-1.7B). Multiplying by `down_proj` write-norm destroys entity-key separation under `gate_up_down`.
- **Cosine upgrade works strongly at `early_mid`:** Stripping `w_norm` raises `early_mid` mean OOD AUROC from `0.784 → 0.939` and Pareto90 OOD abstain from `0.364 → 0.750` (reaching `0.883–1.000` on Llama-1B, SmolLM2-1.7B, Qwen-3B; still only `0.500–0.583` on Qwen-0.5B/1.5B).
- **Critical 1-pass caveat (`run_exp17_wikidata_compression.py:782–870, 1740–1748`):** `extract_s_key_cos_max()` executes on the **unmounted bare `M_base`** (no cartridge hooks registered). While identical to 1-pass at `min(db_layers)` (and for `|L|=1`), for `|L|=5` layers `l_1..l_4` it reads **unperturbed `M_base` activations that do not exist inside a single mounted forward pass**. Claiming `LocalMidBandEgressCos` is "1-pass fused" on `|L|=5` is currently inaccurate unless `s_key_cos_max` is computed inside the mounted pass (or restricted to `min(db_layers)`).

### 3.5 `WIKI_MIXED_BUS` (`N=24`): **CONCEPTUALLY SOUND TRANSPARENT-BUS SIGNAL, BUT `baseline_hard_abort` HAS AN UNFAIRNESS BUG**
- **Unfair `baseline_hard_abort` bug (`run_exp17_wikidata_compression.py:1495–1504`):** When `any_miss == False` (non-aborted turns: `91.7%` on Qwen-3B `late_mid`, `87.5%` on Qwen-1.5B `late_mid`, `58.3%` on Qwen-0.5B `late_mid`), the `else` branch calls `_generate_text(model, tok, it["prompt"], ...)` on the **bare unmounted `model` without the cartridge attached**. Consequently, `Base IN_DB = 0.000` on **8/8 runs**, making `OptA IN_DB` vs. `Base IN_DB` an invalid strawman comparison!
- **Pre-decomposed structured slots (`oracle_reads`):** The bus evaluates `pre_gate` + `egress_cos` on pre-segmented sub-queries (`it["arith"]["query"]`, `it["in_db"]["lookup_prompt"]`, `it["ood"]["lookup_prompt"]`), NOT end-to-end free-form prompt decomposition by the frozen Core.
- **Hidden stock collapse & `late_mid` collapse:** On `early_mid`, `OptA` (`LocalMidBandEgressCos`) achieves `0.958–1.000` Arith, `0.750–0.833` IN_DB EM, `0.000` hard-abort, and `0.500–1.000` OOD abstain (vs. `Base Abort = 0.625–1.000` and `Base Arith = 0.000–0.375`, which *are* fair comparisons on aborted turns). However, raw JSONs show stock `stock_bus_ood_miss_rate` collapses to `0.167` (SmolLM2) and `0.333` (Qwen-3B), and `late_mid` collapses on OOD abstention even with cosine (`0.083–0.167` across all 3 Qwen models).

### 3.6 Phase 3 `WIKI_CF` (`N=48`): **WEAK BASE PRIORS LIMIT COUNTERFACTUAL OVERRIDE CLAIMS**
- `cf_override_em` is strong at `deep_late` (`0.885–1.000`) and `early_mid` (`0.635–0.958`), with `restoration_exact = True` (7/7) and `PPL× = 0.992–1.019`.
- **Major caveat:** `orig_em_base` is only **`0.010` (`1/96`) on Qwen-0.5B**, **`0.240` on Qwen-1.5B**, and **`0.208` on Qwen-3B**—the models fail exact match on 76%–99% of "known" entities at base! Thus low `orig_prior_bleed_em` (`0.000–0.021`) does not robustly prove suppression of strong parametric memories (and on `Qwen-0.5B late_mid`, `orig_prior_bleed_em = 0.073` is **7× higher** than `orig_em_base = 0.010` because format alignment surfaces latent original answers!). Worse, **`Llama-3.2-1B` (`CF base_em = 0.458`, the strongest base prior!) and `SmolLM2-1.7B` (`0.281`) were never run on `P3_CF`**.

---

## 4. Key Caveats & Reviewer-Facing Limitations (for `paper/PEER_REVIEW.md` Criticism 3)

Even after fixing Exp 17's summary/figures, the following limitations remain open for Criticism 3 and must be stated transparently in the paper:
1. **Multi-cartridge sharding & simultaneous routing remain 100% untested:** Exp 17 mounts a single `N=360` cartridge at a time; Criticism 3's core question—routing across 20 domain/regional shards sharing identical predicates without additive subspace interference—is still unaddressed.
2. **Real-world alias & syntactic generalization lag canonical EM:** Across all 5 models at `early_mid r=2..4`, `alias_em` is only **`0.177–0.371`** (`496` real Wikidata alias queries), and `ent_first` templates consistently lag `rel_first` by **10–35pp** (e.g., `0.561` vs. `0.906` on Qwen-0.5B `r=2`).
3. **No external real-world editing/retrieval baselines (`LoRA+Gate`, `RAG+Gate`, `MEMIT`) on `WIKI_NEW`:** Exp 17 evaluates CCBG variants only (Criticism 5 remains open on Wikidata).
4. **Scale & schema breadth:** Moving from `N=24` synthetic facts (`2` relations) to `N=360` real Wikidata facts (`6` relations, `3` domains) substantially addresses the "toy 12-city" critique, but still tests single-hop extraction over 6 relations (not 50–500 relations or multi-hop MQuAKE/CounterFact).
5. **`K_train` storage overhead:** Uncompressed/dedup `K_train` (`1.6–3.6 MB`) is `4.7×–6.0×` larger than cartridge weights (`338–765 KB`); reporting compressed `jl_proj_64` (`112.5 KB`, AUROC `0.989–0.995`) or `1-bit sign` (`98–225 KB`, AUROC `0.991–0.998`) is essential, while `adapter_A_proj` (`3.5 KB`) fails.
6. **Limited multi-seed coverage:** Only 6 `(model, band, rank)` cells have `n_seeds > 1` (`2–3` seeds), while `Qwen-3B early_mid r=2` already shows `±0.094` std across 2 seeds.

---

## 5. Actionable Fixes (Summary, Analysis Script & Claims — Without Altering Raw JSONs)

1. **Fix `scripts/analyze_exp17_results.py` & regenerate `exp17_wikidata_compression_summary.md`:**
   - Replace `scipy.stats.spearmanr` asymptotic p-values with **exact permutation two-sided p-values** for `n <= 8` (or suppress p-values for `n=3` with an explicit note that exact `p >= 0.333`).
   - Add an explicit **3B LR Sensitivity (`lr=0.0015` vs `0.0025`)** mini-table so all 90/90 runs are accounted for.
   - Add **stock `LocalMidBandEgress` Pareto90 EM/OOD** alongside `cos` in every H2 table, and add `stock_bus_ood_miss_rate` vs. `cos` in the `WIKI_MIXED_BUS` table so stock failure is reported transparently.
   - Report **raw `old_world_popular_em` alongside `OldRet`**, mark `Qwen-0.5B` `OldRet` as `N/A (base=0.000)`, and add a footnote explaining format-alignment `OldRet > 1.0`.
   - Report **`alias_em`**, **`rel_first`/`ent_first`**, **`g_rel` `Pool5` block rate & `ΔKL`**, and **`K_train` compression (`jl_proj_64` / `sign_1bit` vs. failing `adapter_A_proj`)** in the summary.
   - Add a **multi-seed breakdown** and Wilson 95% CIs (`±0.015–0.036` at `n=720`), noting `Qwen-3B r=2` high seed variance (`0.674` vs. `0.807`).
2. **Fix all 3 figures in `scripts/analyze_exp17_results.py`:**
   - **Fig 1 (`exp17_h1_scale_compression.png`):** Add an iso-parameter panel (`L5_~350K` / `L5_~690K` and `L1_~70K`) and error bars on multi-seed points so readers don't misread iso-rank curves alone.
   - **Fig 2 (`exp17_h2_depth_pareto.png`):** Plot `old_world_popular_em` (or expand `ylim` to `[0, 2.2]` with a `y=1.0` reference line), omit vacuous `Qwen-0.5B OldRet`, and move legends outside the plot area.
   - **Fig 3 (`exp17_gating_and_cf.png`):** In Panel A, explicitly plot **both stock and cosine** Pareto90 (color/marker-coded by `early_mid` vs. `late_mid`/`deep_late` and stock vs. cos, excluding `L1`/`center_mid` clutter); in Panel C, include `OptA OOD Abs`, move the legend above the bars, and annotate that `Base IN_DB` is omitted due to the unmounted-fallback bug.
3. **Reframe paper claims honestly (no cherry-picking):**
   - **H1:** State clearly that H1 (improved bits/param with scale) is **not supported** at `N=360` (mechanical saturation denominator at iso-rank; negative EM/compression trend across all `L5` iso-param buckets; positive EM slope only at severely under-parameterized `L1_~35K`).
   - **H2:** Highlight the genuine **Ingress-vs-Egress depth tension** (`early_mid` wins entity-key OOD; `late_mid`/`deep_late` wins `g_rel` schema isolation & prose blocking; `center_mid` collapses) and **`gate_up_down` vs. `down_only`** paraphrase-generalization win (`+22–42pp`).
   - **Gating / Bus / CF caveats:** Disclose (a) stock `LocalMidBandEgress` failure under `gate_up_down` and that `LocalMidBandEgressCos` currently uses an unmounted `M_base` cosine pass on `|L|=5` (requiring a 1-pass `min(db_layers)` or mounted-pass patch in future runs), (b) `WIKI_MIXED_BUS` uses pre-decomposed slots and `baseline_hard_abort` has an unmounted-fallback bug on non-aborted turns (so only compare `Abort` and `Arith` on aborted turns, not `Base IN_DB`), and (c) `WIKI_CF` `orig_em_base` is low (`0.010–0.240`) on Qwen (`Llama-1B` CF remains a high-value follow-up).
4. **Optional targeted follow-up code fixes (for a clean v3 rerun if desired, NOT touching existing raw JSONs):**
   - Fix `baseline_hard_abort` in `evaluate_wiki_mixed_bus` to mount the cartridge on non-aborted turns; fuse `s_key_cos_max` into 1-pass `extract_local_egress_features` (or restrict to `min(db_layers)`); fix `best_k_train_kb_fp16` to select minimum KB among methods with `AUROC >= 0.95`; run `P3_CF` on `Llama-3.2-1B` (`base_em = 0.458`) and re-verify `Qwen-3B` `WIKI_NEW base_em` under `sdpa`.
