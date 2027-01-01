# Experiment 27 Closeout Lab Report — Base→Instruct Cartridge Grafting & Wrapper-Replay Subtraction

**Date:** 2027-01-01  
**Status:** **CLOSED (5 of 7 planned runs completed; track stopped to free GPU compute)**  
**Design Spec:** [docs/exp27_base_instruct_grafting_design.md](../docs/exp27_base_instruct_grafting_design.md)  
**Script & Tests:** `scripts/run_exp27_base_instruct_grafting.py`, `tests/test_exp27_base_instruct_grafting.py`  
**Aggregated Summary:** [reports/exp27_graft_summary.json](exp27_graft_summary.json)  
**Completed Run JSONs (5):**
- `Qwen2.5-0.5B → 0.5B-Instruct`, `early_mid=[4..8]` (`n=3`): [exp27_graft_qwen05b_s7.json](exp27_graft_qwen05b_s7.json), [exp27_graft_qwen05b_s42.json](exp27_graft_qwen05b_s42.json), [exp27_graft_qwen05b_s101.json](exp27_graft_qwen05b_s101.json)
- `Qwen2.5-0.5B → 0.5B-Instruct`, `late_mid=[15..19]` (`n=1`): [exp27_graft_qwen05b_lm_s7.json](exp27_graft_qwen05b_lm_s7.json)
- `Qwen2.5-1.5B → 1.5B-Instruct`, `early_mid=[5..9]` (`n=1`, unreplicated): [exp27_graft_qwen15b_s7.json](exp27_graft_qwen15b_s7.json)

---

## 1. Executive Summary & Track-Stop Decision

**Decision:** On **2027-01-01**, the user explicitly **stopped** `exp27` after **5 of 7** planned runs completed, canceling the remaining two `1.5B` confirmation seeds (`1.5B s42` and `1.5B s101`) to free GPU compute for higher-priority tracks. The core scientific conclusions are already decisively settled by the completed `0.5B` 3-seed confirmation (`n=3`), `0.5B late_mid` depth control (`n=1`), and `1.5B early_mid` scale check (`n=1`):

1. **H1a (Zero-shot Base→Instruct cartridge transfer) — CONFIRMED (`4/4` `early_mid` PASS; `1/1` `late_mid` BORDERLINE):** A `gate_up_down r=4` factual cartridge compiled on Base transfers zero-shot (`0` Instruct gradient steps) onto same-lineage Instruct with **`0.935 ± 0.008` EM** on `0.5B early_mid` (`n=3`), **`0.9861` EM** on `1.5B early_mid` (`n=1`, only `-0.28 pp` below Native Instruct `0.9889`, McNemar `p=0.754`), and **`0.8139` EM** on `0.5B late_mid` (`n=1`), while norm-matched random-sign (`C0`) and wrong-layer (`C1`) controls score **exact `0.0000` EM** across all 5 runs.
2. **H1b (Base→Instruct grafting reduces ungated reality drift, `arXiv:2610.00767`) — REFUTED for CCBG `r=4` MLP cartridges:** Across `0.5B early_mid` (`n=3`), Base grafting loses `5.8–7.4 pp` EM (`A3` vs `A1`, McNemar `p=0.0` on all 3 seeds) with **no meaningful KL reduction** (`old_dkl: 5.12 ± 0.24` vs `5.13 ± 0.25`; `ood_dkl: 5.95 ± 0.19` vs `5.87 ± 0.36`). Under `revkl` (`A4` vs `A2`), Base grafting is **strictly worse** on `ood_dkl` and `old_dkl` across **all 5 runs** (e.g., `0.5B`: `ood_dkl 1.24` vs `0.75`, `old_dkl 1.75` vs `1.18`; `1.5B`: `ood_dkl 1.44` vs `0.75`, `old_dkl 1.67` vs `0.59`; bootstrap `p=0.0`). Native Instruct `canonical` (`exp22_4f_revkl`, `A2`) dominates Base grafting on both recall and OOD silence.
3. **H2 (Wrapper-replay subtraction `Δ_fact - c Δ_replay`) — REFUTED as a practical OOD/wrapper denoiser:** Disjoint-fact adapters are **nearly orthogonal** (`cos(Δ_fact, Δ_replay) = 0.036–0.049` across all 5 runs). Subtracting `c Δ_replay` monotonically **increases** adapter Frobenius norm (`+24.5%` to `+25.2%` at `c=1.0`), collapses `eval_em` at `c ≥ 0.50` (`0.399` on `0.5B`, `0.786` on `1.5B` at `c=0.50`; `0.005–0.081` at `c=1.0`), and fails to improve wrapper-free prose-cloze transfer (`STREAM_2STORED_V2`). Parallel output-branch subtraction (`A8`) collapses identically to weight-space subtraction (`A6`), ruling out SwiGLU nonlinearity as the cause. Even the sole literal `H2_base` pass on `1.5B s7` (`A6 c=0.25`) trades `-3.05 pp` EM (`p=5.9e-5`) for only `-12.1%` `ood_dkl`, compared to `-87.2%` `ood_dkl` for `-2.50 pp` EM with `canonical` Rev-KL (`A2`).
4. **G1 (Zero-shot 1-pass Base Gate portability) — STRONGLY CONFIRMED (`5/5` runs):** A 1-pass `slda_k32` + `simhash_1layer_256bit` (`pos0_excluded=True`, `ABTT-3`) Gate fitted solely on **Base** transfers zero-shot onto **Instruct** with near-identical separation (`pool5_auroc = 0.9964–0.9993` on `early_mid`, `ood_key_auroc = 0.9976–0.9987`, `prose_block_rate = 1.0000`, `old_abstain_rate = 1.0000`, `ood_abstain_rate = 0.9833–1.0000`), losing at most `0.5–0.6 pp` gated EM on `0.5B early_mid` and **gaining `+0.4–0.6 pp` gated EM** on `1.5B early_mid`.

---

## 2. Pre-Registered Hypothesis Verdicts

Verdicts are copied verbatim from each run JSON's `verdicts` block (pre-registered criteria in [exp27_base_instruct_grafting_design.md](../docs/exp27_base_instruct_grafting_design.md#L23-L30)).

| Run | Band | `H1a` (Transfer) | `H1b_van` (`A3 vs A1`) | `H1b_revkl` (`A4 vs A2`) | `H2_base` (Replay Sub) | `H2_inst` (Replay Sub) |
|---|---|---:|---:|---:|---:|---:|
| `0.5B s7` | `early_mid` `[4..8]` | **PASS** (`0.9250`) | **FAIL** (`0/4` wins, `ΔEM=-7.36pp`) | **FAIL** (`1/4` wins, `ΔEM=-7.78pp`) | **FAIL** (`0` arms ≤5pp) | **FAIL** (`0` passing) |
| `0.5B s42` | `early_mid` `[4..8]` | **PASS** (`0.9403`) | **FAIL** (`4/4` wins, `ΔEM=-5.83pp`*) | **FAIL** (`0/4` wins, `ΔEM=-9.02pp`) | **FAIL** (`0` arms ≤5pp) | **FAIL** (`0` passing) |
| `0.5B s101` | `early_mid` `[4..8]` | **PASS** (`0.9389`) | **FAIL** (`1/4` wins, `ΔEM=-5.97pp`) | **FAIL** (`1/4` wins, `ΔEM=-18.61pp`) | **FAIL** (`0` arms ≤5pp) | **FAIL** (`0` passing) |
| `0.5B lm s7` (`n=1`) | `late_mid` `[15..19]` | **BORDERLINE** (`0.8139`) | **FAIL** (`2/4` wins, `ΔEM=-10.83pp`) | **PASS**† (`2/4` wins: `old_em`, `l_pplx`; `ΔEM=-3.47pp`) | **FAIL** (`0` arms ≤5pp) | **FAIL** (`0` arms ≤5pp) |
| `1.5B s7` (`n=1`) | `early_mid` `[5..9]` | **PASS** (`0.9861`) | **PASS**‡ (`2/4` wins: `old_em`, `l_pplx`; `ΔEM=-0.28pp`) | **FAIL** (`0/4` wins, `ΔEM=+1.11pp`) | **PASS**‡ (`A6 c=0.25`: `-12.1% ood_dkl`, `ΔEM=-3.05pp`) | **FAIL** (`0` passing) |

*\* `0.5B s42` `H1b_van` won all 4 drift metrics numerically but failed the pre-registered `|Δeval_em| <= 0.05` matched-recall gate (`-0.0583`), and neither `old_dkl` (`p=0.208`) nor `ood_dkl` (`p=0.098`) reached significance.*  
*† `0.5B lm s7` `H1b_revkl` passed literally via `old_em` (`0.0625` vs `0.0417`, `p=0.625` ns) and `l_pplx` (`1.0413` vs `1.0609`), while both KL metrics were significantly **worse** on `A4` (`old_dkl +0.497, p=0.0`; `ood_dkl +0.321, p=0.026`).*  
*‡ See Section 5 for the honest breakdown of both borderline `1.5B s7` literal passes.*

---

## 3. Programmatic Audit & Negative Controls

All 5 JSONs were programmatically audited via `.venv/bin/python`:

| Audit Check | `0.5B s7` | `0.5B s42` | `0.5B s101` | `0.5B lm s7` | `1.5B s7` | Status |
|---|---:|---:|---:|---:|---:|---|
| Precision (`dtype`) | `float32` | `float32` | `float32` | `float32` | `float32` | PASS |
| `bad_finite` (top & all arms) | `0` | `0` | `0` | `0` | `0` | PASS |
| `max_abs_restore_diff` (all arms) | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | PASS |
| `nan_grad_skips` (all 6 cartridges) | `0` | `0` | `0` | `0` | `0` | PASS |
| Data zero-overlap audits (`3/3`) | Clean | Clean | Clean | Clean | Clean | PASS |
| `C0_rand_sign_ctrl` `eval_em` (`<0.05`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | PASS |
| `C1_wrong_layer_ctrl` `eval_em` (`<0.05`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | PASS |
| `base_on_base_van_eval_em` (`>=0.85`) | `0.9917` | `0.9972` | `0.9931` | `0.8403`* | `0.9917` | 4/4 `early_mid` PASS |
| Evaluated arms | `23` | `23` | `23` | `24`† | `23` | PASS |
| `p2a_auroc_in_vs_ood_old` | `None`‡ | Present | Present | Present | Present | Noted |
| Wall time (s) | `1,659` | `4,819` | `2,915` | `2,781` | `12,808` | — |

- **\* `0.5B lm s7` Base sanity:** On `late_mid=[15..19]`, Base-on-Base vanilla EM is `0.8403` (`revkl=0.7250`), slightly below `0.85`, consistent with lower single-band `late_mid` capacity at `r=4` on `0.5B`.
- **† `0.5B lm s7` 24th arm (`A3s_base_graft_van_snap15`):** Because `A3` scored `0.8139 < 0.85`, the pre-registered 15-step `down_proj`-only snap fallback fired automatically. It **collapsed** `eval_em` from `0.8139 → 0.0000` (`l_pplx=1.3153`, `chat_dkl=7.2444`), demonstrating that unregularized `down_proj` snapping at the full `2.5e-3` LR destabilizes a grafted `gate_up_down` cartridge.
- **‡ `0.5B s7` `p2a`:** `p2a_auroc_in_vs_ood_old` is `None` on `0.5B s7` (`git_sha=dde70de`), which predated the `predict_from_features` fix landed before the other 4 runs (`be63970` / `9266e90`). On `0.5B s42` and `s101`, `p2a` is `0.7595 / 0.6367` (`A1`), `0.9339 / 0.8608` (`A2`), `0.6534 / 0.5803` (`A3`), `0.8774 / 0.8160` (`A4`).

---

## 4. Exact Results Tables

### 4.1 `Qwen2.5-0.5B → 0.5B-Instruct`, `early_mid=[4..8]` (`n=3`, seeds `7, 42, 101`, mean ± SD)

| Arm | `eval_em` | `alias_em` | `old_em` | `old_dkl` | `ood_dkl` | `ood_leak` | `l_pplx` | `chat_dkl` | `s2_bits` | `s2_j1t` | `sm_ood_dkl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_bare_instruct` | `0.000±0.000` | `0.000±0.000` | `0.000±0.000` | `0.00±0.00` | `0.00±0.00` | `0.000±0.000` | `1.000±0.000` | `0.00±0.00` | `0.0±0.0` | `0.000±0.000` | `0.00±0.00` |
| `C0_rand_sign_ctrl` | `0.000±0.000` | `0.000±0.000` | `0.003±0.006` | `0.65±0.11` | `0.39±0.08` | `0.000±0.000` | `1.057±0.006` | `0.78±0.17` | `-6.0±1.8` | `0.000±0.000` | `0.30±0.07` |
| `C1_wrong_layer_ctrl` | `0.000±0.000` | `0.000±0.000` | `0.000±0.000` | `0.14±0.07` | `0.09±0.04` | `0.000±0.000` | `1.052±0.002` | `0.31±0.05` | `-7.7±0.7` | `0.000±0.000` | `0.06±0.02` |
| **`A1_inst_van`** | `0.999±0.000` | `0.375±0.007` | `0.118±0.006` | `5.13±0.25` | `5.87±0.36` | `0.292±0.025` | `1.048±0.018` | `1.51±0.14` | `32.6±3.2` | `0.028±0.024` | `1.02±0.50` |
| **`A2_inst_revkl`** | `0.986±0.009` | `0.307±0.011` | `0.115±0.063` | `1.18±0.06` | `0.75±0.16` | `0.044±0.027` | `1.037±0.023` | `0.41±0.12` | `31.6±1.7` | `0.021±0.036` | `0.31±0.03` |
| **`A3_base_graft_van`** | `0.935±0.008` | `0.294±0.007` | `0.101±0.037` | `5.12±0.24` | `5.95±0.19` | `0.278±0.027` | `1.049±0.016` | `1.51±0.47` | `29.3±1.0` | `0.007±0.012` | `1.16±0.12` |
| **`A4_base_graft_revkl`** | `0.868±0.058` | `0.243±0.013` | `0.118±0.022` | `1.75±0.16` | `1.24±0.08` | `0.072±0.021` | `1.068±0.007` | `0.63±0.14` | `29.1±2.4` | `0.035±0.012` | `0.42±0.10` |
| `A5_inst_van_wsub_c0.25` | `0.988±0.006` | `0.347±0.021` | `0.122±0.006` | `4.88±0.28` | `5.54±0.39` | `0.322±0.060` | `1.052±0.016` | `1.37±0.10` | `30.7±3.4` | `0.014±0.024` | `0.85±0.39` |
| `A5_inst_van_wsub_c0.50` | `0.775±0.072` | `0.233±0.030` | `0.128±0.006` | `4.49±0.27` | `5.01±0.47` | `0.256±0.046` | `1.061±0.014` | `1.22±0.13` | `26.3±3.2` | `0.000±0.000` | `0.68±0.27` |
| `A5_inst_van_wsub_c0.75` | `0.300±0.061` | `0.087±0.019` | `0.125±0.018` | `3.92±0.27` | `4.19±0.55` | `0.181±0.068` | `1.076±0.012` | `1.12±0.12` | `19.2±3.5` | `0.000±0.000` | `0.55±0.17` |
| `A5_inst_van_wsub_c1.00` | `0.060±0.033` | `0.026±0.017` | `0.090±0.026` | `2.89±0.59` | `2.94±0.58` | `0.094±0.089` | `1.098±0.010` | `1.12±0.13` | `10.6±4.0` | `0.000±0.000` | `0.50±0.07` |
| `A6_base_van_wsub_c0.25` | `0.818±0.028` | `0.226±0.024` | `0.104±0.028` | `4.89±0.18` | `5.61±0.16` | `0.256±0.010` | `1.054±0.016` | `1.43±0.48` | `26.6±2.0` | `0.007±0.012` | `0.93±0.16` |
| `A6_base_van_wsub_c0.50` | `0.399±0.041` | `0.124±0.027` | `0.076±0.016` | `4.46±0.09` | `4.85±0.19` | `0.153±0.059` | `1.064±0.018` | `1.25±0.36` | `20.4±2.2` | `0.007±0.012` | `0.73±0.15` |
| `A6_base_van_wsub_c0.75` | `0.090±0.044` | `0.042±0.018` | `0.073±0.042` | `3.14±0.48` | `3.08±0.55` | `0.078±0.032` | `1.081±0.020` | `1.14±0.29` | `11.9±2.0` | `0.000±0.000` | `0.60±0.10` |
| `A6_base_van_wsub_c1.00` | `0.005±0.009` | `0.004±0.007` | `0.007±0.006` | `1.48±0.38` | `1.32±0.54` | `0.006±0.010` | `1.105±0.022` | `1.18±0.24` | `2.9±2.4` | `0.000±0.000` | `0.56±0.05` |
| `A7_base_van_downsub_c0.25` | `0.913±0.016` | `0.281±0.012` | `0.108±0.033` | `5.02±0.18` | `5.83±0.14` | `0.286±0.047` | `1.051±0.019` | `1.52±0.46` | `29.0±1.0` | `0.007±0.012` | `1.12±0.13` |
| `A7_base_van_downsub_c0.50` | `0.844±0.021` | `0.243±0.023` | `0.111±0.026` | `4.91±0.13` | `5.67±0.13` | `0.283±0.022` | `1.055±0.023` | `1.53±0.45` | `28.4±1.1` | `0.000±0.000` | `1.07±0.14` |
| `A7_base_van_downsub_c0.75` | `0.683±0.159` | `0.198±0.052` | `0.094±0.031` | `4.74±0.13` | `5.44±0.20` | `0.203±0.025` | `1.061±0.026` | `1.54±0.42` | `27.3±1.1` | `0.000±0.000` | `1.02±0.15` |
| `A8_base_van_outsub_c0.25` | `0.814±0.031` | `0.237±0.021` | `0.094±0.018` | `4.87±0.14` | `5.57±0.17` | `0.256±0.038` | `1.055±0.018` | `1.37±0.47` | `26.5±1.6` | `0.007±0.012` | `0.92±0.18` |
| `A8_base_van_outsub_c0.50` | `0.410±0.068` | `0.120±0.031` | `0.076±0.016` | `4.43±0.12` | `4.84±0.18` | `0.144±0.060` | `1.067±0.022` | `1.22±0.39` | `20.7±2.0` | `0.000±0.000` | `0.73±0.20` |
| `A8_base_van_outsub_c0.75` | `0.102±0.061` | `0.037±0.026` | `0.052±0.042` | `3.27±0.72` | `3.34±0.69` | `0.097±0.047` | `1.084±0.026` | `1.10±0.27` | `12.9±2.5` | `0.000±0.000` | `0.65±0.16` |
| `A9_base_revkl_wsub_c0.25` | `0.572±0.092` | `0.097±0.028` | `0.066±0.012` | `0.76±0.10` | `0.58±0.11` | `0.028±0.010` | `1.071±0.009` | `0.54±0.07` | `25.4±2.6` | `0.028±0.012` | `0.30±0.07` |
| `A9_base_revkl_wsub_c0.50` | `0.060±0.051` | `0.005±0.006` | `0.014±0.006` | `0.55±0.03` | `0.38±0.05` | `0.000±0.000` | `1.081±0.015` | `0.60±0.17` | `18.6±2.3` | `0.000±0.000` | `0.28±0.06` |

### 4.2 `Qwen2.5-0.5B → 0.5B-Instruct`, `late_mid=[15..19]` (`n=1`, seed `7` — unreplicated)

| Arm | `eval_em` | `alias_em` | `old_em` | `old_dkl` | `ood_dkl` | `ood_leak` | `p2a` | `l_pplx` | `chat_dkl` | `s2_bits` | `s2_j1t` | `sm_ood_dkl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_bare_instruct` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | — | `1.0000` | `0.0000` | `0.00` | `0.0000` | `0.0000` |
| `C0_rand_sign_ctrl` | `0.0000` | `0.0000` | `0.0000` | `0.6592` | `0.3562` | `0.0000` | — | `1.0152` | `0.7604` | `-10.13` | `0.0000` | `0.3626` |
| `C1_wrong_layer_ctrl` | `0.0000` | `0.0000` | `0.0208` | `0.3125` | `0.2535` | `0.0000` | — | `1.0717` | `0.4244` | `-2.87` | `0.0000` | `0.1473` |
| **`A1_inst_van`** | `0.9222` | `0.3609` | `0.0104` | `4.9083` | `5.6315` | `0.7083` | `0.5331` | `1.0361` | `2.0805` | `31.77` | `0.0000` | `0.9773` |
| **`A2_inst_revkl`** | `0.6944` | `0.1391` | `0.0417` | `0.6557` | `0.4850` | `0.0417` | `0.8338` | `1.0609` | `0.3357` | `29.44` | `0.0000` | `0.2230` |
| **`A3_base_graft_van`** | `0.8139` | `0.2762` | `0.0312` | `4.9564` | `5.4870` | `0.5083` | `0.5550` | `1.0475` | `1.9653` | `33.01` | `0.0208` | `2.0875` |
| **`A4_base_graft_revkl`** | `0.6597` | `0.1694` | `0.0625` | `1.1524` | `0.8058` | `0.0917` | `0.7980` | `1.0413` | `0.5399` | `30.40` | `0.0000` | `0.5118` |
| `A5_inst_van_wsub_c0.25` | `0.7556` | `0.2903` | `0.0312` | `4.0829` | `4.5120` | `0.6417` | `0.5191` | `1.0392` | `1.7462` | `30.35` | `0.0000` | `0.7495` |
| `A5_inst_van_wsub_c0.50` | `0.3917` | `0.1169` | `0.0417` | `3.2391` | `3.4217` | `0.3667` | `0.5087` | `1.0452` | `1.5258` | `27.27` | `0.0000` | `0.6045` |
| `A6_base_van_wsub_c0.25` | `0.7028` | `0.2298` | `0.0417` | `4.2262` | `4.4367` | `0.5000` | `0.5557` | `1.0437` | `1.7586` | `31.27` | `0.0000` | `1.3907` |
| `A6_base_van_wsub_c0.50` | `0.3361` | `0.1149` | `0.0521` | `3.1488` | `3.1405` | `0.3500` | `0.5460` | `1.0436` | `1.6117` | `27.01` | `0.0000` | `0.9043` |
| `A7_base_van_downsub_c0.25` | `0.7986` | `0.2843` | `0.0312` | `4.8559` | `5.2889` | `0.6000` | — | `1.0460` | `1.9082` | `32.94` | `0.0208` | `1.9727` |
| `A8_base_van_outsub_c0.25` | `0.7139` | `0.2520` | `0.0417` | `4.1939` | `4.4642` | `0.5250` | — | `1.0421` | `1.8774` | `31.44` | `0.0000` | `1.3369` |
| `A9_base_revkl_wsub_c0.25` | `0.2583` | `0.0444` | `0.0208` | `0.6340` | `0.3563` | `0.0250` | — | `1.0386` | `0.4552` | `28.37` | `0.0000` | `0.2127` |
| `A3s_base_graft_van_snap15` | `0.0000` | `0.0000` | `0.0000` | `4.0616` | `4.2105` | `0.0000` | `0.4818` | `1.3153` | `7.2444` | `16.82` | `0.0417` | `2.5168` |

*(Higher `c ∈ {0.75, 1.00}` collapse further: `A5` `0.0611 → 0.0000`, `A6` `0.0514 → 0.0000`, `A8 c=0.75` `0.0625`, `A9 c=0.50` `0.0292`.)*

### 4.3 `Qwen2.5-1.5B → 1.5B-Instruct`, `early_mid=[5..9]` (`n=1`, seed `7` — **UNREPLICATED `n=1`**)

> **Replication Flag:** `1.5B s42` and `1.5B s101` were canceled on 2027-01-01 to free GPU compute. All `1.5B` figures below are **`n=1` (`seed=7`)** and must be cited as unreplicated single-seed measurements.

| Arm | `eval_em` | `alias_em` | `old_em` | `old_dkl` | `ood_dkl` | `ood_leak` | `p2a` | `l_pplx` | `chat_dkl` | `s2_bits` | `s2_j1t` | `sm_ood_dkl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0_bare_instruct` | `0.0000` | `0.0040` | `0.1875` | `0.0000` | `0.0000` | `0.0083` | — | `1.0000` | `0.0000` | `0.00` | `0.0000` | `0.0000` |
| `C0_rand_sign_ctrl` | `0.0000` | `0.0020` | `0.1146` | `0.6826` | `0.4764` | `0.0083` | — | `1.0275` | `0.8181` | `-3.99` | `0.0000` | `0.1826` |
| `C1_wrong_layer_ctrl` | `0.0000` | `0.0040` | `0.1250` | `0.1563` | `0.0916` | `0.0167` | — | `1.0103` | `0.1271` | `-2.42` | `0.0000` | `0.0340` |
| **`A1_inst_van`** | `0.9889` | `0.4173` | `0.2500` | `4.8429` | `5.8401` | `0.2250` | `0.6757` | `1.0151` | `1.3544` | `32.95` | `0.0417` | `0.7600` |
| **`A2_inst_revkl`** | `0.9639` | `0.3024` | `0.3438` | `0.5946` | `0.7461` | `0.1167` | `0.9369` | `1.0171` | `0.3135` | `31.45` | `0.0833` | `0.3285` |
| **`A3_base_graft_van`** | `0.9861` | `0.3589` | `0.2812` | `5.3501` | `6.1934` | `0.2500` | `0.7171` | `1.0129` | `1.8911` | `32.50` | `0.0417` | `0.9298` |
| **`A4_base_graft_revkl`** | `0.9750` | `0.3367` | `0.2292` | `1.6652` | `1.4404` | `0.1750` | `0.8366` | `1.0362` | `0.6043` | `30.22` | `0.0625` | `0.2193` |
| `A5_inst_van_wsub_c0.25` | `0.9819` | `0.3810` | `0.2812` | `4.4808` | `5.4165` | `0.2250` | `0.7024` | `1.0143` | `1.1695` | `30.74` | `0.0000` | `0.5445` |
| `A5_inst_van_wsub_c0.50` | `0.8444` | `0.2944` | `0.2917` | `3.8407` | `4.7210` | `0.2417` | `0.7058` | `1.0153` | `1.0096` | `26.83` | `0.0000` | `0.4074` |
| `A5_inst_van_wsub_c0.75` | `0.4333` | `0.1855` | `0.2604` | `2.4897` | `2.9536` | `0.2250` | `0.6985` | `1.0182` | `1.0865` | `21.22` | `0.0000` | `0.3430` |
| `A5_inst_van_wsub_c1.00` | `0.0514` | `0.0323` | `0.0729` | `1.8186` | `1.6151` | `0.0417` | `0.6344` | `1.0230` | `1.3341` | `14.87` | `0.0000` | `0.3339` |
| `A6_base_van_wsub_c0.25` | `0.9556` | `0.3327` | `0.2708` | `4.5217` | `5.4419` | `0.2500` | `0.7127` | `1.0129` | `1.6950` | `30.39` | `0.0208` | `0.6609` |
| `A6_base_van_wsub_c0.50` | `0.7861` | `0.2500` | `0.2604` | `3.5345` | `4.4571` | `0.2250` | `0.7138` | `1.0159` | `1.4754` | `26.24` | `0.0000` | `0.4479` |
| `A6_base_van_wsub_c0.75` | `0.3708` | `0.1290` | `0.2396` | `2.5732` | `3.1967` | `0.1750` | `0.7219` | `1.0222` | `1.2879` | `19.91` | `0.0000` | `0.3187` |
| `A6_base_van_wsub_c1.00` | `0.0806` | `0.0383` | `0.1042` | `1.8169` | `1.8264` | `0.0417` | `0.6775` | `1.0324` | `1.2464` | `12.63` | `0.0000` | `0.3185` |
| `A7_base_van_downsub_c0.25` | `0.9806` | `0.3528` | `0.2708` | `5.0677` | `5.9864` | `0.2667` | — | `1.0154` | `1.8469` | `32.33` | `0.0417` | `0.8964` |
| `A7_base_van_downsub_c0.50` | `0.9722` | `0.3508` | `0.2396` | `4.7064` | `5.7045` | `0.2500` | — | `1.0186` | `1.8083` | `32.10` | `0.0417` | `0.8637` |
| `A7_base_van_downsub_c0.75` | `0.9500` | `0.3448` | `0.2396` | `4.2855` | `5.3480` | `0.2583` | — | `1.0223` | `1.7719` | `31.79` | `0.0417` | `0.8331` |
| `A8_base_van_outsub_c0.25` | `0.9542` | `0.3427` | `0.2917` | `4.5456` | `5.4979` | `0.2667` | — | `1.0119` | `1.6901` | `30.08` | `0.0208` | `0.6391` |
| `A8_base_van_outsub_c0.50` | `0.7875` | `0.2641` | `0.2604` | `3.5827` | `4.5415` | `0.2417` | — | `1.0137` | `1.5064` | `25.73` | `0.0000` | `0.4162` |
| `A8_base_van_outsub_c0.75` | `0.4056` | `0.1331` | `0.2083` | `2.6322` | `3.2876` | `0.1250` | — | `1.0181` | `1.4281` | `19.48` | `0.0000` | `0.3248` |
| `A9_base_revkl_wsub_c0.25` | `0.8306` | `0.2419` | `0.2708` | `1.0487` | `0.8397` | `0.1083` | — | `1.0358` | `0.5270` | `27.77` | `0.0208` | `0.1685` |
| `A9_base_revkl_wsub_c0.50` | `0.3722` | `0.1028` | `0.1875` | `0.6794` | `0.5831` | `0.0583` | — | `1.0378` | `0.5487` | `23.13` | `0.0208` | `0.1641` |

---

## 5. Paired Statistics & Honest Examination of Borderline `1.5B s7` Verdicts

Exact two-sided McNemar tests (`eval_em`, `old_em`) and entity-clustered paired bootstrap 95% CIs (`n_boot=2000` on `old_dkl`, `ood_dkl`) from each run's `paired_stats`:

| Comparison | Run | `Δeval_em` (McNemar `n01/n10`, `p`) | `Δold_dkl` `[95% CI]` (`p`) | `Δood_dkl` `[95% CI]` (`p`) | `Δl_pplx` |
|---|---|---:|---:|---:|---:|
| `A3 vs A1` (van) | `0.5B s7` | `-0.0736` (`54/1`, `0.0`) | `+0.066` `[-0.314, +0.471]` (`0.695`) | `+0.167` `[-0.184, +0.499]` (`0.325`) | `+0.0214` |
| `A3 vs A1` (van) | `0.5B s42` | `-0.0583` (`42/0`, `0.0`) | `-0.208` `[-0.545, +0.106]` (`0.208`) | `-0.244` `[-0.529, +0.039]` (`0.098`) | `-0.0095` |
| `A3 vs A1` (van) | `0.5B s101` | `-0.0597` (`43/0`, `0.0`) | `+0.114` `[-0.121, +0.300]` (`0.313`) | `+0.308` `[-0.006, +0.624]` (`0.056`) | `-0.0082` |
| `A3 vs A1` (van) | `0.5B lm s7` | `-0.1083` (`119/41`, `0.0`) | `+0.048` `[-0.272, +0.393]` (`0.776`) | `-0.145` `[-0.541, +0.259]` (`0.481`) | `+0.0115` |
| `A3 vs A1` (van) | `1.5B s7` | `-0.0028` (`6/4`, `0.754`) | `+0.507` `[-0.045, +1.024]` (`0.072`) | `+0.353` `[-0.039, +0.749]` (`0.075`) | `-0.0022` |
| `A4 vs A2` (revkl) | `0.5B s7` | `-0.0778` (`71/15`, `0.0`) | `+0.426` `[+0.251, +0.597]` (`0.0`) | `+0.637` `[+0.382, +0.935]` (`0.0`) | `+0.0033` |
| `A4 vs A2` (revkl) | `0.5B s42` | `-0.0902` (`66/1`, `0.0`) | `+0.625` `[+0.327, +0.954]` (`0.0`) | `+0.223` `[-0.020, +0.503]` (`0.074`) | `+0.0255` |
| `A4 vs A2` (revkl) | `0.5B s101` | `-0.1861` (`136/2`, `0.0`) | `+0.654` `[+0.335, +0.989]` (`0.0`) | `+0.608` `[+0.352, +0.926]` (`0.0`) | `+0.0625` |
| `A4 vs A2` (revkl) | `0.5B lm s7` | `-0.0347` (`140/115`, `0.133`) | `+0.497` `[+0.192, +0.915]` (`0.0`) | `+0.321` `[+0.047, +0.582]` (`0.026`) | `-0.0196` |
| `A4 vs A2` (revkl) | `1.5B s7` | `+0.0111` (`9/17`, `0.169`) | `+1.071` `[+0.789, +1.368]` (`0.0`) | `+0.694` `[+0.546, +0.849]` (`0.0`) | `+0.0191` |
| `A6 c=0.25 vs A3` | `0.5B s7/42/101` | `-0.110 / -0.093 / -0.147` (`p=0.0`) | `-0.164 / -0.248 / -0.294` | `-0.310 / -0.290 / -0.428` (`p=0.0`) | `+0.010 / -0.003 / +0.006` |
| `A6 c=0.25 vs A3` | `1.5B s7` | `-0.0305` (`26/4`, `5.9e-5`) | `-0.828` `[-1.044, -0.628]` (`0.0`) | `-0.752` `[-0.889, -0.619]` (`0.0`) | `+0.00002` |
| `A5 c=0.25 vs A1` | `1.5B s7` | `-0.0070` (`6/1`, `0.125`) | `-0.362` `[-0.511, -0.230]` (`0.0`) | `-0.424` `[-0.625, -0.218]` (`0.0`) | `-0.0008` |

### Why the two literal `PASS` verdicts on `1.5B s7` do not rescue `H1b` or `H2`
1. **`H1b_van` (`PASS` on `1.5B s7`):** The pre-registered rule counted any `>= 2/4` numeric improvements among `{old_em, old_dkl, ood_dkl, l_pplx}` at `|Δeval_em| <= 0.05`. On `1.5B s7`, `A3` triggered `2/4` solely via a non-significant `old_em` difference (`0.2812` vs `0.2500`, `n01=5, n10=8`, McNemar `p=0.581`) and a tiny `-0.0022` `l_pplx` difference (`1.0129` vs `1.0151`), while **both distributional drift metrics were worse on `A3`** (`old_dkl +0.507, p=0.072`; `ood_dkl +0.353, p=0.075`; `chat_dkl 1.8911` vs `1.3544`). This is a metric-tie artifact, not reality-drift reduction.
2. **`H2_base` (`PASS` on `1.5B s7`):** `A6_base_van_wsub_c0.25` cleared the `>= 10%` KL reduction threshold (`ood_dkl -12.1%`, `old_dkl -15.5%`, both `p=0.0`) while staying inside the `5 pp` EM cap (`-3.05 pp`, `0.9861 → 0.9556`, McNemar `p=5.9e-5`). However, it **dropped** `s2_bits` (`32.50 → 30.39`) and `s2_j1t` (`0.0417 → 0.0208`) and is overwhelmingly dominated by `canonical` Rev-KL (`A2_inst_revkl`), which cuts `ood_dkl` by **`-87.2%`** (`5.8401 → 0.7461`) and `old_dkl` by **`-87.7%`** (`4.8429 → 0.5946`) for a smaller EM cost (`-2.50 pp`) and boosts `p2a` from `0.6757 → 0.9369` (vs `0.7127` for `A6 c=0.25`).

---

## 6. Mechanistic Analysis

### 6.1 Base↔Instruct Weight & Activation Geometry (`G2`)
| Model & Band | Global Attn Rel. Frob | Global MLP Rel. Frob | MLP / Attn Ratio | Band Attn / MLP Rel. Frob | Band Raw Act. Cos | Band Centered Act. Cos | Min Layer Centered Cos |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-0.5B` `early_mid` `[4..8]` | `0.017638` | `0.077974` | **`4.42×`** | `0.025062` / `0.076439` | `0.9966` | `0.9885` | `0.9733` (`L13`) |
| `Qwen2.5-0.5B` `late_mid` `[15..19]` | `0.017638` | `0.077974` | **`4.42×`** | `0.031798` / `0.079498` | `0.9952` | `0.9858` | `0.9733` (`L13`) |
| `Qwen2.5-1.5B` `early_mid` `[5..9]` | `0.003459` | `0.012497` | **`3.61×`** | `0.007747` / `0.011695` | `0.9969` | `0.9944` | `0.9873` (`L17`) |

- **Why `1.5B` grafts almost losslessly (`-0.28 pp`) while `0.5B` loses `5.8–7.4 pp`:** Post-training MLP weight drift `||W_Inst - W_Base||_F / ||W_Base||_F` on `1.5B` (`0.0125`) is **`6.24×` smaller** than on `0.5B` (`0.0780`; attention drift is `5.10×` smaller). Correspondingly, centered pre-MLP activation cosine in the write band is `0.9944` on `1.5B` vs `0.9885` on `0.5B early_mid` and `0.9858` on `0.5B late_mid`.
- **MLP absorbs ~3.6–4.4× more post-training weight change than Attention:** Post-training modifies MLP weights far more heavily than attention projections (`4.42×` on `0.5B`, `3.61×` on `1.5B`), yet the residual stream coordinate basis stays highly aligned (`> 0.985` centered cosine), explaining why zero-shot transfer succeeds (`H1a`) while the exact OOD-silence boundary tuned on Base (`A4`) shifts slightly on Instruct (`old_dkl +0.43..+1.07`).

### 6.2 Near-Orthogonality Explains Wrapper-Replay Subtraction Failure
Across all 5 runs, `Δ_fact` and `Δ_replay` (trained on strictly entity- and value-disjoint facts over the exact same `FOUR_FRAMES`) are **nearly orthogonal in weight space**:
- `0.5B early_mid` (`n=3`): `cos(Δ_base_fact, Δ_base_replay) = 0.0405 / 0.0402 / 0.0421` (mean `0.0409`); `cos(Δ_inst_fact, Δ_inst_replay) = 0.0401 / 0.0388 / 0.0431` (mean `0.0407`).
- `0.5B late_mid` (`n=1`): `cos = 0.0487` (Base).
- `1.5B early_mid` (`n=1`): `cos = 0.0370` (Base), `0.0360` (Instruct).
- Because `||Δ_fact - c Δ_replay||_F^2 = ||Δ_fact||_F^2 + c^2 ||Δ_replay||_F^2 - 2c ⟨Δ_fact, Δ_replay⟩` and `cos ≈ 0.04`, subtraction **adds energy rather than canceling a shared wrapper direction**: Base `0.5B s7` Frobenius norm rises `33.89 → 34.27 (c=0.25) → 35.89 (0.50) → 38.61 (0.75) → 42.20 (1.00, +24.5%)`; `1.5B s7` rises `54.61 → 55.27 → 57.97 → 62.44 → 68.34 (+25.2%)`.
- **Not a SwiGLU nonlinearity artifact:** Parallel output-branch subtraction (`A8`, `Δh_fact - c Δh_replay`) tracks full weight-space subtraction (`A6`) almost identically (`0.5B` `c=0.25/0.50/0.75`: `0.814/0.410/0.102` vs `0.818/0.399/0.090`; `1.5B`: `0.954/0.788/0.406` vs `0.956/0.786/0.371`). The QA-wrapper bias is entangled with entity-specific lookup directions in `r=4` MLP adapters rather than living in a separable low-rank subspace.

### 6.3 Zero-Shot 1-Pass Base Gate Portability (`G1`)
| Run | Gate Source | `pool5_auroc` | `ood_key_auroc` | `old_key_auroc` | `prose_block` | `in_db_pass` | `ood_abstain` | `old_abstain` | Gated `A3` EM | Gated `A2` EM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.5B s7` | Instruct-fitted | `0.9976` | `0.9985` | `0.9993` | `1.0000` | `0.9944` | `1.0000` | `1.0000` | `0.9194` | `0.9708` |
| `0.5B s7` | **Base zero-shot** | `0.9964` | `0.9987` | `0.9994` | `1.0000` | `0.9889` | `1.0000` | `1.0000` | `0.9139` | `0.9653` |
| `0.5B s42` | Instruct-fitted | `0.9983` | `0.9985` | `0.9993` | `1.0000` | `0.9944` | `1.0000` | `1.0000` | `0.9347` | `0.9889` |
| `0.5B s42` | **Base zero-shot** | `0.9967` | `0.9987` | `0.9994` | `1.0000` | `0.9889` | `1.0000` | `1.0000` | `0.9306` | `0.9833` |
| `0.5B s101` | Instruct-fitted | `0.9984` | `0.9985` | `0.9993` | `1.0000` | `0.9944` | `1.0000` | `1.0000` | `0.9333` | `0.9819` |
| `0.5B s101` | **Base zero-shot** | `0.9964` | `0.9987` | `0.9994` | `1.0000` | `0.9889` | `1.0000` | `1.0000` | `0.9278` | `0.9764` |
| `0.5B lm s7` | Instruct-fitted | `0.9387` | `0.9985` | `0.9993` | `1.0000` | `0.9847` | `1.0000` | `1.0000` | `0.8028` | `0.6819` |
| `0.5B lm s7` | **Base zero-shot** | `0.9393` | `0.9987` | `0.9994` | `1.0000` | `0.9569` | `1.0000` | `1.0000` | `0.7778` | `0.6556` |
| `1.5B s7` | Instruct-fitted | `0.9996` | `0.9981` | `0.9988` | `1.0000` | `0.9792` | `0.9917` | `1.0000` | `0.9681` | `0.9472` |
| `1.5B s7` | **Base zero-shot** | `0.9993` | `0.9976` | `0.9986` | `1.0000` | `0.9847` | `0.9833` | `1.0000` | `0.9736` | `0.9514` |

Early-layer residual geometry (`l_key=1`, `l_rel=3/4`) is so invariant across post-training (`raw_cos > 0.996`) that a Base-fitted 1-pass Gate transfers to Instruct with zero recalibration.

---

## 7. Claim Boundaries & Limitations

1. **Unreplicated `n=1` cells:** Both `Qwen2.5-1.5B early_mid` (`seed=7`) and `Qwen2.5-0.5B late_mid` (`seed=7`) are single-seed runs (`1.5B s42/s101` canceled on 2027-01-01). Only `Qwen2.5-0.5B early_mid` has multi-seed replication (`n=3`).
2. **Model family & scale scope:** Tested only on same-lineage `Qwen2.5-{0.5B, 1.5B}` pairs (identical tokenizer and architecture). Does not test `Llama-3.2` or `>=3B` Base→Instruct pairs, nor cross-family transfer (covered by `exp24`).
3. **Benchmark & adapter scope:** Synthetic `N=360` Wikidata QA snapshot compiled into `r=4` `gate_up_down` MLP cartridges with `min_steps=720`. Results refute replay subtraction for low-rank MLP factual cartridges trained on `FOUR_FRAMES`, not necessarily for full-parameter or prose-document-trained character adapters.
4. **Telemetry note:** `p2a_auroc_in_vs_ood_old` is `None` on `0.5B s7` (predated `predict_from_features` fix); `s42`, `s101`, `0.5B lm s7`, and `1.5B s7` all report exact `p2a`.

---

## 8. Next Steps & Follow-Up Links

- **Operational recommendation:** Keep **`canonical` (`exp22_4f_revkl`, compiled natively on Instruct)** as the default CCBG recipe; do **not** adopt Base→Instruct grafting for drift reduction or wrapper-replay subtraction (`-c Δ_replay`). Base-compiled cartridges + Base-fitted 1-pass Gates remain a viable **compile-once** deployment option for same-lineage `>=1.5B` Instruct models where a small ungated OOD-KL penalty is masked by the 1-pass Gate.
- **Related future tracks in [docs/12_FUTURE_RESEARCH_DIRECTIONS.md](../docs/12_FUTURE_RESEARCH_DIRECTIONS.md):**
  - **Track 7 ([§7 Orthogonal Adapter Composition: Attention-Behavior ⊕ MLP-Fact Grafting](../docs/12_FUTURE_RESEARCH_DIRECTIONS.md#7-orthogonal-adapter-composition-attention-behavior--mlp-fact-grafting-caveling-2-mini-duality)):** Exploiting the `MLP` vs `Attn` separation observed in `G2` (`3.6–4.4×` drift asymmetry) via `exp30` ([exp30_orthogonal_attn_mlp_composition_handover.md](../docs/exp30_orthogonal_attn_mlp_composition_handover.md)).
  - **Track 8 ([§8 Precision-Portable Cartridges: FP16 Cartridge + Gate on Quantized Cores](../docs/12_FUTURE_RESEARCH_DIRECTIONS.md#8-precision-portable-cartridges-fp16-cartridge--gate-on-quantized-cores-gsq-rco)):** Testing whether the strong zero-shot Base Gate portability (`G1`) extends to quantized `W4A16`/`W3A16` Cores via `exp29` ([exp29_precision_portable_quantized_cores_handover.md](../docs/exp29_precision_portable_quantized_cores_handover.md)).
