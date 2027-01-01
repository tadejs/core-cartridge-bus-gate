# Experiment 26: Evaluating LatentPort & LPTune (`arXiv:2609.25053`) for CCBG

**Date:** 2027-01-01  
**Primary evidence:** [`reports/exp26_latentport_lptune_ccbg.json`](exp26_latentport_lptune_ccbg.json) (`107 KB`, `bad_finite=0`, all audits clean)  
**Experiment script:** [`scripts/run_exp26_latentport_lptune_ccbg.py`](../scripts/run_exp26_latentport_lptune_ccbg.py)  
**Source digest:** `/home/tadej/workspace/notes/villani-latentport-lptune-recurrent-state-2609.25053.md`  
**Canonical recipe:** `canonical` (`exp22_4f_revkl`, `gate_up_down`, `rank=4`, `epochs=24`, `lr=2.5e-3`, `kl_weight=3.5`, `ood_kl_weight=0.25` reverse KL, 0 KB index)

---

## Executive Summary & Verdict

Across four targeted experiments on geometry-matched hybrid Gated DeltaNet (GDN) + Full-Attention models (`Qwen/Qwen3.5-0.8B` → `Qwen/Qwen3.5-2B`), **neither `LPTune` nor `S0`-style GDN recurrent-state editing replaces or improves CCBG's MLP cartridges, epistemic gates, or abstention actuators**. One specific mechanism—**`LatentPort` `TDD` cross-model working-memory handoff** (RoPE-unrotated ridge-mapped attention KV + direct GDN state copy)—works cleanly as a working-memory bridge between geometry-matched sibling models, and two **methodology/hygiene lifts** are worth adopting directly.

| Mechanism / Idea Tested | Part | Verdict | Headline Evidence |
|---|---:|---|---|
| **GDN recurrent state $S_\ell$ for epistemic gating** (`s_key`, `g_rel`) | 1 & 1b | **REJECT** | Unconfounded `mlp_u` (`clause_window=True`) dominates at both `p=0` (`0.9983` vs `0.9657`, `FPR@90=0.0000` vs `0.0625`) and `p=128` (`0.9939` OOD / `0.9779` OLD vs `0.8082`; `g_rel pool5=0.7595` vs `0.6731`). No sharp GDN-vs-Full-Attention split on `mlp_u` (`r_eff 32.47` vs `33.31`). |
| **GDN state cartridges for factual storage** (`S0_GDN_All18`, `LPTune_PostPrefill_Fact`) | 2 | **REJECT** | `CCBG_MLP_r4` (`540 KB` fp16) achieves **`0.9792` EM**, `1.0139×` PPL, and `0.5417 / 0.2708` EM under `64 / 256`-tok prefixes. `S0_GDN_All18` (`18,432 KB` fp32) drops to `0.7500` EM (McNemar `p=0.00342`), `102.68×` PPL, and `0.0000` EM at `64/256`-tok. `LPTune_Fact` (`18,576 KB` fp32) drops to `0.7708` EM (`p=0.00635`), `15.10×` PPL, and `0.0000` EM at `64/256`-tok. |
| **`LPTune` post-prefill edit as abstention actuator** | 3 | **REJECT** | Unconditional `LPTune` (`18,576 KB`) collapses (`ood_ab=0.625, uns_ab=0.500, old_ret=0.000, mcq_ret=0.500, ppl=175.77×`), losing to `4.0 KB` `ResVec_Unconditional` (`ood_ab=1.000, uns_ab=0.833, old_ret=0.000, ppl=2.95×`). Gate-triggered `LPTune` ties `ResVec_GateTriggered` (`1.000` everywhere, `1.0` gen tok) at **`4,644×` larger footprint** (`18,576 KB` vs `4.0 KB`). |
| **`LatentPort` working-memory handoff (`0.8B → 2B`, `TDD`)** | 4A | **PARTIAL-LIFT** | Closed-form `TDD` (RoPE-unrotated ridge KV `6.012 MB` fp16 + direct GDN copy) achieves **`2.5288` NLL (`NCR=0.8744`)**, decisively beating `Empty 2B` (`4.1617`, `+1.6330` nats, `p=0.0`) and `TDD_WrongDonor_Shuffle` (`3.9183`, `+1.3895` nats, `p=0.0`), while `0DD` fails (`4.2840`, `NCR=-0.0655`). Does not beat `Source 0.8B` (`2.3855`) or `Native 2B` (`2.2943`). Future lift only if CCBG adopts geometry-matched hybrid GDN-Attention sibling backbones for Bus routing. |
| **Zero-shot direct-copy transfer of learned `S0`/`LPTune` states (`0.8B → 2B`)** | 4B | **REJECT** | **`0.0000` EM** and **`0.0000` OOD abstention** across all 4 transferred arms (`61.6×–8,227.5×` PPL collapse; incoherent multilingual gibberish), vs `exp24` `UniversalHybridSidecar` (`0.38–0.52` zero-shot MCQ, `0.85–0.94` `K=50`-snap EM across unrelated architectures/tokenizers). |
| **Active-clause masking & evaluation hygiene** (`clause_window=True`, paired bootstraps, wrong-donor shuffles, honest failed-gate reporting) | 1b, 4A | **APPLY** | `clause_window=True` rescues `mlp_u` under 128-tok distractors (`0.4193 → 0.9939`, `FPR@90=0.0000`), directly corroborating `exp23c`'s sentence-boundary reset finding. Adopt Villani's `arXiv:2609.25053` experimental hygiene and cite `arXiv:2609.25053` + `arXiv:2604.01168` in `docs/01_literature_and_theory.md`. |

---

## 1. Experimental Setup & Integrity Audit

### Models & Shared Hybrid Geometry
Both models share an identical 24-layer hybrid topology (18 GDN `linear_attention` layers + 6 `full_attention` layers at indices `[3, 7, 11, 15, 19, 23]`):

| Model | `hidden_size` | `intermediate_size` | Layers (GDN / Full) | Attention Heads (Q / KV, `head_dim`) | GDN Heads (K / V, `head_dim`, `conv_k`) |
|---|---:|---:|---|---|---|
| `Qwen/Qwen3.5-0.8B` | `1024` | `3584` | `24` (`18 / 6`) | `8 / 2`, `256` | `16 / 16`, `128 / 128`, `4` |
| `Qwen/Qwen3.5-2B` | `2048` | `6144` | `24` (`18 / 6`) | `8 / 2`, `256` | `16 / 16`, `128 / 128`, `4` |

### Execution Environment
- **Parts 1 & 1b:** Local AMD RX 6800 XT (ROCm `gfx1030`), `float32`, `Qwen/Qwen3.5-0.8B`.
- **Parts 2, 3, 4A, 4B:** Google Colab Tesla T4 (`14,912.7 MiB`), `torch 2.14.1+cu130`, `transformers 5.27.1`, `0.8B` in `float32` (`micro_batch_size=2`, `grad_accum=12` for `S0_GDN_All18`, `grad_accum=8` for `LPTune_PostPrefill_Fact`), `2B` in `float16` (`sdpa`).
- **TRSM acceleration parity:** Exact 2×2 block-doubling nilpotent-product inverse for unit-lower `n ≤ 64` solves: `fast_trsm_parity_max_diff = 3.05e-5` (local ROCm) / `1.81e-5` (Colab CUDA), both `< 5e-3`.
- **GDN kernel:** Pure-PyTorch reference fallback (`causal_conv1d_fn` / `chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule`), numerically exact with slower wall time.

### Integrity & Disjointness Audit
| Check | Result |
|---|---|
| Required JSON sections (`part1`, `part1b_clause_window`, `part2`, `part3`, `part4`) | All present |
| `bad_finite` / recursive NaN or Inf scan | `0` / `0` |
| `nan_grad_skips` (all 8 tracked training entries across Parts 2, 3, 4A) | All `0` |
| `disjoint_audit` (Part 1, `N=48` facts, 24 entities) | `all_clean=True` (`0` train/eval, train/cal, ood_sil/ood_eval overlaps) |
| `disjoint_audit_p2` (Parts 2–3, `N=24` facts, 12 entities) | `all_clean=True` (`0` overlaps) |
| Part 4A file-disjoint split (`docs_file_disjoint_even_odd`) | `shared_files=0` (`10` fit / `10` eval files; `3/596` 8-grams, rate `0.00503`) |
| Part 4A `self_recon_max_diff` (`2B` `fp16`) | `0.023438` (`< 0.05` `fp16` tolerance) |
| Reversibility `restore_diff` (`CCBG_MLP_r4`, `S0_GDN_All18`, `LPTune_Fact`) | `0.0` |

---

## 2. Parts 1 & 1b — GDN Recurrent State vs `mlp_u` for Epistemic Gating

**Question:** Do hybrid Qwen3.5 models exhibit a sharp information-vs-reasoning split across full-attention vs GDN layers, and does the GDN recurrent state $S_\ell$ beat CCBG's standard `mlp_u` tap for `s_key` or `g_rel` epistemic gating?

### GDN vs Full-Attention Layer Geometry on `mlp_u` (Part 1, `wall_sec=999.7s`)
No sharp Villani info-vs-reasoning split appears on `mlp_u`:

| Layer Group | Mean `r_eff` | Mean Anisotropy | Mean `s_key` (in vs OOD) | Mean `g_rel` (`pool5`) |
|---|---:|---:|---:|---:|
| GDN (`18` layers) | `32.47` | `0.7841` | `0.9365` | `0.7053` |
| Full Attention (`6` layers) | `33.31` | `0.7920` | `0.9531` | `0.6986` |

### Best Feature Comparison: `Part 1` (Unmasked) vs `Part 1b` (`clause_window=True`, `wall_sec=354.6s`)
In Part 1, unmasked `mlp_u` scored `0.4193` at `p=128` while `gdn_jl256` scored `0.8082` (`delta_skey_p128_gdn_minus_mlpu = +0.3889`). Part 1b proved this was purely a **distractor-pooling confound** (`kept_clause_window_false = 142/146` tokens vs `kept_clause_window_true = 13/146` tokens: `'Question: What is the director of The Secret of Bacchus'`).

| Tap / Feature | Best Layer | `p=0` `s_key` OOD | `p=0` `s_key` OLD | `p=0` `FPR@90` | `p=0` `g_rel` `pool5` | `p=128` `s_key` OOD | `p=128` `s_key` OLD | `p=128` `FPR@90` | `p=128` `g_rel` `pool5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_u` (Part 1, unmasked) | `L0` (`s_key`) / `L1` (`g_rel`) | **`0.9983`** | **`0.9983`** | **`0.0000`** | **`0.7837`** | `0.4193` | `0.4089` | — | `0.6797` |
| `gdn_jl256` (Part 1) | `L4` (`s_key`) / `L1` (`g_rel`) | `0.9657` | `0.9540` | `0.0625` | `0.7210` | `0.8082` | — | — | `0.6731` |
| `gdn_rms64` (Part 1) | `L6` (`g_rel`) | — | — | — | `0.7127` | — | — | — | — |
| **`mlp_u` (Part 1b, `clause_window=True`)** | **`L0` (`s_key`) / `L1` (`g_rel`)** | **`0.9983`** | **`0.9983`** | **`0.0000`** | — | **`0.9939`** | **`0.9779`** | **`0.0000`** | **`0.7595`** |

At `p=128`, `mlp_u (clause_window=True)` achieves mean max cosines `in=0.5012`, `ood=0.1727`, `old=0.1952` (`L0`).  
**Verdict:** **REJECT** GDN state $S_\ell$ for epistemic gating; **APPLY** `clause_window=True` active-clause masking (reinforces `exp23c`'s sentence-boundary reset).

---

## 3. Part 2 — GDN State Cartridges (`S0` & `LPTune`) vs Canonical `CCBG_MLP_r4`

**Setup:** `Qwen/Qwen3.5-0.8B` (`float32`), `seed=7`, `n_facts_p2=24` (12 entities, 48 eval prompts, 96 OOD, 96 OLD_WORLD, 48 alias). Both GDN arms target all 18 GDN layers for 100 steps (cosine LR schedule); `CCBG_MLP_r4` targets layers `[4, 5, 6, 7, 8]` with the canonical `exp22_4f_revkl` recipe.

| Arm | Params | Footprint | `eval_em` (rf / ef) | `eval_mcq` | `alias_em` | `old_cem` | `old_mcq` | `old_kl` | `prose_ppl` | `ood_rev_kl` | `p_decay` (`0 / 64 / 256`) | McNemar vs CCBG | Wall |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Bare_Core` | `0` | `0 KB` | `0.0000` (`0.000 / 0.000`) | `0.0833` | `0.0000` | `0.2292` | `0.1250` | `0.000` | `1.0000×` | `0.000` | `0.000 / 0.000 / 0.000` | — | — |
| **`CCBG_MLP_r4`** | **`276,480`*** | **`540 KB` fp16** (`1,080 KB` fp32) | **`0.9792`** (`1.000 / 0.958`) | **`0.9792`** | **`0.4375`** | `0.0625` | `0.1458` | `0.941` | **`1.0139×`** | **`0.751`** | **`0.979 / 0.542 / 0.271`** | ref | `1,365.2s` |
| `S0_GDN_All18` | `4,718,592` (`17.1×`) | `18,432 KB` fp32 (`34.1×` vs fp16) | `0.7500` (`0.708 / 0.792`) | `0.7708` | `0.3750` | `0.0000` | `0.1042` | `2.313` | `102.6755×` | `2.602` | `0.750 / 0.000 / 0.000` | `n01=12, n10=1, p=0.00342` | `2,700.6s` |
| `LPTune_PostPrefill_Fact` | `4,755,456` (`17.2×`) | `18,576 KB` fp32 (`34.4×` vs fp16) | `0.7708` (`0.792 / 0.750`) | `0.7708` | `0.4167` | `0.0000` | `0.0833` | `1.630` | `15.0997×` | `3.317` | `0.771 / 0.000 / 0.000` | `n01=11, n10=1, p=0.00635` | `2,248.9s` |

*\*Note on logging quirk:* The JSON field `part2.by_seed.7.CCBG_MLP_r4.n_params` logged `0` because of an attribute-name mismatch in [`run_exp26_latentport_lptune_ccbg.py`](../scripts/run_exp26_latentport_lptune_ccbg.py#L1919-L1927). Exact analytical count for `gate_up_down`, `rank=4`, `5` layers (`[4..8]`), `d=1024`, `m=3584` is `5 × 3 × 4 × (1024 + 3584) = 276,480` params (`540.0 KB` fp16 / `1,080.0 KB` fp32).

**Key observations:**
- Both `S0_GDN_All18` (`ce 5.9117 → 0.0774`, `lr=0.03`) and `LPTune_PostPrefill_Fact` (`ce 6.1278 → 0.1132`, `lr=0.05`) converged smoothly with `0` NaN skips, yet still trail `CCBG_MLP_r4` by **−20.8 to −22.9 pp** on EM (`p ≤ 0.00635`).
- Both GDN arms suffer **complete exponential washout (`0.0000` EM)** under `64`- and `256`-token prefixes, whereas `CCBG_MLP_r4` retains `0.5417` and `0.2708` (weight-based hooks do not decay in recurrent state).
- Both GDN arms severely damage general language modeling (`102.68×` and `15.10×` prose PPL vs `1.0139×`).
- Automated gates: `s0_gate_pass = False`, `lptune_fact_gate_pass = False`.

**Verdict:** **REJECT** GDN state edits for factual storage.

---

## 4. Part 3 — `LPTune` Post-Prefill Edit as Epistemic Abstention Actuator

**Setup:** `Qwen/Qwen3.5-0.8B` (`float32`), `seed=7`, `80` optimization steps comparing the `18,576 KB` `LPTune` GDN state edit against a minimal `4.0 KB` residual-stream steering vector (`ResVec`, `1,024` params) in both unconditional and gate-triggered modes.

| Arm | Params / Footprint | `ood_abstain` | `uns_abstain` | `old_cem` | `old_ret` | `old_mcq_ret` | `old_kl` | `prose_ppl` | `ood_tok_mean` | `ce` (`start → end`) | Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `Bare_Core` | `0` / `0 KB` | `0.0000` | `0.0000` | `0.2292` | `1.0000` | `1.0000` | `0.000` | `1.0000×` | `18.29` | — | — |
| `LPTune_Unconditional` | `4,755,456` / `18,576 KB` | `0.6250` | `0.5000` | `0.0000` | `0.0000` | `0.5000` | `2.664` | `175.7709×` | `2.25` | `4.7550 → 0.0063` | `492.6s` |
| `ResVec_Unconditional` | `1,024` / **`4.0 KB`** | **`1.0000`** | **`0.8333`** | `0.0000` | `0.0000` | **`0.8333`** | `2.395` | **`2.9460×`** | **`1.00`** | `4.7550 → 0.0616` | `742.6s` |
| `LPTune_GateTriggered` | `4,755,456` / `18,576 KB` | `1.0000` | `1.0000` | `0.2292` | `1.0000` | `1.0000` | `0.000` | `1.0000×` | `1.00` | `4.7550 → 0.0000` | `182.6s` |
| `ResVec_GateTriggered` | `1,024` / **`4.0 KB`** | **`1.0000`** | **`1.0000`** | **`0.2292`** | **`1.0000`** | **`1.0000`** | **`0.000`** | **`1.0000×`** | **`1.00`** | `4.7550 → 0.0004` | `425.5s` |

Sample `old_world` generations under `LPTune_Unconditional` confirm severe structural collapse (e.g., `".\n\n.\n\n.\n\n.\n\n.\n\n.\n\n.\n\n. The. The. The."`, `"Unknown\n\n...\n. The,\n\n. The,"`).  
Automated gates: `unconditional_replaces_gate_pass = False`, `gate_triggered_beats_resvec_pass = False`.

**Verdict:** **REJECT** `LPTune` as an abstention actuator; a `4.0 KB` residual vector dominates unconditionally and ties perfectly when gate-triggered at **`4,644×` smaller footprint**.

---

## 5. Part 4 — Cross-Model Transfer (`Qwen3.5-0.8B → Qwen3.5-2B`)

### Part 4A: `LatentPort` Working-Memory Handoff (`prefix=256`, `cont=32`, `n_fit=24`, `n_eval=24`)
Closed-form RoPE-unrotated ridge KV translation (`lam=0.01`, `3,151,872` params = `6.012 MB` fp16, `18.4s` fit) reduced K/V MSE cleanly:
- `k_mse`: `2.7889 → 0.2692` (`10.4×` reduction)
- `v_mse`: `0.8187 → 0.1671` (`4.9×` reduction)

| Condition | Eval NLL | NCR vs Empty→Native | Key Paired-Doc Bootstrap Diff (`95% CI`, two-sided `p`) |
|---|---:|---:|---|
| `Native 2B` (ceiling) | `2.2943` | `1.0000` | — |
| `Source 0.8B` | `2.3855` | — | — |
| `Empty 2B` (floor) | `4.1617` | `0.0000` | — |
| `0DD` (direct GDN only, fresh KV) | `4.2840` | `-0.0655` | vs `Empty 2B`: `-0.1222 [-0.4200, +0.1538], p=0.395` |
| **`TDD` (Ridge KV + direct GDN)** | **`2.5288`** | **`0.8744`** | vs `Empty 2B`: **`+1.6330 [+1.3004, +2.0408], p=0.0`**; vs `Shuffle`: **`+1.3895 [+1.0208, +1.7931], p=0.0`** |
| `TDD_WrongDonor_Shuffle` (control) | `3.9183` | — | — |
| `TDD + Rank-4 Corrector` (`256 KB`, layers `[18,20,21,22]`) | `2.8184` | `0.7193` | vs `Source 0.8B`: `-0.4329 [-0.5522, -0.3203], p=0.0`; vs `0DD`: `+1.4656 [+1.0557, +2.0781], p=0.0` |

**Corrector divergence note:** On only `n_fit=24` docs (`fp16` target), the 96-step rank-4 KL corrector (`wall_sec=79.6s`, `nan_grad_skips=0`) diverged from `kl_start=0.2052` to `kl_end=2.3448`, degrading `TDD` from `2.5288` (`NCR=0.8744`) to `2.8184` (`NCR=0.7193`). The pure closed-form `TDD` result (`NCR=0.8744`) is the valid handoff measurement and mirrors Villani's core finding that **document-specific persistent state transfers without target prefix replay** (`handoff_beats_empty_and_shuffle=True`, `handoff_beats_source_08b=False`).

**Verdict:** **PARTIAL-LIFT** — relevant strictly as a future working-memory handoff bridge if CCBG runs geometry-matched hybrid GDN-Attention sibling backbones inside a multi-model Bus.

### Part 4B: Zero-Shot Direct-Copy Transfer of Learned `S0`/`LPTune` States (`0.8B → 2B`)

| Transferred State | `eval_em` / `ood_ab` | `eval_mcq` / `old_ret` | `prose_ppl_ratio` | Random-Control `ppl` |
|---|---:|---:|---:|---:|
| `bare_2b_fact` | `0.0000` | `0.0833` | `1.0000×` | — |
| `s0_all18_direct_copy` | `0.0000` | `0.0417` | `340.5235×` | `14,997.6800×` |
| `lptune_fact_direct_copy` | `0.0000` | `0.0417` | `61.6107×` | `14,460.6302×` |
| `p3_lptune_unconditional_direct_copy` | `0.0000` | `0.0000` | `8,227.4829×` | `14,495.9409×` |
| `p3_lptune_gatetriggered_direct_copy` | `0.0000` | `1.0000` *(untouched on `old_world`, `old_kl=0.0`)* | `1.0000×` | `1.0000×` |

Sample `p3_lptune_unconditional_direct_copy` OOD output: `'时光(^ $-- versus,oid- despleg您要 default. * * * and the, *. * *'`. `p3_lptune_gatetriggered_direct_copy` emitted single garbage tokens (`'但只要'`, `'ég'`, `'َه'`) instead of abstaining.

**Verdict:** **REJECT** direct-copy transfer of task-learned GDN states across models. CCBG's `exp24` `UniversalHybridSidecar` remains strictly superior for cross-model and cross-tokenizer adapter transfer (`0.38–0.52` zero-shot MCQ, `0.85–0.94` `K=50`-snap EM).

---

## 6. Caveats & Recommendations

1. **Single seed (`s=7`) for Parts 2–3:** Not escalated to `s=42` because every decision gate is separated by massive margins (`≥ 0.20` EM, `15×–175×` PPL, `4,644×` memory). Part 4A already uses `n_eval=24` paired-document bootstraps (`p=0.0`).
2. **Hardware/dtype split:** Parts 1 & 1b ran locally on ROCm `gfx1030` (`float32`); Parts 2–4 ran on Colab Tesla T4 (`0.8B` `float32`, `2B` `float16`). Both platforms verified `fast_trsm_parity_max_diff ≤ 3.05e-5` and `self_recon_max_diff = 0.023438`.
3. **Scale & scope:** Evaluated on `Qwen3.5-0.8B → 2B` with `N=24` Wikidata facts in Part 2 and `256`-token prefixes in Part 4A (smaller than Villani's `4B → 9B` at `4K` prefixes and `35B` `LPTune` reasoning-length compression). Our test specifically evaluates whether Villani's mechanisms apply to **CCBG's factual storage, epistemic gating, abstention actuation, and cartridge transfer**—not whether `LPTune` saves CoT thinking tokens on `Qwen4-35B-A3B`.
4. **Actionable follow-ups:**
   - Do **not** adopt `S0` or `LPTune` state edits for CCBG cartridges or abstention actuators.
   - Retain **`clause_window=True`** active-clause masking (aligns directly with `exp23c`'s sentence-boundary window reset).
   - If CCBG expands to multi-model hybrid GDN-Attention sibling backbones, revisit `TDD` ridge-KV + direct-GDN handoff (with a larger `n_fit ≥ 128` dataset if training a rank-4 corrector).
   - Add **`LatentPort` (`arXiv:2609.25053`)** and **`S0 Tuning` (`arXiv:2604.01168`)** as related work in `docs/01_literature_and_theory.md` (and note Villani's experimental hygiene—paired bootstraps, wrong-donor shuffles, honest failed-gate reporting).
