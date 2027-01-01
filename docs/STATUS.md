# CCBG status (handoff file)

Start every new conversation with `python3 -m ccbg status`. Update the MANUAL block at the end of each milestone;
regenerate the AUTO block with `python3 -m ccbg status --write`.

<!-- MANUAL:START -->
## Current claims
<!-- One line each, labeled live / provisional / superseded / refuted, with exact evidence file path. -->
- **live** — Gating closes the ungated `Old Ret` drop on `OLD_WORLD_POPULAR` (`N=24`/96 prompts): `Llama-3.2-1B` rises from `0.311–0.622` → `0.978–1.022` (`72.9–99.0%` abstain); `Qwen2.5-1.5B early_mid` holds `1.000–1.368` (`81.2–94.8%` abstain); `late_mid` egress fails on Qwen (`au_1s=0.538–0.582`) (`reports/exp17c_summary.md`).
- **live** — On `N=360` Wikidata (`exp17c`), CCBG `early_mid r=4` beats working MEMIT v2 (`cov_source=l_cal_only` caveat) on `Qwen2.5-1.5B` (`0.849` vs `0.331` EM, +51.8 pp) and `hybrid_bm25_entity` RAG on `Qwen2.5-1.5B` (`0.849` vs `0.624`) and `Qwen2.5-0.5B` (`0.860` vs `0.100`) (`reports/exp17c_summary.md`).
- **live** — `exp16` decoupled provenance Gate (`Axis-1 × Axis-2`) rescues `LoRA_all_KL`, `LoRA_L2_refusal` (native `OOD_SYNTH=0.000` → gated `1.000`), `MEMIT`, and `AlphaEdit` to `1.000` `OOD_SYNTH` and `0.972` `OLD_WORLD` abstention; `LoRA_all_KL + Gate` matches/beats `CCBG_full` on `IN_GR`/`ECE`/`PPLx`, while CCBG keeps a `4.3–5.5×` smaller footprint than LoRA (`47–102×` vs MEMIT/AlphaEdit) (`docs/14_lab_report_08_decoupled_baselines.md`).
- **live** — `exp21` Phase 1 (5/5 models, zero training): raw late `s_key` (`ent_mean/all_tok`) drops to `0.533–0.739` AUROC largely due to wrapper-sink collision; `content_mask + ABTT-3` rescues late `s_key` to `0.906–0.985`, while Qwen2.5-0.5B/1.5B/3B & SmolLM2-1.7B still suffer ~2× late effective-rank (`r_eff`) collapse (`Llama-3.2-1B` is `FIXED_SUFFICIENT`) (`reports/exp21_phase1_atlas_summary.md`).
- **live** — `exp21` Phases 1–3 (`decoupled_causal_tap_depths`): Phase 1 (5/5 models), Phase 2 (4/5 models; `Qwen2.5-1.5B` & `Qwen2.5-3B deep_late_s7` excluded on ROCm `gfx1030` `fp16`), Phase 3 (2/2 models). `CAL-Select-k1`/`JointTapGate-k1` hit live KV-cache parity `1.000` (`causal_u=0.0`, `restore=0.0`) and gain `+0.0645` (`Llama-1B`) to `+0.1899` (`SmolLM2-1.7B` `Joint-k1`) / `+0.1891` (`Qwen-3B`) at `late_mid_s7` `jl64_fp16`; `Qwen-1.5B` Track 3A `K=3` hits `Top-1=0.989`, `Routed EM=0.833`, `Bleed=0.000` (`docs/15_lab_report_09_decoupled_causal_tap_depths.md`, `reports/exp21_handoff.md`).
- **live** — `exp22` 4-frame + reverse-KL OOD silence (`w=0.0, kl=0.25`, 0 KB index): on `Qwen2.5-0.5B` (`s7`), `eval_em=0.9861`, `alias_em=0.2944`, `auroc_p2a_in_vs_ood_plus_old=0.8946` (1-pass) / `0.9360` (2-pass) vs vanilla `0.6155` / `0.6736`; on `Qwen2.5-1.5B` (`s7`), `eval_em=0.9833`, `alias_em=0.2964`, `auroc_p2a_in_vs_ood_plus_old=0.9613` (1-pass) / `0.9765` (2-pass) vs vanilla `0.6352` / `0.7693` (`reports/exp22_4frame_qwen05b.json`, `reports/exp22_4frame_qwen15b.json`).
- **live** — `exp22` 4-frame sharding (`Qwen2.5-0.5B`, `r=2, s7`): `w=0.0, kl=0.25` keeps `oracle_em_ood_silence=0.8944` (`S1_disjoint_schema`) / `0.8583` (`S2_same_schema`) vs vanilla `0.9944`, while `w=0.15, kl=0.25` drops to `0.5486` / `0.5028` (`reports/exp22_4frame_sharding.json`).
- **live** — `exp18` v2 (`Qwen2.5-0.5B`, `gate_up_down`, 1-pass `g_rel_pre × q_key` + pos-0 sink fix `c6bebb5`): on CounterFact `N=500`, `key_eval_auroc_ood=0.9852` (rescued from `0.5000`), `delta_kl_prose=0.000367` (48× drop vs v1), `ppl_gated=1.0317`, `nb_gated=0.6667`, `abstain_ood_cf=0.8125` (beats `LoRA_all_KL=0.7708`, `RAG_BM25=0.7500`, `AlphaEdit=0.6250`); on MQuAKE-CF, `ccbg_decomposer_bus` reaches `e2e=0.12`, `2-hop=0.24` (ties BM25), `all_hops=0.15` (beats BM25 `0.12`), `ood_ab=1.00`, `3-hop=0.00` (`reports/exp18_handoff.md`, `reports/exp18_counterfact_qwen25_05b.json`, `reports/exp18_mquake_qwen25_05b.json`).
- **provisional** — `exp23` streaming pilot (`Qwen2.5-0.5B`, `float32`, `seed=7`, all 14 arms `A0`–`A13`, GCP CPU `late_mid` cross-checked): **V1 PASS** (`slda_k32` `91.5 KB` / `k64` `148.9 KB` match `1.64 MB` full S-LDA identically at `pool5_auroc=0.9976`, `0.0000` FPR@90, `7.8×` lower `prose_fpr` than linear); **V2 FAIL for `0 KB`, PASS for `5.76 KB` `simhash_1layer_256bit`** (all 4 key-backed arms pass Fluency with `prose_fpr=0.0000`, `dKL=0.00004`, `ood_auroc=0.9988–0.9989`, `stream_mixed_ood_dKL=0.023–0.046` vs `0 KB` `0.286–0.431` and `prose_fpr=0.026–0.064`) (`reports/exp23_streaming_qwen05b.json`, `reports/exp23_handoff.md`).
- **provisional** — `exp23b` streaming confound-fix follow-up (`Qwen2.5-0.5B`, `float32`, `seed=7`, all 7 arms `B0`–`B6`, 8 frames QA+prose-cloze, `gate_active_last_k=3`, `binary_gate=True`, `slda_k32@l3` + `sh256@l1`, all hard invariants pass, `C3b` `nan_grad_skips=1/1440`): **V3 SETTLED → `late_mid` (`[15..19]`) with decoupled early tap dominates `early_mid`** (`2s_j_1t=0.354/0.333` vs `0.104/0.167`, `mx_st1=1.000/1.000` vs `0.667/0.750`, `mx_ood_dKL=0.0242/0.0278` vs `0.3734/0.4251`, `~15×` lower; `B6` `revkl` beats `B5` `van` on `eval_em=0.483` vs `0.275` & `2s_j_em=0.229` vs `0.208`); **V4 PARTIAL / FORMAL FAIL** (`v4_pass=False`: Fluency `1.000`, `0.000` OOD leak, `f1=0.896`, `mx_st1=1.000`, `+45.5 bits`, but `2s_j_1t=0.354 < 0.70`, `eval_em=0.483 < 0.90`); forensic interventions isolate rigid `k=3` `'.\n'`-vs-`'?\n'` punctuation overfitting (`?→.` jumps `rel_first` `0.00–0.15 → 0.70–1.00`), `last_3→last_4` window cliff (`C4b` `0.525→0.075`), and 1-sentence training prefix shift/Core bleed (`c2_alone=0.958/0.896 → neutral_pfx=0.771/0.667 → c2_only_k3=0.479/0.396`) (`reports/exp23b_streaming_qwen05b.json`, `reports/exp23b_handoff.md`).
- **provisional** — `exp23c` `late_mid` V4 decision gate (`Qwen2.5-0.5B`, `float32`, `seed=7`, 5 arms `C0`–`C4`, 12 augmented frames, `k ∈ {1,2,3,5,8}`, `slda_k32@l3` + `sh256@l1`, binary gate, `nan_grad_skips=0/2160`, all hard invariants pass): all 3 `exp23b` bugs eliminated on **`C1_lm_revkl_aug_r4`** (`r=4`, `770.0 KB` total): `eval_em=0.9139` (`C2=0.9153, C3=0.9139`), `alias_em=0.3165`, `2s_j_1t=0.9375` (`f1=0.9375, f2=1.0000`, `+50.78 bits`), `2s_j_em=0.6875`, `mx_acc=0.9792` (`mx_st1=1.0000, mx_ood1=0.9583`), `order_gap=0.0417`, Fluency `ppl_x=1.0000`/`fpr=0.0000`, `old_dKL=0.00004`, `leak=0.0000/0.0000`; `r=8` (`C3`) gives zero accuracy gain and `+68%` spillover KL (`0.1689` vs `0.1004`). **V4 MECHANISTICALLY VALIDATED (no Bus escalation):** raw `v4_pass=False` triggered solely by `mx_ood_dKL=0.1004 > 0.05`, causally proved **92.6% gate-window clause-boundary spillover** (`ood_first=0.00000`, `stored_first` `gamma==1` leaks into C2 offsets `[0..6]` in `22/24` passages; clamping `γ=0` at C2 boundary drops `C1c` `mx_ood_dKL` `0.09930 → 0.00735`, `13.5×`, clean 6/6 PASS) (`reports/exp23c_streaming_qwen05b.json`, `reports/exp23c_handoff.md`).
- **live** — `exp24` v2.1 cross-model & cross-tokenizer transfer (`UniversalHybridSidecar`, `mask_pos0=True`, `0%` attention modified, `restore_diff == 0.0`, `nan_grad_skips == 0` across all `9/9` runs / `4` pairs): Stage 2A zero-shot gate achieves `pool5_auroc=0.9247–0.9622`, `in_pass=0.9926–1.0000`, `prose_block=1.0000`; Stage 2B zero-shot payload achieves `MCQ=0.3792–0.5202` (`+5.44–8.52 bits`, `p<1e-6`, `PPLx_g=1.0003–1.0153`); Stage 2C `K=50` `W_down`-only snap reaches `0.9162` EM (`0.5B→1.5B`, `12.1×` wall), `0.8514` (`0.5B→3B`, `fp16/sdpa`, `11.5×` wall), `0.9362` (`1.5B→Llama-1B`, `11.2×` wall), and `0.8548` (`1.5B→SmolLM2-1.7B`, `11.6×` wall; `s7=0.8625, s42=0.8472`), beating matched scratch by `+0.6375–0.7729` EM (`p=0.0`) (`docs/16_lab_report_10_cross_model_transfer.md`, `reports/figures/exp24_cross_model_transfer.png`).
- **provisional** — `exp25` transfer validation (`microsoft/Aion-1.0-Instruct-2.3B`, hybrid 21 sliding / 7 full, single seed `s7`, 2-frame `exp21` parity, Carbon-audited + pure CPU `fp32` rescored): **H1 PASS** (`bad_finite=0`; key geometry flat `p>=0.417`; nominal `dz_tmpl` `p=0.0431` downgraded non-significant after BH-FDR/Holm `p=0.517` & quadratic `p=0.1088`); **H2 PARTIAL/MIXED** (`CAL-k2` & `DynRtr-k4` beat ALL `k=1` incl. `Coupled=0.9556` in `5/9` cells, `4/6` on `dedup`/`sign_1bit`; `Joint-k2=0/9`); **H3 BORDERLINE** (literal `DynRtr-k4`+`Joint-k2 >= 0.90` on `jl64_fp16`: `1/2` orig `fp16` w/ `Joint-k2=0.8998`, `2/2` pure `fp32` rescore w/ `DynRtr=0.9375, Joint-k2=0.9009`; exploratory `CAL-k1=0.9444`); **H4 PASS** (`bad_finite=0` on `fp32` audit/rescore, `causal_u=0.0`, `restore=0.0`, `48` clean pairs, live KV parity `1.000`; stratified `fp32`: `PPLx=0.99755–1.00714`, `IN_72=0.514/0.722/0.833`, `AL_24=0.125/0.208/0.250`, `OldRet_qs=0.615/0.154/0.231`; `-0.025` recall gate flips `DECOUPLED_WIN` → `MIXED_TRADEOFF`/`TRAINABLE_GAP`). **Conclusions:** zero-tuning profiling transfers to hybrid QK-Norm models with flat full-vs-sliding geometry; `CAL-Select-k1` (`0.9444`, `42.5 KB`) is the best `jl64` late-band default (`DynRtr-k4` for cross-band/`sign_1bit` floor, `Coupled-Best` on `dedup_fp16`); fix `fit_joint_tap_gate_rel`, `_cal_taus` Pool5 FPR, and `gfx1030` `fp16` `generate()` eval before production (`docs/17_lab_report_10_exp25_transfer_validation.md`, `reports/exp25/exp25_phase2_fp32_rescore.json`, `reports/exp25/fp32_cartridge_health_audit.json`, `reports/figures/exp25_aion_2p3b_transfer.png`).
- **live** — `exp28` matched-norm orthogonal causal controls & prose common-mode carrier audit (`Qwen2.5-0.5B`, `Llama-3.2-1B`, `SmolLM2-1.7B`; `float32`, $M=16$ orthogonal controls, $N=12$/pool, `restore_diff == 0.0`, `max_orth_err <= 3e-8`): 8-D DAS clears `>=2×` decisively (`100.5–305.6×` interchange, `IIAcc=1.000`; `27.2–688.4×` knockout, Wilcoxon `p=2.44e-4`); `PreBandIngressGate` (`AUROC=1.000`) honestly separates unmounted readout-tap behavior (`0.50–2.66×`, perm `p>=0.235` ns) from live mounted-gated causal control (`81.6–657.7×`, `p=2.44e-4`); `ClauseAbstentionSteerer` clears `3.18–7.52×`; canonical mounted `gate_up_down` cartridges reach `12.6–75.4×` on `IN_DB` (`+9.58..+12.62` nats log-prob lift) while actively nullspace-silencing `OLD_WORLD` (`0.02–0.21×`, `5–62×` quieter than matched-norm random writes), with `0/3` prose common-mode machinery carriers (`max PC1 <= 4.24%`); synced into `paper/main.tex`, `paper/appendix.tex`, `paper/references.bib` (`34` entries, `33/33` arXiv/Crossref OK), `paper/data/paper_metrics_snapshot.json`, and `paper/ccbg_paper.pdf` (`reports/exp28_orthogonal_causal_controls.json`).
- **live** — `exp27` Base→Instruct grafting & wrapper-replay subtraction (**CLOSED**, `5/7` runs complete; `1.5B s42/s101` canceled 2027-01-01 to free GPU compute; `float32`, `bad_finite=0`, `restore_diff==0.0`, `nan_grad_skips==0`, `C0/C1=0.0000`): **H1a PASS** (`early_mid` zero-shot Base→Instruct EM `0.935±0.008` on `0.5B` `n=3`, `0.9861` on `1.5B` `n=1` unreplicated; `0.8139` `BORDERLINE` on `0.5B late_mid` `n=1`), **G1 PASS** (zero-shot Base 1-pass Gate matches Instruct Gate: `pool5=0.9964–0.9993`, `ood_key=0.9976–0.9987`, `prose_blk=1.0000`), **H1b REFUTED** (no KL drift reduction; `A4` `revkl` graft is strictly worse on `ood_dkl`/`old_dkl` in `5/5` runs, `p<=0.026`; `1.5B` `H1b_van` literal pass was `old_em`/`l_pplx` tie while KL worsened), **H2 REFUTED** (`cos(Δ_fact, Δ_replay)≈0.036–0.049` grows Frobenius norm `+25%` and collapses EM at `c>=0.50`; `A8` output-branch matches `A6`; `1.5B` `A6 c=0.25` `-12.1%` `ood_dkl` for `-3.05pp` EM is dominated by `canonical` `A2` `-87.2%` for `-2.50pp`); `1.5B` Base↔Instruct MLP drift is `6.24×` smaller than `0.5B` (`0.0125` vs `0.0780`, `3.6–4.4×` MLP > Attn) (`reports/exp27_base_instruct_grafting_report.md`, `reports/exp27_graft_summary.json`).
- **provisional** — `exp26` `LatentPort`/`LPTune` (`arXiv:2609.25053`) evaluation on `Qwen3.5-0.8B→2B` (Parts 1–1b ROCm `fp32`, Parts 2–4 Colab T4 `fp32`/`fp16`, `s=7`, `bad_finite=0`, all audits clean): **REJECT** GDN $S_\ell$ gating (`mlp_u` `clause_window=True`: `p0=0.9983`, `p128=0.9939/0.9779`, `FPR@90=0.0000` vs GDN `0.9657/0.8082`), **REJECT** GDN fact cartridges (`CCBG_MLP_r4` `540 KB` fp16: `0.9792` EM, `1.0139×` PPL, `p256=0.2708` vs `S0` `0.7500`, `102.68×`, `0.0000` & `LPTune` `0.7708`, `15.10×`, `0.0000`; McNemar `p<=0.00635`), **REJECT** `LPTune` abstention actuator (`18,576 KB` vs `4.0 KB` `ResVec`: unconditional `ood_ab=0.625/175.77×` vs `1.000/2.95×`; gate-triggered tie at `4,644×` footprint), **REJECT** zero-shot direct-copy transfer (`0.0000` EM/`ood_ab`, `61.6–8,227.5×` PPL), **PARTIAL-LIFT** `TDD` cross-model working-memory handoff (`2.5288` NLL, `NCR=0.8744`, beats `Empty` `4.1617` & `Shuffle` `3.9183` `p=0.0`; rank-4 corrector diverged on `n_fit=24`), **APPLY** `clause_window=True` masking (`p128` `0.4193→0.9939`) & `arXiv:2609.25053` eval hygiene/citations (`reports/exp26_latentport_lptune_ccbg_report.md`, `reports/exp26_latentport_lptune_ccbg.json`).
- **superseded** — `gate_up_down_v1` and `exp07_v2` recipes are superseded as defaults by `canonical` (= `exp22_4f_revkl`, `ccbg/recipes.py`).
- **refuted** — Fine-9 MLP-only "Library" modularity: 3-seed Random Matched Filter matches `A^act` at `0.954–0.957` (`docs/07_lab_report_05_circuit_library_and_atlas.md`).

## Open threads / in-flight experiments
- `exp/exp22-ood-silence` is **merged into `main`** (0.5B, 1.5B, and sharding 4-frame reports landed).
- `decoupled_causal_tap_depths` (`exp21` Phases 1–3) is **complete and merged into `main`** (Phase 1: 5/5, Phase 2: 4/5, Phase 3: 2/2; two ROCm `gfx1030` `fp16` exclusions & Track 3B `cal_pos_prompts_for_tau` follow-up documented in `docs/15_lab_report_09_decoupled_causal_tap_depths.md`).
- exp20 capacity ceiling: merged into `main` (`db88414`; 3 Colab L4 reports, `N=3k` `1.000` / `N=16k` `0.917` on `0.5B`); dense-vs-sharded follow-up handed off in `docs/exp31_capacity_ceiling_sharded_scale_handover.md`.
- `exp18` CounterFact/MQuAKE: `Qwen2.5-0.5B` v2 (`gate_up_down` + 1-pass `g_rel_pre × q_key` + pos-0 sink fix) is **complete** and handed off in `reports/exp18_handoff.md`; `Llama-3.2-1B` and `SmolLM2-1.7B` JSONs landed locally.
- `exp23` / `exp23b` / `exp23c` Streaming Multi-Fact Convergence Suite: `exp23` (`A0`–`A13`, `reports/exp23_handoff.md`) settled V1 (`slda_k32`/`k64`) & V2 (`simhash_1layer_256bit`); `exp23b` (`B0`–`B6`, `reports/exp23b_handoff.md`) settled V3 (`late_mid` + decoupled `l_rel=3`); `exp23c` (`C0`–`C4`, `reports/exp23c_streaming_qwen05b.json`, `reports/exp23c_handoff.md`) is **complete** and mechanistically validates V4 on **`C1_lm_revkl_aug_r4`** (`eval_em=0.9139`, `2s_j_1t=0.9375`, `order_gap=0.0417`, `0.0000` leak/FPR), with raw `mx_ood_dKL=0.1004` causally isolated to clause-boundary window spillover (`clamp_c2_gamma0` drops it `13.5×` to `0.00735`, clean 6/6 PASS).
- paper: branch `paper/ccbg-v3-paper` (unmerged).

## Next decisions
- `canonical` recipe = `exp22_4f_revkl` (`w=0.0, kl=0.25, r=4, 24 ep / min 450 steps, 4 frames`, `ccbg/recipes.py`).
- Implement strictly causal sentence-boundary window reset (resetting `StreamingKeyBank` & `PreBandIngressGate` windows after `.`, `?`, `!`, `\n`, plus optional `L_latch=3–4` value-emission latch) and verify on cached `C1c` (`<2 min`, zero retraining) to flip raw `v4_pass=True` (`mx_ood_dKL ≈ 0.007 <= 0.05`), then run 3-model × 3-seed confirmation (`Qwen2.5-0.5B`, `Qwen2.5-1.5B`, `Llama-3.2-1B`; `reports/exp23c_handoff.md`).
- Follow up `exp21` open engineering items (Track 3B `cal_pos_prompts_for_tau` fix, non-`gfx1030` reruns of `Qwen2.5-1.5B` Phase 2 / `Qwen2.5-3B` `deep_late_s7`) separately from core `exp25` (`docs/15_lab_report_09_decoupled_causal_tap_depths.md`, `reports/exp21_handoff.md`).

## Handoff notes (newest first, keep <= 10 lines)
- 2027-01-01: Closed `exp27` Base→Instruct grafting & wrapper-replay subtraction (`5/7` runs complete; canceled `1.5B s42/s101` to free compute; all audits clean): H1a zero-shot transfer PASS (`0.935±0.008` `0.5B` `n=3`, `0.9861` `1.5B` `n=1`) & G1 zero-shot Base Gate PASS (`pool5=0.996–0.999`, `prose_blk=1.000`); H1b reality-drift reduction & H2 replay subtraction REFUTED (`cos≈0.04` grows norm & collapses EM; `canonical` native `A2` dominates); wrote `reports/exp27_base_instruct_grafting_report.md`.
- 2027-01-01: Completed `exp26` (`LatentPort`/`LPTune` `arXiv:2609.25053` on `Qwen3.5-0.8B→2B`, Parts 1–4 complete, `bad_finite=0`, Colab T4 torn down): REJECT GDN gating (`mlp_u` `cw` `0.9983/0.9939`), GDN fact cartridges (`CCBG_MLP_r4` `0.9792` vs `S0` `0.7500` / `LPTune` `0.7708`, `p<=0.00635`), `LPTune` actuator (`4,644×` larger than `4.0 KB` `ResVec`), & direct-copy transfer (`0.0000`); PARTIAL-LIFT `TDD` handoff (`NCR=0.8744`, `p=0.0` vs empty/shuffle); APPLY `clause_window=True` & eval hygiene (`reports/exp26_latentport_lptune_ccbg_report.md`).
- 2027-01-01: Completed `exp23c` (`C0`–`C4`, `Qwen2.5-0.5B`, `float32`, `seed=7`, `nan_grad_skips=0`) and causal forensic handoff (`reports/exp23c_handoff.md`): all 3 `exp23b` bugs fixed (`C1`: `eval_em=0.9139`, `2s_j_1t=0.9375`, `order_gap=0.0417`, `0.0000` leak/FPR); raw `mx_ood_dKL=0.1004` proved 92.6% clause-boundary gate-window spillover (`clamp_c2_gamma0` → `0.00735`, clean 6/6 PASS); locked `C1_lm_revkl_aug_r4` (`r=4`, `770 KB`).
- 2027-01-01: Drafted new GCST research program & PhD-scale roadmap (`docs/18_gauge_covariant_causal_susceptibility_research_program.md`) synthesizing `exp21`/`exp24`/`exp25`/`exp28` into Gauge-Covariant Causal Susceptibility Theory (4 pillars, 5-step dimensionless transfer protocol, Phase 0 falsification sprint `Exp-G0a`–`G0e`, WP1–WP5).
- 2026-12-31: Completed forensic analysis of `exp23b` (`B0`–`B6`, `Qwen2.5-0.5B`, `float32`, `seed=7`): V3 settled (`late_mid` + decoupled `l_rel=3` dominates `early_mid`, `15×` lower `mx_ood_dKL`), V4 partial/fail (`2s_j_1t=0.354`, `eval_em=0.483`) causally diagnosed via interventions on cached `C1b`–`C4b` (`?\n` punctuation cliff, `last_3→last_4` window cliff, `-50 pp` 1-sentence prefix/Core bleed); wrote `reports/exp23b_handoff.md` with `exp23c` gate.
- 2026-12-31: Closed 2025–2026 Related Work gap (+11 verified citations in `paper/references.bib`, 5-column Table 1 contrasting DeepSeek Engram / Apple Hierarchical Memories / Meta Memory Layers / Belief Grafting / single-pass TC0 limits) and implemented + ran 3-model matched-norm orthogonal causal controls (`ccbg/causal_controls.py`, `scripts/run_exp28_orthogonal_causal_controls.py`, `tests/test_causal_controls.py`, `reports/exp28_orthogonal_causal_controls.json`), syncing `paper/appendix.tex`, `paper/build_snapshot.py`, `paper/render_pdf.py`, and `paper/ccbg_paper.pdf`.
- 2026-12-31: Cleaned up superseded `exp24` exploratory JSONs/caches and 5 orphaned pre-v2 diag/GCP scripts; wrote self-contained handovers for Track 5 v3+Lego (`docs/exp28_*`), Track 8 quantized cores (`docs/exp29_*`), Track 7 orthogonal Attn⊕MLP (`docs/exp30_*`), and Track 3 capacity/sharding (`docs/exp31_*`).
- 2026-12-31: Executed full Carbon red-team fix path on `exp25`: fixed `DynamicDepthRouterMargin` routed `CAL_THRESH` + 5-method `n_boot=10,000` CIs (`17/17` tests), ran stratified CPU `fp32` audit (`n=72` IN, `n=24` Alias, `n=24` `OldRet_qs`) + pure-`fp32` Phase 2 rescore (`bad_finite=0`), fixed Panel B/C/D, updated `docs/17_lab_report_10_exp25_transfer_validation.md`, `docs/12_FUTURE_RESEARCH_DIRECTIONS.md`, `docs/16_exp25_profiling_and_transfer_handover.md`, and `AGENTS.md`.
- 2026-12-31: Completed `exp24` v2.1 cross-model & cross-tokenizer transfer sweep (`9/9` runs across `4` pairs, `0` failures, `0` NaN skips, `restore_diff==0.0`, `sdpa` fix for `Qwen2.5-3B` `float16`); generated `reports/figures/exp24_cross_model_transfer.png` and `docs/16_lab_report_10_cross_model_transfer.md`.
- 2026-12-30: Completed `exp23` `Qwen2.5-0.5B` `float32` pilot (all 14 arms, `nan_grad_skips=0`, GCP `late_mid` cross-check matched, GCP `early_mid` hit TTL after `A5`); updated `reports/exp23_handoff.md` with invariants, parity, V1–V4 verdicts, root-cause ablations, and `exp23b` next step.
<!-- MANUAL:END -->

## Auto-generated state
<!-- AUTO:START (regenerated by `python3 -m ccbg status --write`; do not edit) -->
_Generated 2027-01-01 22:40 on `main` @ `9266e90` (48 dirty files)_

### Recent commits
- `9266e90` 01-01 17:37 docs: add exp32 handover for regex-free MISS interrupt, MISS-cartridge, and missing experiments
- `be63970` 01-01 12:56 exp23c: complete late_mid V4 decision gate (augmented prefix + random tail-k + r=4/r=8) and handoff
- `74d4b15` 01-01 12:09 exp25: complete Aion-1.0-2.3B transfer validation, fp32 audit, and GCST research program
- `dde70de` 12-31 18:36 exp23b: complete Qwen2.5-0.5B float32 confound-fix run and forensic handoff
- `96fc128` 12-31 13:23 exp24: land cross-model transfer v2.1, cleanup obsolete scripts, and add exp28-exp31 handovers
- `82974c1` 12-31 01:19 Merge branch 'decoupled_causal_tap_depths'
- `f313b9e` 12-31 01:19 exp25: add reusable Phase 1 profiling protocol and Q4 2026 transfer handover
- `9bd7128` 12-30 23:11 exp21: finalize decoupled causal tap depths (Phase 1-3, Lab Report 09, Neon GO audit)

### Unmerged branches (vs main)
- `paper/ccbg-v3-paper` (5 days ago): paper: add CCBG v3 scientific paper snapshot, figures, LaTeX, PDF, and Carbon red-team rev
- (+1 unmerged swarm/* branches)

### Worktrees
- `/home/tadej/workspace/reasoning-core`
- `/home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths`
- `/home/tadej/.gemini/antigravity/worktrees/reasoning-core/platonic_formalism_experiments`
- `/home/tadej/workspace/reasoning-core-exp15-mlp-keys`
- `/home/tadej/workspace/reasoning-core-exp20-capacity-ceiling`
- `/home/tadej/workspace/reasoning-core-exp22-ood-silence`
- `/home/tadej/workspace/reasoning-core-paper`
- `/home/tadej/workspace/reasoning-core-transparent-gate`
- (+10 swarm worktrees)

### GPU/CPU queue (pueue, repo tasks)
```
paused groups: gpu, gpub
  id group   state                   runtime  label / command
 100 cpu     Done:Failed(1)           14m02s  exp23c-forensic-cpu-v3: /home/tadej/workspace/skills/skills/compute-pueue/scripts/pq.py _exec --label exp23c-foren
 101 cpu     Done:Failed(1)           23m01s  exp23c-forensic-cpu-v4: /home/tadej/workspace/skills/skills/compute-pueue/scripts/pq.py _exec --label exp23c-foren
 104 gpus    Done:Killed              20m35s  exp26-v4-s7-g0: /home/tadej/workspace/skills/skills/compute-pueue/scripts/pq.py _exec --label exp26-v4-s7-
 107 gpus    Done:Killed               2m07s  exp26-v4-s7-g0: /home/tadej/workspace/skills/skills/compute-pueue/scripts/pq.py _exec --label exp26-v4-s7-
 108 gpus    Done:Success             47m13s  exp27-q05b-lm-s7: /home/tadej/workspace/skills/skills/compute-pueue/scripts/pq.py _exec --label exp27-q05b-l
 109 gpus    Done:Killed               1h21m  exp27-q05b-em-s42: /home/tadej/workspace/skills/skills/compute-pueue/scripts/pq.py _exec --label exp27-q05b-e
 110 gpus    Done:Success             49m15s  exp27-q05b-em-s101: /home/tadej/workspace/skills/skills/compute-pueue/scripts/pq.py _exec --label exp27-q05b-e
 116 gpus    Queued                        -  exp26-v4-s7-g0: /home/tadej/workspace/skills/skills/compute-pueue/scripts/pq.py _exec --label exp26-v4-s7-
```

### Recent GCP runs (pulled locally; live: `ccbg gcp list`)
- `20261230-130029-exp23-q05b-lm-cpu`: done exit=0 (53h04m ago)
- `20261230-125659-exp23-pilot-qwen05b-em-c`: failed exit=1 (56h41m ago)
- `20261230-065939-exp23-pilot-cpu`: running exit=0 (59h36m ago)
- `20261229-224512-exp23-tpu-smoke`: running exit=0 (70h36m ago)
- `20261229-183554-exp18-cf-v2-05b-n500`: done exit=0 (72h03m ago)
- `20261229-202753-exp18-cf-v2-ccbg-fix`: done exit=0 (72h24m ago)

### Newest result JSONs (`ccbg results summary <file>`)
- `reports/exp27_graft_summary.json` (3m39s ago)
- `reports/exp26_latentport_lptune_ccbg.json` (2h14m ago)
- `reports/exp27_graft_qwen05b_s101.json` (2h27m ago)
- `reports/exp27_graft_qwen05b_s42.json` (3h20m ago)
- `reports/exp27_graft_qwen05b_lm_s7.json` (5h20m ago)
- `reports/exp27_graft_qwen15b_s7.json` (6h54m ago)
- `reports/exp23c_streaming_qwen05b.json` (9h43m ago)
- `reports/exp27_graft_qwen05b_s7.json` (25h36m ago)
- `reports/exp23b_streaming_qwen05b.json` (28h03m ago)
- `reports/exp28_orthogonal_causal_controls.json` (28h53m ago)

### Smoke records
- `scripts/run_exp28_orthogonal_causal_controls.py`: PASS wall=34.18s (29h45m ago)
- `scripts/run_exp27_base_instruct_grafting.py`: PASS wall=264.76s (34h52m ago)
- `scripts/run_exp24_cross_model_transfer.py`: FAIL wall=900.72s (55h49m ago)
- `None`: None wall=Nones (55h58m ago)
- `None`: None wall=Nones (60h05m ago)
- `None`: None wall=Nones (60h14m ago)

### Latest docs
- `docs/16_exp25_profiling_and_transfer_handover.md`
- `docs/16_lab_report_10_cross_model_transfer.md`
- `docs/17_lab_report_10_exp25_transfer_validation.md`
- `docs/18_gauge_covariant_causal_susceptibility_research_program.md`
<!-- AUTO:END -->
