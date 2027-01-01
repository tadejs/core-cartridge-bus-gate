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
- **provisional** — `exp23` streaming pilot (`Qwen2.5-0.5B`, `float32`, `seed=7`, all 14 arms `A0`–`A13`, GCP CPU `late_mid` cross-checked): **V1 PASS** (`slda_k32` `91.5 KB` / `k64` `148.9 KB` match `1.64 MB` full S-LDA identically at `pool5_auroc=0.9976`, `0.0000` FPR@90, `7.8×` lower `prose_fpr` than linear); **V2 FAIL for `0 KB`, PASS for `5.76 KB` `simhash_1layer_256bit`** (all 4 key-backed arms pass Fluency with `prose_fpr=0.0000`, `dKL=0.00004`, `ood_auroc=0.9988–0.9989`, `stream_mixed_ood_dKL=0.023–0.046` vs `0 KB` `0.286–0.431` and `prose_fpr=0.026–0.064`); **V3/V4 still open** (`stream_2stored_joint_1t=0.0000` despite `+25.8–28.8 bits` gain diagnosed to 100% QA-wrapper training + ungated-train / soft-`gamma` SwiGLU attenuation mismatch; `reports/exp23_streaming_qwen05b.json`, `reports/exp23_handoff.md`).
- **live** — `exp24` v2.1 cross-model & cross-tokenizer transfer (`UniversalHybridSidecar`, `mask_pos0=True`, `0%` attention modified, `restore_diff == 0.0`, `nan_grad_skips == 0` across all `9/9` runs / `4` pairs): Stage 2A zero-shot gate achieves `pool5_auroc=0.9247–0.9622`, `in_pass=0.9926–1.0000`, `prose_block=1.0000`; Stage 2B zero-shot payload achieves `MCQ=0.3792–0.5202` (`+5.44–8.52 bits`, `p<1e-6`, `PPLx_g=1.0003–1.0153`); Stage 2C `K=50` `W_down`-only snap reaches `0.9162` EM (`0.5B→1.5B`, `12.1×` wall), `0.8514` (`0.5B→3B`, `fp16/sdpa`, `11.5×` wall), `0.9362` (`1.5B→Llama-1B`, `11.2×` wall), and `0.8548` (`1.5B→SmolLM2-1.7B`, `11.6×` wall; `s7=0.8625, s42=0.8472`), beating matched scratch by `+0.6375–0.7729` EM (`p=0.0`) (`docs/16_lab_report_10_cross_model_transfer.md`, `reports/figures/exp24_cross_model_transfer.png`).
- **provisional** — `exp25` transfer validation (`microsoft/Aion-1.0-Instruct-2.3B`, hybrid 21 sliding / 7 full, single seed `s7`, 2-frame `exp21` parity, Carbon-audited + pure CPU `fp32` rescored): **H1 PASS** (`bad_finite=0`; key geometry flat `p>=0.417`; nominal `dz_tmpl` `p=0.0431` downgraded non-significant after BH-FDR/Holm `p=0.517` & quadratic `p=0.1088`); **H2 PARTIAL/MIXED** (`CAL-k2` & `DynRtr-k4` beat ALL `k=1` incl. `Coupled=0.9556` in `5/9` cells, `4/6` on `dedup`/`sign_1bit`; `Joint-k2=0/9`); **H3 BORDERLINE** (literal `DynRtr-k4`+`Joint-k2 >= 0.90` on `jl64_fp16`: `1/2` orig `fp16` w/ `Joint-k2=0.8998`, `2/2` pure `fp32` rescore w/ `DynRtr=0.9375, Joint-k2=0.9009`; exploratory `CAL-k1=0.9444`); **H4 PASS** (`bad_finite=0` on `fp32` audit/rescore, `causal_u=0.0`, `restore=0.0`, `48` clean pairs, live KV parity `1.000`; stratified `fp32`: `PPLx=0.99755–1.00714`, `IN_72=0.514/0.722/0.833`, `AL_24=0.125/0.208/0.250`, `OldRet_qs=0.615/0.154/0.231`; `-0.025` recall gate flips `DECOUPLED_WIN` → `MIXED_TRADEOFF`/`TRAINABLE_GAP`). **Conclusions:** zero-tuning profiling transfers to hybrid QK-Norm models with flat full-vs-sliding geometry; `CAL-Select-k1` (`0.9444`, `42.5 KB`) is the best `jl64` late-band default (`DynRtr-k4` for cross-band/`sign_1bit` floor, `Coupled-Best` on `dedup_fp16`); fix `fit_joint_tap_gate_rel`, `_cal_taus` Pool5 FPR, and `gfx1030` `fp16` `generate()` eval before production (`docs/17_lab_report_10_exp25_transfer_validation.md`, `reports/exp25/exp25_phase2_fp32_rescore.json`, `reports/exp25/fp32_cartridge_health_audit.json`, `reports/figures/exp25_aion_2p3b_transfer.png`).
- **superseded** — `gate_up_down_v1` and `exp07_v2` recipes are superseded as defaults by `canonical` (= `exp22_4f_revkl`, `ccbg/recipes.py`).
- **refuted** — Fine-9 MLP-only "Library" modularity: 3-seed Random Matched Filter matches `A^act` at `0.954–0.957` (`docs/07_lab_report_05_circuit_library_and_atlas.md`).

## Open threads / in-flight experiments
- `exp/exp22-ood-silence` is **merged into `main`** (0.5B, 1.5B, and sharding 4-frame reports landed).
- `decoupled_causal_tap_depths` (`exp21` Phases 1–3) is **complete and merged into `main`** (Phase 1: 5/5, Phase 2: 4/5, Phase 3: 2/2; two ROCm `gfx1030` `fp16` exclusions & Track 3B `cal_pos_prompts_for_tau` follow-up documented in `docs/15_lab_report_09_decoupled_causal_tap_depths.md`).
- exp20 capacity ceiling: merged into `main` (`db88414`; 3 Colab L4 reports, `N=3k` `1.000` / `N=16k` `0.917` on `0.5B`); dense-vs-sharded follow-up handed off in `docs/exp31_capacity_ceiling_sharded_scale_handover.md`.
- `exp18` CounterFact/MQuAKE: `Qwen2.5-0.5B` v2 (`gate_up_down` + 1-pass `g_rel_pre × q_key` + pos-0 sink fix) is **complete** and handed off in `reports/exp18_handoff.md`; `Llama-3.2-1B` and `SmolLM2-1.7B` JSONs landed locally.
- `exp23` Streaming Multi-Fact Convergence Suite (uncommitted): `Qwen2.5-0.5B-Instruct` `float32` `seed=7` pilot is **complete** across all 14 arms (`A0`–`A13`, `nan_grad_skips=0`, all invariants pass; `reports/exp23_streaming_qwen05b.json`), with independent GCP CPU `late_mid` cross-check (`20261230-130029-exp23-q05b-lm-cpu`) matching closely (GCP `early_mid` hit TTL after `A5` while local GPU 1 finished all 14 arms). V1 (`slda_k32`/`k64`) and V2 (`simhash_1layer_256bit`) settled; V3/V4 diagnosed to QA-wrapper training + ungated-train/soft-`gamma` cliff (`reports/exp23_handoff.md`).
- paper: branch `paper/ccbg-v3-paper` (unmerged).

## Next decisions
- `canonical` recipe = `exp22_4f_revkl` (`w=0.0, kl=0.25, r=4, 24 ep / min 450 steps, 4 frames`, `ccbg/recipes.py`).
- Run `exp23b` (6-arm `Qwen2.5-0.5B` `float32` follow-up: mixed QA + prose-cloze training frames, gate-aware tail-masked training, sharp `gamma ∈ {0, 1}`, `slda_k32` @ `l_rel=3` + `simhash_1layer_256bit` @ `l_key=1`) to settle V3 (`early_mid` vs decoupled `late_mid`) and V4 cleanly before multi-model sweep or Bus escalation (`reports/exp23_handoff.md`).
- Follow up `exp21` open engineering items (Track 3B `cal_pos_prompts_for_tau` fix, non-`gfx1030` reruns of `Qwen2.5-1.5B` Phase 2 / `Qwen2.5-3B` `deep_late_s7`) separately from core `exp25` (`docs/15_lab_report_09_decoupled_causal_tap_depths.md`, `reports/exp21_handoff.md`).

## Handoff notes (newest first, keep <= 10 lines)
- 2027-01-01: Drafted new GCST research program & PhD-scale roadmap (`docs/18_gauge_covariant_causal_susceptibility_research_program.md`) synthesizing `exp21`/`exp24`/`exp25`/`exp28` into Gauge-Covariant Causal Susceptibility Theory (4 pillars, 5-step dimensionless transfer protocol, Phase 0 falsification sprint `Exp-G0a`–`G0e`, WP1–WP5).
- 2026-12-31: Cleaned up superseded `exp24` exploratory JSONs/caches and 5 orphaned pre-v2 diag/GCP scripts; wrote self-contained handovers for Track 5 v3+Lego (`docs/exp28_*`), Track 8 quantized cores (`docs/exp29_*`), Track 7 orthogonal Attn⊕MLP (`docs/exp30_*`), and Track 3 capacity/sharding (`docs/exp31_*`).
- 2026-12-31: Executed full Carbon red-team fix path on `exp25`: fixed `DynamicDepthRouterMargin` routed `CAL_THRESH` + 5-method `n_boot=10,000` CIs (`17/17` tests), ran stratified CPU `fp32` audit (`n=72` IN, `n=24` Alias, `n=24` `OldRet_qs`) + pure-`fp32` Phase 2 rescore (`bad_finite=0`), fixed Panel B/C/D, updated `docs/17_lab_report_10_exp25_transfer_validation.md`, `docs/12_FUTURE_RESEARCH_DIRECTIONS.md`, `docs/16_exp25_profiling_and_transfer_handover.md`, and `AGENTS.md`.
- 2026-12-31: Completed `exp24` v2.1 cross-model & cross-tokenizer transfer sweep (`9/9` runs across `4` pairs, `0` failures, `0` NaN skips, `restore_diff==0.0`, `sdpa` fix for `Qwen2.5-3B` `float16`); generated `reports/figures/exp24_cross_model_transfer.png` and `docs/16_lab_report_10_cross_model_transfer.md`.
- 2026-12-30: Completed `exp23` `Qwen2.5-0.5B` `float32` pilot (all 14 arms, `nan_grad_skips=0`, GCP `late_mid` cross-check matched, GCP `early_mid` hit TTL after `A5`); updated `reports/exp23_handoff.md` with invariants, parity, V1–V4 verdicts, root-cause ablations, and `exp23b` next step.
- 2026-12-29: Audited `exp23` implementation, CPU `--smoke` invariants, and preempted TPU v5e smoke; wrote `reports/exp23_handoff.md` (3 `MUST_FIX` bugs + local GPU 1 fallback command; full pilot not yet run).
- 2026-12-29: `exp18` v2 `Qwen2.5-0.5B` reports (`CounterFact N=100,500`, `MQuAKE-CF`) and `reports/exp18_handoff.md` landed on `main`.
- 2026-12-29: Added `AGENTS.md`, `.ignore`, `.geminiignore`; refreshed `docs/README.md` and `docs/STATUS.md` claims; swept stale `rcore` → `ccbg` refs in live docs.
- 2026-12-29: `exp/exp22-ood-silence` and `decoupled_causal_tap_depths` (`exp21` Phase 1 + framework) merged into `main`.
- 2026-12-29: agent-efficiency tooling landed (`ccbg smoke|queue|watch|results|status|context-pack|lint-bib|recipe`, gcp `--preflight-only`/`--quiet`); process rules in `.agents/skills/ccbg-experiment-protocol`.
<!-- MANUAL:END -->

## Auto-generated state
<!-- AUTO:START (regenerated by `python3 -m ccbg status --write`; do not edit) -->
_Generated 2026-12-30 21:51 on `main` @ `91841ca` (38 dirty files)_

### Recent commits
- `91841ca` 12-30 07:52 docs: add ARCHITECTURAL_DECISIONS.md (ADR-001..003 from exp22)
- `4d29c47` 12-30 02:15 docs(exp22): add final Neon synthesis report (exp22_ood_silence_summary.md)
- `f6f07ca` 12-30 02:08 Merge exp22 final prior-interference report (59be052)
- `59be052` 12-30 02:07 Exp 22: add 4f_cf prior interference results (WIKI_CF 0.5B/1.5B + CounterFact 1.5B)
- `7920b18` 12-29 23:05 refactor(ccbg): split bus_controller.py and baselines.py into focused submodules with re-export facades
- `db88414` 12-29 23:00 Merge exp/exp20-capacity-ceiling: add completed Colab L4 capacity ceiling reports
- `010490b` 12-29 23:00 chore: repo cleanup (AGENTS.md, audited STATUS claims, archives, ignore lists, exp_common, hygiene tests)
- `8995d72` 12-29 22:56 docs(exp18): add Qwen2.5-0.5B v2 reports and handoff

### Unmerged branches (vs main)
- `decoupled_causal_tap_depths` (20 hours ago): exp21: add completed Qwen2.5-0.5B Phase 2 results, summary, and Phase 2 figure
- `paper/ccbg-v3-paper` (3 days ago): paper: add CCBG v3 scientific paper snapshot, figures, LaTeX, PDF, and Carbon red-team rev
- (+1 unmerged swarm/* branches)

### Worktrees
- `/home/tadej/workspace/reasoning-core`
- `/home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths`
- `/home/tadej/workspace/reasoning-core-exp15-mlp-keys`
- `/home/tadej/workspace/reasoning-core-exp20-capacity-ceiling`
- `/home/tadej/workspace/reasoning-core-exp22-ood-silence`
- `/home/tadej/workspace/reasoning-core-paper`
- `/home/tadej/workspace/reasoning-core-transparent-gate`
- `/home/tadej/workspace/reasoning-core-wikidata-eval`
- (+10 swarm worktrees)

### GPU/CPU queue (pueue, repo tasks)
```
  id group   state                   runtime  label / command
  67 gpub    Done:Killed               3m40s  exp24-v21-05b-to-3b-s42: [gpu1] env PYTHONPATH=. .venv-rocm/bin/python -u scripts/run_exp24_cross_model_transfer.py
  68 gpub    Done:Success             37m10s  exp24-v21-15b-to-smollm17b-s7: [gpu1] env PYTHONPATH=. .venv-rocm/bin/python -u scripts/run_exp24_cross_model_transfer.py
  69 gpub    Running                  35m34s  exp24-v21-15b-to-smollm17b-s42: [gpu1] env PYTHONPATH=. .venv-rocm/bin/python -u scripts/run_exp24_cross_model_transfer.py
  70 gpub    Queued                        -  exp24-v21-15b-to-llama1b-s42: [gpu1] env PYTHONPATH=. .venv-rocm/bin/python -u scripts/run_exp24_cross_model_transfer.py
  71 gpub    Queued                        -  exp21-p2-qwen15b-cached: [gpu1] env PYTHONPATH=/home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_c
  72 gpub    Queued                        -  exp21-p2-qwen3b-cached: [gpu1] env PYTHONPATH=/home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_c
  73 gpub    Queued                        -  exp24-v21-05b-to-3b-s7-sdpa: [gpu1] env PYTHONPATH=. .venv-rocm/bin/python -u scripts/run_exp24_cross_model_transfer.py
  74 gpub    Queued                        -  exp24-v21-05b-to-3b-s42-sdpa: [gpu1] env PYTHONPATH=. .venv-rocm/bin/python -u scripts/run_exp24_cross_model_transfer.py
```

### Recent GCP runs (pulled locally; live: `ccbg gcp list`)
- `20261230-130029-exp23-q05b-lm-cpu`: done exit=0 (4h15m ago)
- `20261230-125659-exp23-pilot-qwen05b-em-c`: failed exit=1 (7h52m ago)
- `20261230-065939-exp23-pilot-cpu`: running exit=0 (10h48m ago)
- `20261229-224512-exp23-tpu-smoke`: running exit=0 (21h48m ago)
- `20261229-183554-exp18-cf-v2-05b-n500`: done exit=0 (23h14m ago)
- `20261229-202753-exp18-cf-v2-ccbg-fix`: done exit=0 (23h36m ago)

### Newest result JSONs (`ccbg results summary <file>`)
- `reports/exp24_hybrid_qwen15b_to_smollm2_1p7b_s42.json` (17m42s ago)
- `reports/exp24_hybrid_qwen15b_to_smollm2_1p7b_s7.json` (35m36s ago)
- `reports/exp24_hybrid_qwen05b_to_15b_s42.json` (1h29m ago)
- `reports/exp24_hybrid_qwen05b_to_15b_s101.json` (1h59m ago)
- `reports/exp24_hybrid_qwen15b_to_llama32_1b_s7.json` (3h23m ago)
- `reports/exp24_hybrid_qwen05b_to_15b_s7.json` (3h58m ago)
- `reports/exp23_streaming_qwen05b.json` (4h33m ago)
- `reports/exp18_mquake_smollm2_1p7b.json` (14h20m ago)
- `reports/exp18_counterfact_smollm2_1p7b.json` (14h37m ago)
- `reports/exp24_early2ab_qwen05b_to_15b_s7_cpu.json` (15h13m ago)

### Smoke records
- `scripts/run_exp24_cross_model_transfer.py`: FAIL wall=900.72s (7h01m ago)
- `None`: None wall=Nones (7h10m ago)
- `None`: None wall=Nones (11h16m ago)
- `None`: None wall=Nones (11h26m ago)
- `None`: None wall=Nones (21h13m ago)

### Latest docs
- `docs/11_LITERATURE_SURVEY_2026H2.md`
- `docs/12_FUTURE_RESEARCH_DIRECTIONS.md`
- `docs/13_lab_report_07_transparent_abstention_bus.md`
- `docs/14_lab_report_08_decoupled_baselines.md`
<!-- AUTO:END -->
