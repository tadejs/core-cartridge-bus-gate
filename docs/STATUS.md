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
- **provisional** — `exp21` Phase 2 `Qwen2.5-0.5B` seed-7 preview: `DecoupledTapGate` (`JointTapGate-k1` / `CAL-Select-k1`) matches live 1-pass KV-cache parity (`1.0`, `causal_u=0.0`, `restore=0.0`) and beats `Pinned-Upgraded-1Pass` by `+0.1352` (`late_mid_s7`), `+0.229–0.231` (`early_mid_s7`), and `+0.056–0.141` (`deep_late_s7`); full 5-model Phase 2/3 still in progress (`reports/exp21_handoff.md`).
- **live** — `exp22` 4-frame + reverse-KL OOD silence (`w=0.0, kl=0.25`, 0 KB index): on `Qwen2.5-0.5B` (`s7`), `eval_em=0.9861`, `alias_em=0.2944`, `auroc_p2a_in_vs_ood_plus_old=0.8946` (1-pass) / `0.9360` (2-pass) vs vanilla `0.6155` / `0.6736`; on `Qwen2.5-1.5B` (`s7`), `eval_em=0.9833`, `alias_em=0.2964`, `auroc_p2a_in_vs_ood_plus_old=0.9613` (1-pass) / `0.9765` (2-pass) vs vanilla `0.6352` / `0.7693` (`reports/exp22_4frame_qwen05b.json`, `reports/exp22_4frame_qwen15b.json`).
- **live** — `exp22` 4-frame sharding (`Qwen2.5-0.5B`, `r=2, s7`): `w=0.0, kl=0.25` keeps `oracle_em_ood_silence=0.8944` (`S1_disjoint_schema`) / `0.8583` (`S2_same_schema`) vs vanilla `0.9944`, while `w=0.15, kl=0.25` drops to `0.5486` / `0.5028` (`reports/exp22_4frame_sharding.json`).
- **live** — `exp18` v2 (`Qwen2.5-0.5B`, `gate_up_down`, 1-pass `g_rel_pre × q_key` + pos-0 sink fix `c6bebb5`): on CounterFact `N=500`, `key_eval_auroc_ood=0.9852` (rescued from `0.5000`), `delta_kl_prose=0.000367` (48× drop vs v1), `ppl_gated=1.0317`, `nb_gated=0.6667`, `abstain_ood_cf=0.8125` (beats `LoRA_all_KL=0.7708`, `RAG_BM25=0.7500`, `AlphaEdit=0.6250`); on MQuAKE-CF, `ccbg_decomposer_bus` reaches `e2e=0.12`, `2-hop=0.24` (ties BM25), `all_hops=0.15` (beats BM25 `0.12`), `ood_ab=1.00`, `3-hop=0.00` (`reports/exp18_handoff.md`, `reports/exp18_counterfact_qwen25_05b.json`, `reports/exp18_mquake_qwen25_05b.json`).
- **superseded** — `gate_up_down_v1` and `exp07_v2` recipes are superseded as defaults by `canonical` (= `exp22_4f_revkl`, `ccbg/recipes.py`).
- **refuted** — Fine-9 MLP-only "Library" modularity: 3-seed Random Matched Filter matches `A^act` at `0.954–0.957` (`docs/07_lab_report_05_circuit_library_and_atlas.md`).

## Open threads / in-flight experiments
- `exp/exp22-ood-silence` is **merged into `main`** (0.5B, 1.5B, and sharding 4-frame reports landed).
- `decoupled_causal_tap_depths` (`exp21` Phase 1 + framework) is **merged into `main`**; Phase 2 (`task-959` on 0.5B CPU) and remaining 4 models + Phase 3 on GPU 1 are still in progress (`reports/exp21_handoff.md`).
- exp20 capacity ceiling: branch `exp/exp20-capacity-ceiling` (unmerged, Colab L4 reports).
- `exp18` CounterFact/MQuAKE: `Qwen2.5-0.5B` v2 (`gate_up_down` + 1-pass `g_rel_pre × q_key` + pos-0 sink fix) is **complete** and handed off in `reports/exp18_handoff.md`; `gpub` tasks 38 (`llama32-1b`) and 39 (`smollm2-1p7b`) remain queued.
- paper: branch `paper/ccbg-v3-paper` (unmerged).

## Next decisions
- `canonical` recipe = `exp22_4f_revkl` (`w=0.0, kl=0.25, r=4, 24 ep / min 450 steps, 4 frames`, `ccbg/recipes.py`).
- Complete `exp21` Phase 2/3 across all 5 models once GPU 1 has `>= 15.50 GB` free VRAM, then run Carbon final audit (`reports/exp21_handoff.md`).
- `gpub` queue resumed 2026-12-29 (exp18 llama/smollm tasks 38/39).

## Handoff notes (newest first, keep <= 10 lines)
- 2026-12-29: `exp18` v2 `Qwen2.5-0.5B` reports (`CounterFact N=100,500`, `MQuAKE-CF`) and `reports/exp18_handoff.md` landed on `main`.
- 2026-12-29: Added `AGENTS.md`, `.ignore`, `.geminiignore`; refreshed `docs/README.md` and `docs/STATUS.md` claims; swept stale `rcore` → `ccbg` refs in live docs.
- 2026-12-29: `exp/exp22-ood-silence` and `decoupled_causal_tap_depths` (`exp21` Phase 1 + framework) merged into `main`.
- 2026-12-29: agent-efficiency tooling landed (`ccbg smoke|queue|watch|results|status|context-pack|lint-bib|recipe`, gcp `--preflight-only`/`--quiet`); process rules in `.agents/skills/ccbg-experiment-protocol`.
<!-- MANUAL:END -->

## Auto-generated state
<!-- AUTO:START (regenerated by `python3 -m ccbg status --write`; do not edit) -->
_Generated 2026-12-29 22:56 on `main` @ `8995d72` (57 dirty files)_

### Recent commits
- `8995d72` 12-29 22:56 docs(exp18): add Qwen2.5-0.5B v2 reports and handoff
- `2268678` 12-29 22:49 Merge exp/exp22-ood-silence (through a5b7761): OOD-silence / Rev-KL 0 KB egress, 4-frame suites, K=3 sharding, and b
- `13e6d68` 12-29 22:45 Merge decoupled_causal_tap_depths: exp21 tap gate framework, Phase 1 atlas, Phase 2/3 runners, and handoff report
- `7bfaeab` 12-29 22:45 exp21: decoupled causal tap depths framework, Phase 1 5-model atlas, Phase 2/3 runners, and handoff report
- `0579620` 12-29 22:36 recipes: canonical = exp22 4-frame + reverse-KL OOD silence (latest runs); add exp22_4f_{vanilla,revkl,star}, gate_u
- `a5b7761` 12-29 22:10 Exp 22: add 4f_05b_bonus (revkl_only s=42 stability + 0.5B WIKI_MIXED_BUS)
- `59062d0` 12-29 21:10 exp22: add complete K=3 sharding report (S1 & S2, revkl_only & star)
- `393e51d` 12-29 20:35 devtools: agent-efficiency CLI (smoke, queue, watch, results, status, context-pack, lint-bib, recipe), gcp --preflig

### Unmerged branches (vs main)
- `exp/exp20-capacity-ceiling` (22 hours ago): exp20: add completed Colab L4 capacity ceiling reports (11 runs)
- `paper/ccbg-v3-paper` (2 days ago): paper: add CCBG v3 scientific paper snapshot, figures, LaTeX, PDF, and Carbon red-team rev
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
  33 gpub    Done:Killed               8h00m  exp18-qwen25-05b: [gpu1] py scripts/run_exp18_counterfact_mquake.py --part all --model Qwen/Qwen2.5-0.5B-Ins
  34 gpub    Done:DependencyFailed        0s  exp18-llama32-1b: [gpu1] py scripts/run_exp18_counterfact_mquake.py --part all --model unsloth/Llama-3.2-1B-
  35 gpub    Done:DependencyFailed        0s  exp18-smollm2-1p7b: [gpu1] py scripts/run_exp18_counterfact_mquake.py --part all --model HuggingFaceTB/SmolLM2
  37 gpub    Done:Killed              10h47m  exp18-qwen25-05b: [gpu1] py scripts/run_exp18_counterfact_mquake.py --part all --model Qwen/Qwen2.5-0.5B-Ins
  38 gpub    Done:DependencyFailed        0s  exp18-llama32-1b: [gpu1] py scripts/run_exp18_counterfact_mquake.py --part all --model unsloth/Llama-3.2-1B-
  39 gpub    Done:DependencyFailed        0s  exp18-smollm2-1p7b: [gpu1] py scripts/run_exp18_counterfact_mquake.py --part all --model HuggingFaceTB/SmolLM2
  42 gpub    Running                  20m19s  exp18-llama32-1b: [gpu1] py scripts/run_exp18_counterfact_mquake.py --part all --model unsloth/Llama-3.2-1B-
  43 gpub    Queued                        -  exp18-smollm2-1p7b: [gpu1] py scripts/run_exp18_counterfact_mquake.py --part all --model HuggingFaceTB/SmolLM2
```

### Recent GCP runs (pulled locally; live: `ccbg gcp list`)
- `20261229-183554-exp18-cf-v2-05b-n500`: done exit=0 (19m22s ago)
- `20261229-202753-exp18-cf-v2-ccbg-fix`: done exit=0 (41m15s ago)
- `20261229-193335-exp18-mq-v2-05b`: done exit=0 (1h29m ago)
- `20261229-183540-exp18-cf-v2-05b-n100`: done exit=0 (2h29m ago)
- `20261229-153313-exp18-cf-05b-n500`: done exit=0 (4h19m ago)
- `20261229-145956-exp18-cf-05b-n100`: done exit=0 (5h28m ago)

### Newest result JSONs (`ccbg results summary <file>`)
- `reports/exp18_mquake_qwen25_05b.json` (28s ago)
- `reports/exp18_counterfact_qwen25_05b.json` (28s ago)
- `reports/exp21_phase1_atlas_qwen2p5_0p5b_instruct.json` (11m07s ago)
- `reports/exp21_phase1_atlas_qwen2p5_1p5b_instruct.json` (11m07s ago)
- `reports/exp21_phase1_atlas_qwen2p5_3b_instruct.json` (11m07s ago)
- `reports/exp21_phase1_atlas_smollm2_1p7b_instruct.json` (11m07s ago)
- `reports/exp21_phase1_atlas_llama_3p2_1b_instruct.json` (11m07s ago)
- `reports/exp22_4frame_qwen05b_bonus.json` (45m43s ago)
- `reports/exp22_4frame_sharding.json` (1h46m ago)
- `reports/exp22_4frame_qwen15b.json` (5h09m ago)

### Smoke records
- (none)

### Latest docs
- `docs/11_LITERATURE_SURVEY_2026H2.md`
- `docs/12_FUTURE_RESEARCH_DIRECTIONS.md`
- `docs/13_lab_report_07_transparent_abstention_bus.md`
- `docs/14_lab_report_08_decoupled_baselines.md`
<!-- AUTO:END -->
