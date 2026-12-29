# EXP21 Handoff Report — Decoupled Causal Tap Depths

**Date:** 2026-12-29 (22:45 CET)
**Branch:** `decoupled_causal_tap_depths` (merged cleanly into `main`)
**Worktree:** `/home/tadej/.gemini/antigravity/worktrees/reasoning-core/decoupled_causal_tap_depths`
**Main repo:** `/home/tadej/workspace/reasoning-core`
**Spec:** `docs/12_FUTURE_RESEARCH_DIRECTIONS.md` §6 (Track 6 — Decoupled Causal Tap Depths, `l_key < l_rel <= min(L_write)`)

---

## 1. Live Background Job (Do NOT Kill Unless Transitioning to GPU 1)

| Task / PID | What it is | Command / Log | Progress as of 22:45 CET |
|---|---|---|---|
| `task-959` (local CPU, `$0.00/hr`) | Full `Qwen/Qwen2.5-0.5B-Instruct` Phase 2 (`bands=early_mid late_mid deep_late`, `seeds=7 42 101`, `--include-cross-schema`, `--n-boot 10000`, `OMP_NUM_THREADS=8`, `nice -n 10`, `HIP_VISIBLE_DEVICES=""`) | `logs/exp21_p2_qwen05b_local_cpu.log` | **6/8 cartridges cached** (`early_mid_s7`, `late_mid_s7`, `deep_late_s7`, `early_mid_s42`, `late_mid_s42`, `early_mid_s101`). Currently compiling `late_mid_s101` (~4 min in; ~1h50m/cartridge on CPU). After that, only `late_mid_s7_institutions` (cross-schema) remains. |

**Output locations (live):**
- Cartridge `.pt` cache (survives interruption): `/mnt/storage/tadej/reasoning-core-cache/exp21/cartridges/`
  - `qwen2p5_0p5b_instruct_deep_late_s7.pt` (125 MB, `IN_EM=0.599`, `AliasEM=0.156`, `PPLx=1.002`, `erank=3.72`)
  - `qwen2p5_0p5b_instruct_early_mid_s7.pt` (125 MB, `IN_EM=0.492`, `AliasEM=0.122`, `PPLx=1.027`, `erank=3.76`)
  - `qwen2p5_0p5b_instruct_late_mid_s7.pt` (125 MB, `IN_EM=0.367`, `AliasEM=0.133`, `PPLx=1.023`, `erank=3.70`)
  - `qwen2p5_0p5b_instruct_early_mid_s42.pt` (125 MB, `IN_EM=0.468`, `AliasEM=0.144`, `PPLx=1.042`, `erank=3.75`, `wall=7123.6s`)
  - `qwen2p5_0p5b_instruct_late_mid_s42.pt` (125 MB, `IN_EM=0.422`, `AliasEM=0.122`, `PPLx=1.023`, `erank=3.69`, `wall=6715.6s`)
  - `qwen2p5_0p5b_instruct_early_mid_s101.pt` (125 MB, `IN_EM=0.389`, `AliasEM=0.144`, `PPLx=1.021`, `erank=3.74`, `wall=7098.0s`)
- Final JSON (written when `task-959` finishes): `reports/exp21_phase2_gates_qwen2p5_0p5b_instruct.json` (in the worktree path; copy or re-commit to `main` when landed).
- Note: `task-959` started cleanly on `decoupled_causal_tap_depths` with the fixed `EVAL-Oracle-Ceiling` logic. Do **not** delete or switch branches in the worktree while `task-959` is running.

---

## 2. What Is Committed & Merged to `main`

- `ccbg/tap_gate.py` — Homogeneous `mlp_u` pre-hook (`layers[li].mlp`), `verify_causal_tap_invariance` (incl. `xla_mark_step` guard), tokenizer-exact `build_content_token_mask` (comma-safe `clause_window`), post-RoPE GQA `LastTokenAttnExtractor`, `ABTTNormalizer` + `ThinWoodburyZCA` (`_safe_thin_svd_svals_vt` with `eigh` fallback), `score_key_tokens_with_scope`, 3-fold disjoint `build_disjoint_cal_folds` (incl. `CAL_NULL`), exact `entmax_15`, `DecoupledTapGate` with live KV-cache multi-token `gamma` latch, `fit_joint_tap_gate_rel_multipool`, `fit_attn_scope_head_weights`, `build_cal_dual_entity_prompts`, `DynamicDepthRouterMargin`.
- `ccbg/sharding.py` — Backward-compatible `B8` extensions (`ShardEntry`, `build_shard_entry`, `fit_shard_ingress_gate`, `QueryFeatureCache`, `extract_query_cache`, `ShardedCartridgeBank.route_decoupled_1pass`).
- `scripts/run_exp21_phase1_atlas.py` — Phase 1 full-depth mechanistic sweep.
- `scripts/run_exp21_phase2_tap_gates.py` — Phase 2 runner (13 gate configs × 3 key modes, vectorized exact tie-aware 10k-rep entity-clustered bootstrap, entity-paired Wilcoxon, Carbon `H4` verdicts, 24-prompt live KV-cache parity, 3-level `WIKI_MIXED_BUS`, zero-shot cross-schema transfer, `.pt` disk cache, static XLA dispatch helpers, fixed joint `EVAL-Oracle-Ceiling` grid search).
- `scripts/run_exp21_phase3_sharded_backplane.py` — Phase 3 multi-shard backplane (Track 3A `K=3` domain-disjoint + Track 3B `K=6` overlapping-schema, `pred_cache` parity optimization, `--tracks {3a,3b}` flag).
- `scripts/analyze_exp21_results.py` — Analysis & PNG figure generator (`--phase 0` for Phases 1–3).
- `scripts/gcp_run_exp21_cpu.sh`, `scripts/gcp_run_exp21_tpu.sh` — GCP launcher scripts (kept for reference; see §6 before using).
- `tests/test_tap_gate.py` — Unit tests covering `tap_gate.py` and invariance checks.
- **Completed Phase 1 artifacts (5/5 models, zero training, `bad_finite == 0`):**
  - `reports/exp21_phase1_atlas_qwen2p5_0p5b_instruct.json` (131 KB)
  - `reports/exp21_phase1_atlas_llama_3p2_1b_instruct.json` (88 KB)
  - `reports/exp21_phase1_atlas_qwen2p5_1p5b_instruct.json` (152 KB)
  - `reports/exp21_phase1_atlas_smollm2_1p7b_instruct.json` (132 KB)
  - `reports/exp21_phase1_atlas_qwen2p5_3b_instruct.json` (195 KB)
  - `reports/exp21_phase1_atlas_summary.md` (12 KB)
  - `reports/figures/exp21_phase1_dynamics_atlas.png` (726 KB, visually verified)
- `reports/exp21_handoff.md` — This handoff report.

---

## 3. Verified Findings So Far

### Phase 1 — Two-Part Mechanistic Decomposition (5/5 models, complete)
1. **Wrapper-sink collision (fixable in place at `l0`):** Raw late `s_key` (`ent_mean/all_tok`) drops to `0.533–0.739` AUROC largely due to attention sinks / QA wrapper tokens; `content_mask + ABTT-3` rescues late `s_key` to `0.906–0.962` (`0.985` on Llama-3.2-1B). Primary unconfounded control is `Pinned-Upgraded-1Pass`.
2. **Irreducible late effective-rank (`r_eff`) collapse (genuinely needs early `l_key`):** Even after `content_mask + ABTT-3` (and offline `ZCA`), Qwen2.5-0.5B/1.5B/3B & SmolLM2-1.7B lose ~2× effective rank (`r_eff`: `128–152 -> 55–97`) and `LocAcc` collapses (`0.53 / 0.28 / 0.13` late vs `0.98–1.00` early).
3. **`FIXED_SUFFICIENT` architectural control:** `Llama-3.2-1B-Instruct` retains high late rank (`r_eff = 114.8` at L11, `111.2` at L15; `LocAcc >= 0.97`).
4. **Attention-transport lag vs cross-template drift (`dz`) for `g_rel`:** `content_mean` achieves `0.993–1.000` AUROC by `L0–L3` on all 5 models (rescuing shallow `early_mid`), while deeper `t_last` probes slash `dz` (`3.4–9.8 -> 0.8–2.3`) and raise Pool5 rejection.
5. **Alias binding Goldilocks zone:** `diff_last_tok` alias top-1 rises from `0.04–0.08` at `L0` to `0.11–0.30` at `L4–L13` (`CN Alias AUC` peaks `0.513–0.577`), favoring early-mid rather than `L0`.

### Phase 2 — Preliminary Seed-7 Preview (`Qwen2.5-0.5B`, 10k bootstrap)
Saved at `/home/tadej/.gemini/antigravity/brain/833e8bb2-b7ef-49c7-8d18-37d1089e3781/scratch/exp21_preview/exp21_phase2_gates_qwen2p5_0p5b_instruct.json` (179 KB, pre-oracle-fix):
- **Live 1-pass KV-cache parity:** `match=1.0`, `causal_u=0.0`, `restore=0.0` for both `CAL-Select-k1` and `JointTapGate-k1`.
- **`late_mid_s7` (`dedup_fp16`):** `JointTapGate-k1` achieves `DECOUPLED_WIN` (`k=[L1(1.00)]`, `r=[L15:last(1.00)]`), beating `Pinned-Upgraded-1Pass` by **`+0.1352`** (`CI=[+0.0965,+0.1738]`, `p=0.0497`) and `Coupled-Best-1Pass` (`L5:mean`) by **`+0.0312`** (`CI=[+0.0030,+0.0620]`, `p=0.00095`).
- **`early_mid_s7`:** `CAL-Select-k1` beats `Pinned-Upgraded-1Pass` by **`+0.229` to `+0.231`** across all 3 key modes (`p < 0.001`).
- **`deep_late_s7`:** `CAL-Select-k1` beats `Pinned-Upgraded-1Pass` by `+0.056` (`dedup`), **`+0.141`** (`jl64`), `+0.063` (`sign_1bit`).
- **Level 1 `WIKI_MIXED_BUS`:** `Decoupled-CAL-Select-k1` beats `Pinned-Upgraded-1Pass` on every metric (`fixed_hard_abort_joint 0.958 vs 0.750`).
- **Level 2 multi-clause:** `all_tok_mask=0.3472 -> clause_window=1.0000`.
- **Honest negatives/nuances:**
  - Level 3 dual-entity adversarial at `late_mid` (`l0=15`): `attn_scoped_*` limited (`0.585–0.606`) because `Cross-Attn Mover = L20 > l0 = 15` (causally horizon-limited on 0.5B `late_mid`).
  - `JointTapGate-k1` vs `-k2` on compressed `jl64`/`1bit`: `k=1` sometimes picks `L0` where margin-scale mismatch lowers continuous `pool5_auroc`; `k=2` stays `>= 0.880–0.966`.

---

## 4. Hardware & Resource Status (as of 22:45 CET)

- **Local GPU 1 (`RX 6800 XT`, 17.16 GB):** `11.77 GB` free — **below the `15.50 GB` safety gate**, so leave GPU 1 alone until free VRAM `>= 15.50 GB`. Never touch display GPU 0 or other sessions' processes (`PID 725645` / `llama-server`).
- **Local CPU (Ryzen 7 5800X, 8C/16T, 60 GiB RAM):** `task-959` uses 8 threads (`nice -n 10`).
- **GCP:** No VMs or TPUs owned by this session (`~$6.93` remaining of `$10.00` cap). Do **not** run `ccbg gcp clean` while other sessions have active `rc-*` VMs (`exp18-*`).

---

## 5. Remaining Work & Exact Commands

### Step A — Run Phase 2 (4 remaining models) & Phase 3 (`1.5B`) on Local GPU 1 (Once `free >= 15.50 GB`)
```bash
set -euo pipefail
unset ROCR_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=1
export PYTHONPATH=.
mkdir -p logs

check_gpu1_free() {
  .venv-rocm/bin/python -c "import torch, sys; free, total = torch.cuda.mem_get_info(0); print(f'GPU1 free={free/1e9:.2f}GB/{total/1e9:.2f}GB'); sys.exit(0 if free >= 15.50e9 else 75)"
}

for m in \
  "Qwen/Qwen2.5-1.5B-Instruct" \
  "HuggingFaceTB/SmolLM2-1.7B-Instruct" \
  "Qwen/Qwen2.5-3B-Instruct" \
  "unsloth/Llama-3.2-1B-Instruct"; do
  check_gpu1_free
  .venv-rocm/bin/python -u scripts/run_exp21_phase2_tap_gates.py \
    --models "$m" \
    --bands early_mid late_mid deep_late \
    --seeds 7 42 101 \
    --dtype float16 --device cuda --attn-impl sdpa \
    --include-sliding --include-cross-schema \
    --n-boot 10000 \
    --out-dir reports \
    --cache-dir /mnt/storage/tadej/reasoning-core-cache/exp21 \
    --skip-existing \
    2>&1 | tee -a logs/exp21_gpu1_p2_p3.log
done

check_gpu1_free
.venv-rocm/bin/python -u scripts/run_exp21_phase3_sharded_backplane.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --dtype float16 --device cuda --attn-impl sdpa \
  --out-dir reports \
  --cache-dir /mnt/storage/tadej/reasoning-core-cache/exp21 \
  --skip-existing \
  2>&1 | tee -a logs/exp21_gpu1_p2_p3.log
```

### Step B — Finish `Qwen2.5-0.5B` Phase 2 (if `task-959` hasn't finished) & Phase 3
Once Step A finishes:
- If `task-959` is done, audit `reports/exp21_phase2_gates_qwen2p5_0p5b_instruct.json`.
- If `task-959` is still compiling on CPU, kill `task-959` and re-run `Qwen/Qwen2.5-0.5B-Instruct` Phase 2 on GPU 1 with `--skip-existing` (it reuses every `.pt` in `/mnt/storage/tadej/reasoning-core-cache/exp21/cartridges/`).
- Run `Qwen/Qwen2.5-0.5B-Instruct` Phase 3 on GPU 1 (`--dtype float16 --device cuda --attn-impl sdpa --out-dir reports --cache-dir /mnt/storage/tadej/reasoning-core-cache/exp21 --skip-existing`).

### Step C — Audit, Figures, Lab Report, §6 Update & Carbon Final Audit
1. Audit all 5 Phase 2 + 2 Phase 3 JSONs: `bad_finite == 0`, `nan_grad_skips == 0`, `effective_rank_mean <= 4.0`, `max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`, `live_kv_cache_parity.decision_match_rate == 1.0`, `mean_max_cos_in < 0.9999`, `EVAL-Oracle-Ceiling >= all k=1 methods`.
2. Run `PYTHONPATH=. .venv-rocm/bin/python scripts/analyze_exp21_results.py --phase 0`.
3. Visually inspect `reports/figures/exp21_phase2_decoupled_vs_fixed.png` and `reports/figures/exp21_phase3_sharded_backplane.png`.
4. Write `docs/15_lab_report_09_decoupled_causal_tap_depths.md` and update `docs/12_FUTURE_RESEARCH_DIRECTIONS.md` §6.
5. Run mandatory **Carbon (`Gemini Carbon (High)`)** final results/code/figures red-team audit, save verbatim to `reports/exp21_carbon_review.md`, fix any `MUST_FIX` items, confirm `GO`.
6. Final hygiene: unit tests, `python3 -m ccbg gcp list`, `git status --short`.

---

## 6. Key Gotchas (Already Learned — Do Not Repeat)
- **GCP Spot CPU (`n2-standard-16`)** is ~40× slower than local RX 6800 XT (~2h for a single 0.5B cartridge) and prone to spot preemption/TTL.
- **GCP TPU v5e (`v5litepod-1`)** hits dynamic KV-cache XLA recompiles (~12 min on `--smoke`) and dense fp32 hook backward compile (>6.5 min). Don't burn on-demand credits on XLA training.
- **Corrupt GCS HF cache tarball:** `Qwen--Qwen2.5-0.5B-Instruct.tar.zst` is only `4.29 MB`; always pass `--no-hf-cache --no-env-cache --nat` if using GCP.
- **ROCm `gfx1030`:** Never use `bfloat16`; always unset `ROCR_VISIBLE_DEVICES` and pin `HIP_VISIBLE_DEVICES=1` only when free VRAM `>= 15.50 GB`.
- **Worktree pytest:** Always prepend `PYTHONPATH=.` (editable install points to main repo).
- **Previous methodology review:** Neon design + Carbon methodology red-team (`B1–B9`, `H1–H4`) are all integrated into the committed code.
