# Experiment 31 Handover — Capacity Ceiling Synthesis (`exp20`) & Dense vs. Sharded Scaling (`N = 3K–16K`)

**Track:** [docs/12_FUTURE_RESEARCH_DIRECTIONS.md](12_FUTURE_RESEARCH_DIRECTIONS.md) §3 (Track 3 — Cartridge Capacity Ceiling Follow-Up, bridged to Tracks 4 & 5)  
**Date:** 2026-12-31  
**Status:** Ready to execute (`exp20` baseline already **merged on `main` @ `db88414`**; `exp31` follow-up not started)  
**Numbering note:** `exp24`–`exp27` are already allocated (`exp24` cross-model transfer, `exp25` Aion-2.3B, `exp26` LatentPort/LPTune, `exp27` Base→Instruct grafting). Treat `exp31` as provisional — run `ls -1 scripts/run_exp*.py` before creating new scripts.

---

## 1. Verified `exp20` Baseline Summary (Already Merged on `main`)

All 3 Colab L4 `exp20` reports (`11` runs, `bfloat16`, `mid5` band, `seed=7`, pre-ADR-002 `g_rel`) are already committed on `main` (merge commit `db88414`):
- [reports/exp20_capacity_ceiling_n3k_lr_rank_qwen25_05b.json](../reports/exp20_capacity_ceiling_n3k_lr_rank_qwen25_05b.json)
- [reports/exp20_capacity_ceiling_n16k_ep20_qwen25_05b.json](../reports/exp20_capacity_ceiling_n16k_ep20_qwen25_05b.json)
- [reports/exp20_capacity_ceiling_width_scale_qwen25_1p5b.json](../reports/exp20_capacity_ceiling_width_scale_qwen25_1p5b.json)
- Runner: [scripts/run_exp20_capacity_ceiling.py](../scripts/run_exp20_capacity_ceiling.py).

| Model (`mid5`) | Run ID | `N` | `r` | `ep` | `lr` | `open` EM (`rf` / `ef`) | `train` | `ce_end` | `coll` | `ppl_u` / `ppl_g` | `core88` | Weights (`fp16`) | Wall |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---:|
| `Qwen2.5-0.5B` | `E20A_1x_..._N3072_r6_ep24_lr2p5e-3` | `3,072` | `6` | `24` | `2.5e-3` | `0.6777` (`0.3672`/`0.9883`) | `1.0000` | `0.0017` | `0.0068` | `1.2211` / `1.0000` | `0.8864` | `1.01 MB` | `723s` |
| `Qwen2.5-0.5B` | `E20A_1x_..._N3072_r6_ep24_lr5p0e-3` | `3,072` | `6` | `24` | `5.0e-3` | `0.9209` (`0.9043`/`0.9375`) | `1.0000` | `0.0036` | `0.0195` | `2.6287` / `1.0000` | `0.6136` | `1.01 MB` | `723s` |
| `Qwen2.5-0.5B` | `E20A_4x_..._N3072_r24_ep24_lr2p5e-3` | `3,072` | `24` | `24` | `2.5e-3` | **`1.0000`** (`1.0000`/`1.0000`) | `1.0000` | `0.0007` | `0.0000` | `1.2067` / `1.0000` | `0.7614` | `4.05 MB` | `724s` |
| `Qwen2.5-0.5B` | `E20A_4x_..._N3072_r24_ep24_lr5p0e-3` | `3,072` | `24` | `24` | `5.0e-3` | `0.9971` (`0.9980`/`0.9961`) | `1.0000` | `0.0015` | `0.0000` | `4.2719` / `1.0000` | `0.5568` | `4.05 MB` | `722s` |
| `Qwen2.5-0.5B` | `E20C_4x_..._N16384_r24_ep20_lr2p5e-3` | `16,384` | `24` | `20` | `2.5e-3` | **`0.9170`** (`0.8965`/`0.9375`) | `1.0000` | `0.0017` | `0.0371` | `1.6213` / `1.0000` | `0.7386` | `4.05 MB` | `2,307s` |
| `Qwen2.5-0.5B` | `E20C_4x_..._N16384_r24_ep20_lr5p0e-3` | `16,384` | `24` | `20` | `5.0e-3` | `0.0020` (`0.0000`/`0.0039`) | `1.0000` | `0.0212` | `0.0000` | `13.3552` / `1.0000` | `0.5341` | `4.05 MB` | `2,308s` |
| `Qwen2.5-0.5B` | `E20B_8x_..._N16384_r48_ep10_lr5p0e-3` | `16,384` | `48` | `10` | `5.0e-3` | `0.0420` (`0.0332`/`0.0508`) | `0.1523` | `2.8000` | `0.2109` | `3.0277` / `1.0000` | `0.6023` | `8.10 MB` | `1,149s` |
| `Qwen2.5-0.5B` | `E20B_16x_..._N16384_r96_ep10_lr5p0e-3` | `16,384` | `96` | `10` | `5.0e-3` | `0.0000` (`0.0000`/`0.0000`) | `0.0117` | `3.1202` | `0.0000` | `152.3048` / `1.0000` | `0.4432` | `16.20 MB` | `1,150s` |
| `Qwen2.5-1.5B` | `E20W_1x_..._N3072_r6_ep10_lr2p5e-3` | `3,072` | `6` | `10` | `2.5e-3` | `0.4385` (`0.2344`/`0.6426`) | `0.9219` | `0.0637` | `0.1211` | `1.0132` / `1.0132` | `0.9091` | `1.85 MB` | `466s` |
| `Qwen2.5-1.5B` | `E20W_4x_..._N3072_r24_ep10_lr2p5e-3` | `3,072` | `24` | `10` | `2.5e-3` | `0.7988` (`0.6777`/`0.9199`) | `0.9727` | `0.0032` | `0.0479` | `1.0330` / `1.0330` | `0.8750` | `7.38 MB` | `466s` |
| `Qwen2.5-1.5B` | `E20W_4x_..._N16384_r24_ep6_lr2p5e-3` | `16,384` | `24` | `6` | `2.5e-3` | `0.2334` (`0.1133`/`0.3535`) | `0.6758` | `1.3610` | `0.5400` | `1.0679` / `1.0679` | `0.8864` | `7.38 MB` | `1,392s` |

### Key Takeaways Already Settled
1. **`~3K` facts is NOT a hard parametric ceiling:** Under-training caused `exp15`'s drop. With `ep=20, lr=2.5e-3, r=24`, a single `4.05 MB` `Qwen2.5-0.5B` cartridge stores **`N=16,384` facts at `0.9170` unseen-open EM** (`1.0000` train, `coll=0.0371`).
2. **Sharp `lr=5.0e-3` cliff in `mid5`:** Doubling LR from `2.5e-3 → 5.0e-3` at `N=16K, r=24` causes catastrophic generalization collapse (`train=1.0000 → open=0.0020`, `ppl_u=13.36×`). Stick to `lr=2.5e-3` (`canonical`).
3. **Dense-single-cartridge Core tax remains at `N=16K`:** `0.5B` `E20C` drops `core_88` from `0.8523 → 0.7386` and raises `ppl_u` to `1.6213×` (`5.12 MB` `jl64` index).
4. **Width scaling (`1.5B`) is still incomplete:** `1.5B` slashes ungated fluency tax (`ppl_u=1.013–1.033` at `N=3K` vs `1.207–1.221` on `0.5B`), but all 3 `1.5B` runs stopped early (`ep=6–10`) and used pre-ADR-002 `g_rel` (`g_rel_prose_block_rate = 0.0`!).

---

## 2. Open Follow-Up Experiments (`exp31`)

### Part A — Monolithic Dense vs. Sharded `simhash_1layer_256bit` Backplane (`N = 16,384`)
Compare at matched total facts `N = 16,384` (`8,192` entities × `2` relations) on `Qwen2.5-0.5B-Instruct` (and `1.5B` if compute allows), **with ADR-002 prose-calibrated `g_rel` + ADR-003 `skip_pos0=True`**:
- **Monolithic (`K=1`):** `N=16,384, r=24, ep=20, lr=2.5e-3` (`4.05 MB` weights, `5.12 MB` `jl64` or `~256 KB` `simhash`).
- **Sharded `K=4`:** `4 × 4,096` facts (`r=6` or `r=8`, `ep=20–24, lr=2.5e-3`, independent shards routed via `simhash_1layer_256bit` at `l_key=1`, total weights `4.05–5.40 MB`, router index `~256 KB` for `8,192` entities!).
- **Sharded `K=8`:** `8 × 2,048` facts (`r=4` or `r=6`, parallelizable compile time across shards).
- **Measure:** Routed open EM (`rel_first` / `ent_first`), oracle-shard open EM, `simhash_1layer_256bit` top-1 routing accuracy at `8,192` entities (compare 256-bit vs 512-bit vs `jl64`), cross-shard bleed, `core_88`, `ppl_u` / `ppl_g`, `g_rel_prose_block_rate`, total + per-shard compile wall clock, and total footprint (`weights + router + g_rel`).

### Part B — Close the `1.5B` (and optional `3B`) `ep=20` Width-Scaling Gap
- Run `Qwen2.5-1.5B-Instruct` `N=3,072` (`r=6, 24`, `ep=20–24, lr=2.5e-3`) and `N=16,384` (`r=24`, `ep=20, lr=2.5e-3`) with ADR-002 prose-calibrated `g_rel` (prefer Colab L4 / GCP spot GPU `bfloat16` for `1.5B/3B N=16K` speed; `float16 + sdpa` locally if feasible).
- Quantify residual-width collision scaling (`d=896 → 1536 → 2048`) cleanly without under-training confounds.

### Part C — Large-`N` Bridge to `exp22_4f_revkl` & `exp24` Cross-Model Transfer
- Test `N=3,072` facts with:
  1. Canonical `exp22_4f_revkl` (`4` frames, `ood_kl_weight=0.25`, `0 KB` index per shard), confirming whether `0.92–1.00` open EM holds with `4`-frame generalization and `OOD` silence.
  2. `exp24` v2.1 (or `exp28` v3) cross-model transfer (`Qwen2.5-0.5B → 1.5B`, scaling `d_cart` to `512–1024` and `d_lex` to `2048–4096`), verifying that Stage 2C `W_down` snap retains a `10–20×` wall speedup at `N=3,072` over full target compile.

---

## 3. Pre-Registered Go / No-Go Gate & Falsifiers

- **GO (sharding wins at `N=16K`):** Sharded `K=4` or `K=8` with `simhash_1layer_256bit` achieves routed open EM `>= 0.95` (beating monolithic `E20C`'s `0.9170`), `core_88 >= 0.85` (up from `0.7386`), cross-shard bleed `<= 0.005`, `g_rel_prose_block_rate >= 0.95`, and lower per-shard compile wall clock than monolithic `2,307s`.
- **Falsifier (SimHash saturates at 8K entities):** If `simhash_1layer_256bit` top-1 routing drops below `0.90` at `8,192` entities, test 512-bit SimHash (`~512 KB`) or `jl64` (`5.12 MB`) and document the entity-count scaling curve.
- **Falsifier (width alone solves `mid5` tax):** If `1.5B` `ep=20, N=16K` reaches `open >= 0.97` with `core_88 >= 0.88` and `ppl_u <= 1.05` monolithically, dense single cartridges suffice at `1.5B+` and sharding becomes optional below `16K`.

---

## 4. Execution Checklist & Hardware Guardrails

1. **Preflight:** Run `python3 -m ccbg status` and `ls -1 scripts/run_exp*.py`. Check existing [scripts/run_exp20_capacity_ceiling.py](../scripts/run_exp20_capacity_ceiling.py), [ccbg/sharding.py](../ccbg/sharding.py), and [docs/ARCHITECTURAL_DECISIONS.md](ARCHITECTURAL_DECISIONS.md) (ADR-001..003).
2. **Recipe & smoke checks:** Pass `--recipe` via `ccbg.recipes.add_recipe_args()`, verify with `python3 -m ccbg recipe diff scripts/run_exp31_*.py`, and run `--smoke --device cpu` before GPU launch.
3. **Compute placement:**
   - **Local GPU 1 (`RX 6800 XT`, 17.16 GB):** Good for `N=3,072` and individual `2K–4K` shards on `0.5B` (`float32` or `float16 + sdpa`). Pin GPU 1 (`unset ROCR_VISIBLE_DEVICES; export HIP_VISIBLE_DEVICES=1`), verify free VRAM `>= 15.5 GB`, **never use `bfloat16` on ROCm `gfx1030`**, serialize via `python3 -m ccbg queue add`.
   - **Colab L4 / GCP spot GPU (`bfloat16`):** Better fit for `N=16,384 ep=20` monolithic runs on `1.5B/3B` (L4 ran `0.5B N=16K ep=20` in `38 min` and `1.5B N=3K ep=10` in `8 min`). Check spend caps via `ccbg gcp` before launching; never run `ccbg gcp clean`.
4. **Invariants on every run:** `max_abs_restore_diff == 0.0`, `nan_grad_skips == 0`, `skip_pos0=True` for `K_train` / `simhash`, balanced prose-calibrated `g_rel`, disjoint `EVAL` templates, and separate `rel_first` / `ent_first` reporting.
