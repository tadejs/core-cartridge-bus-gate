# Experiment 29 Handover — Precision-Portable Cartridges on Quantized Cores (`GSQ-RCO`)

**Track:** [docs/12_FUTURE_RESEARCH_DIRECTIONS.md](12_FUTURE_RESEARCH_DIRECTIONS.md) §8 (Track 8 — Precision-Portable Cartridges: FP16 Cartridge + Gate on Quantized Cores)  
**Date:** 2026-12-31  
**Status:** Ready to execute (handover specification; **zero new cartridge training required**)  
**Numbering note:** `exp24`–`exp27` are already allocated (`exp24` cross-model transfer, `exp25` Aion-2.3B, `exp26` LatentPort/LPTune, `exp27` Base→Instruct grafting). Treat `exp29` as provisional — run `ls -1 scripts/run_exp*.py` before creating new scripts.

---

## 1. Motivation & Why Start Here

In local deployment, a frozen Core is typically quantized to 3–4 bits to fit consumer VRAM while CCBG's tiny **Cartridge (`~0.5–2.8 MB`) + Gate (`~100 KB`)** stay FP16. External Riemannian scalar quantization results (`GSQ`, `arXiv:2604.18556`; `RCO`, `arXiv:2605.00649`) show dense Attention/output paths tolerate far less quantization error than MLP weights.

This is the **fastest high-leverage systems experiment** on the roadmap because it requires **zero new cartridge training** (compile or reuse one FP16 `canonical` cartridge per `(model, seed)` and mount it zero-shot onto 5 Core precision tiers). It directly isolates whether **Gate/router geometry** (`slda_k32`, `simhash_1layer_256bit`) breaks before **payload recall** (`eval_em`), or vice versa.

---

## 2. Scope, Models & Existing Building Blocks

- **Models:** `Qwen/Qwen2.5-1.5B-Instruct` (primary) and `Qwen/Qwen2.5-3B-Instruct` (secondary), seeds `7, 42`. *(Optional fast smoke/pilot: `Qwen/Qwen2.5-0.5B-Instruct`.)*
- **Benchmark:** [data/wikidata_exp17_snapshot.json](../data/wikidata_exp17_snapshot.json) (`N=360` facts, `180` entities) + [data/wikidata_exp22_ood_silence_pool.json](../data/wikidata_exp22_ood_silence_pool.json) + disjoint `FOUR_FRAMES` / `DEFAULT_CAL_FRAMES` / `DEFAULT_EVAL_FRAMES` / `L_eval` / `OLD_WORLD`.
- **Canonical Cartridge & Gate Stack (FP16, mounted via forward hooks):**
  - Cartridge: `canonical` (`exp22_4f_revkl`, `gate_up_down`, `rank=4`, `kl_weight=3.5`, `ood_kl_weight=0.25`, `ood_silence_weight=0.0`, `train_frames=4`; [ccbg/recipes.py](../ccbg/recipes.py), [ccbg/operators.py](../ccbg/operators.py)).
  - Ingress Gate: prose-calibrated `slda_k32` (`l_rel`, ADR-002; [ccbg/bus_controller.py](../ccbg/bus_controller.py) / [ccbg/gates/ingress.py](../ccbg/gates/ingress.py)).
  - Key / Shard Router: `simhash_1layer_256bit` (`l_key=1`, **`skip_pos0=True`** mandatory per ADR-003; [ccbg/gates/keymatch.py](../ccbg/gates/keymatch.py), [ccbg/sharding.py](../ccbg/sharding.py)).
  - *(Note: reuse [ccbg/tap_gate.py](../ccbg/tap_gate.py) helpers if comparing `DecoupledTapGate` `content_mask + ABTT-3`.)*

---

## 3. ROCm-Safe 5-Tier Precision Matrix

Implement **deterministic weight-only per-channel / group-128 simulated quantization** (`W4A16`, `W3A16`, supporting both symmetric and asymmetric affine grids) directly in PyTorch `float16`/`float32` — **dequantize weights once onto the frozen base model** before evaluation (bit-reproducible on ROCm `gfx1030`, zero dependency on fragile CUDA-only `bitsandbytes` wheels; optionally cross-check 1 tier against real GGUF/AWQ if available later).

```python
# Per-group (g=128) weight-only fake-quant contract (keep cartridge hooks untouched in FP16):
# asymmetric: scale = (w_max - w_min) / (2^b - 1), zp = round(-w_min / scale)
# w_q = clamp(round(w / scale) + zp, 0, 2^b - 1); w_hat = (w_q - zp) * scale
# Also compare symmetric absmax (optionally clipped at 99.9% percentile).
```

| Tier | Quantization Policy | What It Tests |
|---|---|---|
| **(a) `fp16_base`** | Unquantized FP16 Core (`sdpa` for 3B) | Baseline parity control (`Δ == 0.0` reference) |
| **(b) `uniform_w4`** | All transformer `Linear` layers (`q/k/v/o` + `gate/up/down`) at 4-bit (`g=128`) | Does naive uniform 4-bit work zero-shot? |
| **(c) `uniform_w3`** | All transformer `Linear` layers at 3-bit (`g=128`) | Locate the uniform 3-bit failure cliff |
| **(d) `gsq_mixed_w4` / `gsq_mixed_w3`** | **FP16 Attention** (`q/k/v/o_proj`) + **4-bit or 3-bit MLP** (`gate/up/down_proj`) | GSQ-RCO hypothesis: dense attention sensitivity |
| **(e) `tap_protect_w4` / `tap_protect_w3`** | **FP16 layers `0..max(l_key, l_rel)`** + **4-bit or 3-bit remaining layers** | Pure Gate/router tap-depth protection |

*(Optional extra diagnostic arm: **`gsq_plus_tap_w3`** = FP16 Attention + FP16 layers `0..max(l_key, l_rel)` + 3-bit remaining MLPs.)*

### Optional Gate-Only Recalibration Arm (Fault Isolation)
For any tier where `pool5_auroc`, `ood_key_auroc`, or `prose_fpr` degrades while ungated `eval_em` stays healthy, run a **Gate-only refit** (refit *only* the `~100 KB` `slda_k32` + `simhash_1layer_256bit` bank on the quantized Core, **zero cartridge retraining**, zero payload weight edits). This cleanly separates *calibration drift* from *irreversible payload corruption*.

---

## 4. Metrics & Required Invariants

Log every component independently on each `(model, seed, tier)`:
1. **Cartridge Payload:** `eval_em` (`rel_first` & `ent_first` separately), `eval_mcq` (active domain values only), `eval_bits_gain` vs quantized bare Core, `alias_em`.
2. **Ingress Gate (`slda_k32`):** `pool5_auroc`, `prose_fpr` (must check `L_eval` balanced prose), `in_pass_rate`, `old_world_block_rate`.
3. **Key / Shard Router (`simhash_1layer_256bit`):** `ood_key_auroc` (`skip_pos0=True`), `mean_max_cos_in`, `mean_max_cos_ood`.
4. **Core Integrity & Fluency:** Bare quantized Core `L_eval` PPL (quantization damage alone!), mounted `L_ppl_ratio_ungated`, `L_ppl_ratio_gated`, `delta_kl_prose_gated`, `old_ret` (`OLD_WORLD_POPULAR`).
5. **Hard Invariants:** `max_abs_restore_diff == 0.0` (unmount cartridge → exact match to the *quantized* bare Core logits), `bad_finite == 0`, `disjoint_cal_audit.all_clean == True`.
6. **Statistics:** Exact two-sided McNemar test vs `fp16_base` for `eval_em` / `eval_mcq`; entity-clustered bootstrap 95% CIs (2,000+ reps) for AUROC deltas.

---

## 5. Pre-Registered Go / No-Go Gate & Falsifiers

From [docs/12_FUTURE_RESEARCH_DIRECTIONS.md](12_FUTURE_RESEARCH_DIRECTIONS.md) §8:
- **GO (precision-portable):** At least one mixed-precision 3/4-bit tier retains `eval_em >= 0.90 × FP16`, `pool5_auroc >= 0.95`, `ood_key_auroc >= 0.95`, and `prose_fpr <= 0.02` with **zero cartridge retraining**.
- **Falsifier (uniform quantization sufficient):** Uniform `W4A16` matches GSQ-style mixed precision within `<= 0.02` across all three components (`eval_em`, `pool5_auroc`, `ood_key_auroc`). Escalate to `W3A16` (and optionally `g=64`/`per-channel`) to locate the cliff.
- **Falsifier (payload incompatibility):** `eval_em < 0.60 × FP16` even under FP16 Attention + FP16 layers `0..max(l_key, l_rel)` + Gate-only recalibration → FP16 cartridges must be compiled quantization-aware (QAT) or snapped per bitwidth rather than grafted zero-shot.

---

## 6. Execution Checklist & Hardware Guardrails

1. **Preflight:** Run `python3 -m ccbg status` and `ls -1 scripts/run_exp*.py`. Cache compiled FP16 cartridges under `/mnt/storage/tadej/reasoning-core-cache/exp29/` (never inside the repo).
2. **Design & red-team:** Write brief `docs/exp29_design.md` checking `ccbg-experiment-protocol/redteam_checklist.md` (notably: compare quantized Core + cartridge against *quantized* bare Core, not just FP16 bare Core, for `eval_bits_gain` and `PPLx`).
3. **Unit tests (CPU, fast):** Create `tests/test_exp29_quantized_cores.py` verifying:
   - Exact weight quantization roundtrip (`W16` identity, `W4` has `<= 16` unique levels per group, `W3` has `<= 8` unique levels per group),
   - Attention vs MLP vs layer-index selective masking leaves protected tensors bit-identical,
   - `max_abs_restore_diff == 0.0` on a quantized tiny CausalLM,
   - `skip_pos0=True` enforced on `simhash`.
   ```bash
   HIP_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/pytest -q tests/test_exp29_quantized_cores.py
   ```
4. **Recipe & smoke checks:**
   ```bash
   python3 -m ccbg recipe diff scripts/run_exp29_quantized_cores.py
   HIP_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python scripts/run_exp29_quantized_cores.py --smoke --device cpu
   ```
5. **GPU 1 execution (`RX 6800 XT`, 17.16 GB):**
   - Never touch display GPU 0; never use `bfloat16` on ROCm `gfx1030`.
   - Always use `float16` + `sdpa` for `Qwen2.5-3B` (and check `bad_finite == 0` carefully; fallback to `float32` on `1.5B` if `gfx1030` `fp16` overflows).
   - Check free VRAM `>= 15.5 GB`, serialize via `python3 -m ccbg queue add --label exp29-... -- env PYTHONPATH=. .venv/bin/python -u ...`, and wait with one blocking `python3 -m ccbg queue wait <id>`.
   - Expected runtime: very fast (~10–20 min per model including 1-time FP16 cartridge compile; eval-only tiers take <2 min each).
   - Run individual model/seed jobs in Gemini Helium subagents (`TypeName="self"`, `Model="Gemini Helium (Medium)"`) if preferred. Do not touch other sessions' `pueue` tasks or `ccbg gcp clean`.
