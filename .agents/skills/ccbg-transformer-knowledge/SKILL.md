---
name: ccbg-transformer-knowledge
description: >-
  Work with the Core–Cartridge–Bus–Gate (CCBG) framework (`ccbg/` CLI & Python API)
  and navigate factual, procedural, and relational knowledge representations in
  pretrained causal Transformers. Use when profiling models, building or swapping
  low-rank MLP fact cartridges, calibrating Ingress (`g_rel`) or Egress (`q_DB x c_DB`)
  gates, diagnosing layer faults, designing mechanistic interpretability experiments,
  or red-teaming cartridge/LoRA evaluation scripts.
---

# CCBG & Transformer Knowledge-Space Navigation

Operational guide for inspecting, editing, gating, and auditing factual memory in frozen causal Transformers using **Core–Cartridge–Bus–Gate (CCBG)**.

For formal equations, diagnostic laws, and layer-band tables, read [navigation_map.md](./references/navigation_map.md).
Before trusting any benchmark or launching a long sweep, run through [redteam_checklist.md](./references/redteam_checklist.md).

## 1. Map of Transformer Knowledge Space

Orient every intervention around four empirical structural laws:

1. **Depth Band Partitioning (`ℓ / L`):**
   - **Early (`ℓ/L < 0.15`):** Syntax and tokenization floor. Never write fact deltas here.
   - **Mid (`ℓ/L ≈ 0.17–0.35`):** Safe **Cartridge slot** on mid-band MLP projections — **`gate_up_down` default (`gate_proj + up_proj + down_proj`, 0% attention touched)**, or `shared_expert.down_proj` on stripped MoE cores (`up_down` / `down_only` selectable via `--arch`). Default bands: `L02–06` (16L), `L04–08` (24L), `L06–10` (32L), `L06–12` (36L Core).
   - **Exp15 minimal3k iso-param proof (`Qwen2.5-0.5B`, `N=3,072`, `518,400` params = `1.01 MB` fp16):** `gate_up_down (r=6)` wins decisively over `down_only (r=18)`: **`0.686` vs `0.211` unseen recall (+47.6 pp, `3.25×`)**, `1.0065×` ungated prose `ppl×` (vs `1.033×`), `0.224` per-matrix `‖ΔW‖/‖W‖` (vs `0.412`), `0.0` exact restore diff, and `0%` attention mutation.
   - **Late (`ℓ/L > 0.60`):** Dense pretrained factual superposition. Editing here incurs a `1.28×–1.83×` perplexity tax and fights pretrained trivia.
2. **Attention Purity Law (`Π_B(op(M)) = Π_B(M)`):**
   - Keep **100% of self-attention weights frozen** when writing facts. Attention heads carry in-context override (`C_conf`) and fast epistemic routing (`0-decode`). Damping `o_proj` collapses `C_conf` (`0.19–0.42`), while damping `down_proj` preserves `0.94–1.00`.
3. **Address vs. Contents:**
   - Low-rank probes and DAS rotations (e.g., `~8-D` factual-vs-reasoning subspace) locate a regime's **address** — erasing them preserves fluency (`ppl× ≈ 1.04–1.15`). Projecting *onto* that low-rank subspace explodes perplexity (`32–115×`), proving the **contents** live in the high-dimensional complement.
4. **Deferred Binding & Multi-Hop Separation:**
   - Causal Transformers handle relation-first (`{rel} ... {ent}`) and entity-first (`{ent} ... {rel}`) prompts asymmetrically. Unidirectional training collapses the unseen order even on dense updates, and entity-only keys bleed onto unstored predicates (`21%–93%`). Solve both with **mixed-order training** + a **`3.5–8 KB` `g_rel` ingress gate**.
   - Single-pass mid-layer deltas do **not** reliably compose with unseen prompt rules (even deep MLPs plateau at `0.00–0.54` bidirectional flip). Keep the **2-Pass Bus** (`Pass 1: γ = g_rel` retrieve → `Pass 2: γ = 0` clean Core deduction).

## 2. Core CCBG Workflow

### CLI (`python -m ccbg`)
```bash
# 1. Profile once per checkpoint (safe mid-band, healthy Gain-Drop baseline, circuit library)
python -m ccbg atlas --model <hf_id> --out-dir profiles/<tag>

# 2. Forward-only fault localization (zero weight reads)
python -m ccbg diagnose --model <hf_id> --atlas profiles/<tag>/atlas.json --library profiles/<tag>/library.json

# 3. Compile portable JSON/YAML facts into a model-bound .pt cartridge
python -m ccbg compile-db --model <hf_id> --facts world.yaml --out world.pt --name world

# 4. Query with two-stage Gate + zero-oracle 2-pass Bus
python -m ccbg query --model <hf_id> --cartridge world.pt --cot-bus auto --prompt "Question: ...\nAnswer:"

# 5. Reversible hot-swap with restoration diff check (<= 1e-6 in fp32)
python -m ccbg swap --model <hf_id> --cart-a world_a.pt --cart-b world_b.pt --prompt "Question: ...\nAnswer:"
```

### Python API Entry Points
Before reading any of these modules, run `python3 -m ccbg context-pack --modules operators,splice` (signatures +
line numbers) or `python3 -m ccbg context-pack --symbol <name>` and read only the needed line range.
- `ccbg.operators`: `build_value_masked_kl_mlp_db`, `transplant_db`, `snapshot_mlp_down_weights`, `restore_mlp_down_weights`, `carve_core`, `DBCartridge`.
- `ccbg.splice`: `fit_axis1_gate`, `build_spliced_model`, `query_with_uncertainty`, `parse_compositional_prompt`.
- `ccbg.library`: `build_model_atlas`, `build_circuit_library`, `diagnose_model_lesion`, `ForwardOnlyModelWrapper`.
- `ccbg.benchmarks`: `AtomicFact`, `build_all_benchmarks`, `audit_zero_overlap`, `wrap_qa`, `wrap_ctx_qa`.

## 3. Proven Cartridge & Gate Training Recipe

Hyper-parameters live in `ccbg/recipes.py` (`python3 -m ccbg recipe show canonical`). Note that
`canonical` = latest validated runs (exp22 4-frame + reverse-KL OOD silence; needs `recipe.ood_kwargs`). `build_value_masked_kl_mlp_db` itself defaults to `kl_weight=2.5, epochs=14`, which differs from the canonical
`3.5 / 10`. Always pass `**recipe.build_kwargs()` and log `recipe.record()`; check scripts with
`python3 -m ccbg recipe diff scripts/<exp>.py`.

1. **Templates (3-Way Disjoint, Balanced Word Order):** Keep `train_qas`, `cal_qas`, and `eval_qas` strictly disjoint. Include equal relation-first and entity-first phrasing in **both** `train_qas` and `cal_qas`.
2. **Objective:**
   - **Value-masked CE** on `" " + value + "\n"` only (stops prompt memorization).
   - **Last-16-token KL anchor** (`F.kl_div(..., reduction="batchmean") / float(k_lp.shape[1])`) over general prose **plus all reasoning subtypes** (prevent prior drift away from digits/uppercase).
   - **Negative-relation suppression** on stratified `(known_entity, unstored_rel)` + `CAL_NULL` anchors (always retain all `CAL_NULL` items before capping).
3. **Optimization:** `weight_decay=0.0`, pure `rsLoRA` scaling `sqrt(16 / r) / sqrt(#projs)` (with `gate_up_down` default = `gate_proj + up_proj + down_proj` and pre-MLP residual `K_train` of dim `d`, `5.4×` smaller than `d_ff` and invariant to key-projection edits; `--arch down_only` keeps `mlp_act` dim `d_ff` for legacy compatibility), `batch_size_eff=48` (use `micro_batch_size` + gradient accumulation when VRAM-limited), `min_steps ≥ 400` so low-rank `B=0` initializations escape the cold-start saddle.
4. **Ingress Gate (`g_rel`, `3.5–8 KB` fp16):**
   - Extract `[h_{l_pre}; h_{l_mid}]` on `CAL_NULL` entities only (zero `in_ents`, zero held-out eval predicates/templates).
   - Use **identical template frames** for positive (stored) and negative (`cal_neg`) relations so the probe cannot cheat on phrasing syntax.
   - Fit `StandardScaler + LogisticRegression(C=0.05, class_weight="balanced")`.
   - Calibrate the logit boundary **out-of-template** on disjoint `cal_qas`: `tau_g_logit = neg_p95 + 0.25 * max(0, pos_p05 - neg_p95)`.
5. **Egress Gate (`q_DB × c_DB`):**
   - `q_DB` (shared in `ModelProfile`, `~0.9–1.8 MB`): format-balanced PCA + LogReg separating factual queries from math/logic.
   - `c_DB` (`Gate 2A` bare-vs-spliced EOS-masked logit shift + `s_key` × `Gate 2B` margin/entropy): calibrated on balanced `cal_qas` + negative pools (including completion-format negatives for `OLD_WORLD_COMPLETION`).

## 4. Mandatory Smoke & Hardware Safety Checks

Before any multi-run sweep:
1. **ROCm / Multi-GPU Guardrails:**
   - Never run compute on a display GPU. Pin headless GPU with `HIP_VISIBLE_DEVICES=1` **alone** (do not also set `ROCR_VISIBLE_DEVICES`).
   - Never use `bfloat16` on ROCm `gfx1030` (LLVM `fdot2.bf16` bug); use `float32` (or `float16` where validated). Use `bfloat16` on NVIDIA Ada/Ampere+ (`sm_80+`).
   - Store weight snapshots on CPU (`.detach().cpu().clone()`), run sequential backward (`ce.backward()` then `aux_loss.backward()` with `use_cache=False`), and avoid `emb.weight.requires_grad_(True)` (use detached `inputs_embeds.requires_grad_(True)`).
   - Keep large caches off `/`: set `HF_HOME` and `TMPDIR` to bulk storage.
2. **Smoke Assertions (2-run quick check must pass all):**
   - `nan_grad_skips == 0` and `max_abs_restore_diff <= 1e-6` (`fp32`).
   - Both `unseen_open_rel_first` and `unseen_open_ent_first` populated and non-collapsed (`unseen_gated <= unseen_open_on_slice`).
   - `g_rel_auroc_in_vs_uns >= 0.95`, `g_rel_pass_rate_in >= 0.85`, `g_rel_block_rate_uns >= 0.90`.
   - Disjoint `k_train`: `mean_max_cos_in < 0.9999` (confirms zero self-match leakage).
   - Exact `effective_rank_mean <= rank` (via thin-QR SVD for all ranks, dense via full SVD).
   - Axis-2 ungated AUROCs logged alongside gated AUROCs to separate ingress vs. egress failures.

3. **Run it mechanically:** `python3 -m ccbg smoke scripts/<exp>.py --require-key <metric>` (auto-adds `--smoke`;
   checks exit code, NaN/Inf, `restore_diff`, wall time, RSS). Then queue the sweep locally with
   `pq gpu -l <label> -- env HF_HOME=/mnt/storage/tadej/reasoning-core-cache/hf .venv/bin/python -u scripts/<exp>.py ...`
   and wait with `pq wait <id> --tail 40` (per the global `compute-pueue` skill).
   The process rules are in the `ccbg-experiment-protocol` skill.
