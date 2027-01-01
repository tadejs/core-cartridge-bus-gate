# AGENTS.md — Reasoning Core / CCBG

**CCBG (Core–Cartridge–Bus–Gate)** investigates separating factual knowledge from reasoning in pretrained causal Transformers.
A frozen base model (*Core*) is extended with tiny, reversible low-rank MLP adapters (*Cartridges*) mounted via forward hooks (`restore_diff == 0.0`).
A *Gate* controls ingress/egress abstention so out-of-scope and old-world queries fall back cleanly instead of hallucinating.
A non-terminating *Scoped Memory-Bus* (`HIT / MISS / BYPASS`) supports multi-hop reasoning and shard routing without overwriting core weights.

## Start Every Session
```bash
python3 -m ccbg status
```
Read [docs/STATUS.md](docs/STATUS.md) (handoff state) and [docs/README.md](docs/README.md) (doc index) before starting new work.

## `ccbg/` Module Map
- `ccbg/__init__.py` — Public CCBG package exports.
- `ccbg/__main__.py` — `python3 -m ccbg` entrypoint.
- `ccbg/alignment.py` — Cross-model & cross-tokenizer linear/unembedding alignment and zero-shot gate/sidecar transfer (exp24).
- `ccbg/atlas.py` — Activation Atlas diagnostics (Core vs. DB vs. Conflict vs. Language).
- `ccbg/baselines.py` — Re-export facade over `baselines_common.py`, `baselines_adapters.py` (LoRA/MEMIT/AlphaEdit + CCBG gate), and `baselines_rag.py` (BM25/Dense/RAG counterfactual gate).
- `ccbg/benchmarks.py` — Zero-overlap synthetic benchmarks and multi-token exact scoring.
- `ccbg/bus_controller.py` — Re-export facade over `_bus_common.py`, `ccbg/gates/` (`ingress.py`, `keymatch.py`, `egress.py`), and `ccbg/bus/steer.py`.
- `ccbg/cli.py` — Unified CLI (`smoke`, `queue`, `watch`, `results`, `status`, `recipe`, `lint-bib`, etc.).
- `ccbg/decomposer.py` — Frozen-core query decomposer for implicit multi-hop bus queries (exp18).
- `ccbg/env.py` — Device, dtype, storage-aware HF cache, and model loading utilities.
- `ccbg/exp_common.py` — Shared stdlib-first experiment harness (`make_exp_parser`, checkpoints, atomic JSON, `--smoke`).
- `ccbg/gcp.py` — Spend-capped spot GPU/TPU/CPU launcher for Google Cloud.
- `ccbg/hooks.py` — Model-agnostic forward hook engine for Llama/Qwen/SmolLM CausalLMs.
- `ccbg/library.py` — Battery A circuit atlas and lesion diagnostics.
- `ccbg/micro_jev.py` — System-1 zero-decode-token extreme-sparsity evaluation.
- `ccbg/ood_silence.py` — exp22 OOD-silence regularization and index-free provenance (`K_train = None`).
- `ccbg/operators.py` — Core cartridge compilation (`build_value_masked_kl_mlp_db`), carving, and splicing.
- `ccbg/realworld_benchmarks.py` — Leak-free CounterFact & MQuAKE-CF loaders (exp18).
- `ccbg/recipes.py` — Single source of truth for cartridge training hyperparameters (`ccbg recipe diff`).
- `ccbg/sharding.py` — Multi-cartridge sharded routing, subspace interference, and single-fact revocation.
- `ccbg/sidecar.py` — Reversible parallel & hybrid SwiGLU residual sidecars (`mask_pos0=True`, `restore_diff == 0.0`) (exp24).
- `ccbg/splice.py` — Battery B spliced backbone, two-axis multiplicative uncertainty, and `CoT-BUS`.
- `ccbg/tap_gate.py` — Unpinned, strictly causal 1-pass `DecoupledTapGate` (`l_key < l_rel <= min(L_write)`).

## Canonical Training Recipe
- Default: `canonical` (= `exp22_4f_revkl`, defined in `ccbg/recipes.py`).
- Key settings: `gate_up_down`, `rank=4`, `epochs=24`, `min_steps=450`, `lr=2.5e-3`, `kl_weight=3.5`, `kl_tail_tokens=16`, `cosine_lr=True`, `batch_size=48`, `train_frames=4`, `ood_silence_weight=0.0`, `ood_kl_weight=0.25` (reverse KL, 0 KB index).
- Always pass `--recipe` via `ccbg.recipes.add_recipe_args()` and check drift with `ccbg recipe diff <path>`.

## Gate & Tap-Depth Status (Provisional)
- `exp21` decoupled tap gate (`ccbg/tap_gate.py`, `DecoupledTapGate`) is the **provisional** leading candidate for `early_mid` / `late_mid` bands using `content_mask + ABTT-3`.
- `PreBandIngressGate`, `LocalMidBandEgress`, and `KeyMatchCausalGate` live in `ccbg/bus_controller.py`.
- `exp21` Phases 1–3 are **complete** (Phase 1: 5/5 models, Phase 2: 4/5 models, Phase 3: 2/2 models; two ROCm `gfx1030` `fp16` exclusions documented); see [docs/15_lab_report_09_decoupled_causal_tap_depths.md](docs/15_lab_report_09_decoupled_causal_tap_depths.md) and [reports/exp21_handoff.md](reports/exp21_handoff.md).

## Environment & GPU Rules
- Local ROCm interpreter: `.venv/bin/python` (do **not** run plain `uv sync`; it overwrites ROCm `torch` with PyPI CUDA wheels).
- Always pin GPU 1 (never touch display GPU 0):
  ```bash
  unset ROCR_VISIBLE_DEVICES; export HIP_VISIBLE_DEVICES=1
  ```
- Verify free VRAM `>= 15.5 GB` before launching GPU 1 jobs (`torch.cuda.mem_get_info(0)`).
- **Never use `bfloat16` on ROCm `gfx1030`** (use `float16` or `float32`).
- In tests and worktrees, prepend `PYTHONPATH=.` (editable install may point to the main repo).

## Ignored / Frozen Directories
Presentation, archived, and notebook trees are listed in `.ignore` and `.geminiignore` (do not delete or treat as live code/specs):
`site/`, `paper/`, `docs/social/`, `colab/`, `notebooks/`, `reports/archive/`, `docs/archive/`, `scripts/archive/`.
