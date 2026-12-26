# BLB Reasoning Core — Runnable Toy Examples

Four short, self-contained (<120 lines each) scripts demonstrating the core operators of **Backbone-Library-Bus (BLB) Theory v3**.

Every script supports two modes:
- **`--toy`**: Instant (<2 seconds) CPU run on a zero-download 6-layer PyTorch `ToyCausalLM` so you can inspect the exact API, tensor flow, and invariants immediately.
- **Real LLM mode** (default `--model Qwen/Qwen2.5-0.5B-Instruct`, also works with `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `meta-llama/Llama-3.2-1B-Instruct`, `google/gemma-2-2b-it`, etc. via `--device auto --dtype float32|bfloat16`).

---

## Examples

| # | Script | What It Demonstrates | Instant `--toy` Command |
|---|---|---|---|
| 1 | [01_toy_synthetic_db_hotswap.py](01_toy_synthetic_db_hotswap.py) | Compile conflicting World A & World B DB cartridges strictly on `train_qa_prompts` (with `\n` stop-token supervision), hot-swap `Bare -> +DB_A -> +DB_B -> Bare`, and verify `max_restore_diff <= 1e-6`. | `python examples/01_toy_synthetic_db_hotswap.py --toy` |
| 2 | [02_toy_uncertainty_abstention.py](02_toy_uncertainty_abstention.py) | 6-Pool Cartridge-Provenance Firewall (`U = q_DB * (1 - Gate2A * Gate2B)` with CAL-calibrated `g_top1_floor`, EOS masking, format-balanced PCA `Axis1Gate`, and real `scale=0.0` bare scoring). | `python examples/02_toy_uncertainty_abstention.py --toy` |
| 3 | [03_toy_cot_bus_multihop.py](03_toy_cot_bus_multihop.py) | Direct 1-pass latent multi-hop gap vs **Zero-Oracle CoT-BUS** (`query_with_uncertainty(..., cot_bus='auto')`, prompt-only parsing with zero caller entity/relation/candidates) + OOD abstention. | `python examples/03_toy_cot_bus_multihop.py --toy` |
| 4 | [04_toy_circuit_atlas_and_lesion.py](04_toy_circuit_atlas_and_lesion.py) | Build `ModelAtlas` + `CircuitLibrary`, enforce strict `ForwardOnlyModelWrapper` access, and localize Healthy vs MLP vs Attention vs Simultaneous MLP+Attn (`both`) lesions. | `python examples/04_toy_circuit_atlas_and_lesion.py --toy` |

---

## Matching `rcore` CLI One-Liners

You can also run the same workflows directly via `python -m rcore` (or `rcore` after `pip install -e .`):

```bash
# 1. Build a ModelAtlas + CircuitLibrary
python -m rcore atlas --model Qwen/Qwen2.5-0.5B-Instruct --out-dir reports/artifacts/my_atlas

# 2. Run strict forward-only lesion diagnosis
python -m rcore diagnose --model Qwen/Qwen2.5-0.5B-Instruct \
  --atlas reports/artifacts/my_atlas/atlas.json --library reports/artifacts/my_atlas/library.json

# 3. Compile your own JSON or YAML facts into a reversible MLP DB cartridge
python -m rcore compile-db --model Qwen/Qwen2.5-0.5B-Instruct \
  --facts my_facts.yaml --out my_world.pt --name my_world

# 4. Query with Two-Axis Uncertainty & Zero-Oracle CoT-BUS
python -m rcore query --model Qwen/Qwen2.5-0.5B-Instruct \
  --cartridge my_world.pt --cot-bus auto \
  --prompt "Question: Which league is Varia in?\nAnswer:"

# 5. Reversible hot-swap with <= 1e-6 weight restoration verification
python -m rcore swap --model Qwen/Qwen2.5-0.5B-Instruct \
  --cart-a world_a.pt --cart-b world_b.pt \
  --prompt "Question: Which league is Varia in?\nAnswer:"
```
