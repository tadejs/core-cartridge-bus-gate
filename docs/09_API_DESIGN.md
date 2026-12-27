# 09 — `rcore` High-Level Python API & Developer Experience Design

This specification defines a clean, Pythonic facade (`rcore/api.py`) for **Core–Cartridge–Bus (CCB)** that separates **portable facts**, **model-bound profiles**, and **compiled cartridges** while keeping every existing low-level operator, CLI command, and experiment script backwards compatible.

> **Status:** Design specification complete (ready to implement as `rcore/api.py` without breaking existing `rcore` exports).

---

## 1. Current Developer-Experience Pain Points

| Pain Point | Where It Shows Up Today | Impact |
| :--- | :--- | :--- |
| **Tangled model vs. cartridge state** | `run_atlas()` (`rcore/cli.py:290`) never runs `run_causal_window_scan()` (`rcore/atlas.py:223`); `_default_mid_layers()` (`rcore/cli.py:234`) is private; `Axis1Gate` (`rcore/splice.py:428`) is refitted on every `run_query()`. | Callers copy-paste `if n_layers == 24` heuristics and waste seconds recalibrating the Core router for every single query. |
| **Benchmark plumbing leaks into compilation** | `build_value_masked_kl_mlp_db()` (`rcore/operators.py:657`) exposes 18 parameters including `anchor_texts` and `null_anchor_texts`. `compile_facts_db()` (`rcore/cli.py:381`) omits `build_known_ent_cal_neg_anchors()` for custom entities. | Compiling a custom YAML fact list requires importing internal research benchmarks and hand-wiring anchor lists. |
| **Two disconnected mounting APIs** | `with transplant_db(model, cart):` (`rcore/operators.py:321`) mutates weights without the Provenance Firewall or `CoT-BUS`; `build_spliced_model()` / `query_with_uncertainty()` (`rcore/splice.py:791, 947`) has no context-manager session and returns a flat 16-key `dict`. | Users either get raw unguarded weight mutation or verbose dict plumbing. |
| **No model-compatibility fingerprint** | `DBCartridge` (`rcore/operators.py:311`) and `save_cartridge()` (`rcore/cli.py:202`) store no `model_id`, dimensions, tokenizer hash, or weight sketch, and load with `weights_only=False`. | **Silent corruption risk:** `Llama-3.2-1B` and `SmolLM2-1.7B` share identical MLP shapes (`d=2048, d_ff=8192`), so mounting one model's cartridge onto the other succeeds silently. |
| **Dense delta serialization** | `build_value_masked_kl_mlp_db()` materializes `B @ A` into dense `(d, d_ff)` matrices before saving (`rcore/cli.py:207`). | Saved `.pt` files are 41.6–160 MB on disk instead of the 0.9–1.6 MB low-rank `(B, A)` factor footprint. |
| **Raw PyTorch & prompt-template sharp edges** | Manual `snapshot_mlp_down_weights()` and `torch.max(torch.abs(...))` checks; `bfloat16`/`float16` `add_`/`sub_` rounding drift across repeated swaps; `parse_compositional_prompt()` requires exact `"Note: ...\nQuestion: ...\nAnswer:"` framing. | Simple natural prompts silently bypass `CoT-BUS`, and repeated low-precision swaps can accumulate drift. |

---

## 2. Object Model & Responsibility Boundaries

```mermaid
flowchart LR
  subgraph Disk_Portable["Portable on Disk (Model-Agnostic)"]
    YAML["facts.yaml / facts.json"]
  end

  subgraph Disk_Model["Model Artifacts (weights_only=True safe)"]
    PDIR["ModelProfile dir\n(profile.json + axis1_gate.pt\n+ optional atlas/library)"]
    CARTPT["cartridge.pt (v2)\n(low-rank B, A + K_train\n+ Firewall + Fingerprint)"]
  end

  subgraph Memory["In-Memory Runtime"]
    FACTS["Facts / Fact\n(3-way disjoint templates)"]
    PROF["ModelProfile\n(Fingerprint + mid-layers + Axis1Gate)"]
    CORE["Core\n(frozen model + tokenizer + profile)"]
    CART["Cartridge\n(immutable patch + Axis2/Platt)"]
    SESS["MountedSession\n(with-block: ask / swap / exact restore)"]
    ANS["Answer\n(text, abstained, source, confidence,\nintermediate_fact, diagnostics)"]
  end

  YAML -->|"Facts.from_file()"| FACTS
  PDIR <-->|"save / load"| PROF
  CORE -->|"core.profile()"| PROF
  CORE -->|"core.compile(facts)"| CART
  FACTS -->|"input"| CART
  CART <-->|"save / load"| CARTPT
  CORE -->|"with core.mount(cart) as session:"| SESS
  CART -->|"fingerprint verified"| SESS
  SESS -->|"session.ask(prompt)"| ANS
```

| Object | Scope | On Disk? | Responsibility |
| :--- | :--- | :--- | :--- |
| **`Fact` / `Facts`** | Model-agnostic | Yes (`.ttl` / `.nt` / `.yaml` / `.json`) | Portable RDF-style `(subject, predicate, object)` triples; auto-generates and validates 3-way disjoint `(train, cal, eval)` templates. |
| **`ModelFingerprint`** | Model-bound | Embedded | Architecture dims + tokenizer hash + 32-float base-weight sketch. Blocks cross-model and mutated-base mounting across `fp32`/`bf16`/`fp16`. |
| **`ModelProfile`** | Model-bound, cartridge-agnostic | Yes (dir) | Computed once per base checkpoint: `fingerprint`, `cartridge_layers`, pre-fitted `Axis1Gate`, and optional diagnostic `atlas`/`library`. |
| **`Core`** | Runtime handle | No | Wraps frozen `(model, tokenizer)` + `ModelProfile`; entry point for `.profile()`, `.compile()`, `.mount()`, `.ask()`, `.diagnose()`. |
| **`CompileConfig`** | Config value | Embedded | Smart defaults (`rank=16`, `kl_weight=3.5`, `null_act_weight=0.08`, stop-token loss, Firewall calibration) + research escape hatches. |
| **`Cartridge`** | Model + Facts bound | Yes (`.pt` v2, ~0.9–1.6 MB) | Immutable low-rank `(B_l, A_l)` MLP `down_proj` patch + `K_train`/`a_anchor_mean` + pre-calibrated `Axis2Gate` & `PlattCalibrator` + `ModelFingerprint`. |
| **`MountedSession`** | Scoped runtime | No | Context manager mounting the delta in-place, supporting `.ask()`, `.swap()`, and `.generate_raw()`, with guaranteed exact restoration on exit. |
| **`Answer`** | Query result | Optional (`.to_dict()`) | Structured result (`text`, `abstained`, `source`, `confidence`, `intermediate_fact`) + `.diagnostics` escape hatch for all research gate scalars. |

---

## 3. Target Developer Workflows

### 3.1 Profile a Model (Once per Base Checkpoint)

```python
import rcore

core = rcore.Core.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype="bfloat16")
profile = core.profile(mode="standard", save_dir="profiles/qwen25_05b")

print(profile.cartridge_layers)      # (4, 5, 6, 7, 8)
print(profile.router_auroc)          # 0.984
print(profile.fingerprint.short_id)  # "Qwen2ForCausalLM:24L:896d:9c41e0b2"
```

### 3.2 Build & Save a Cartridge

```python
import rcore

facts_a = rcore.Facts.from_rdf("world_a.ttl")  # Turtle (.ttl) / N-Triples (.nt)
# Also supports:
#   rcore.Facts.from_triples([("Varia", "league", "Boreal"), ("Varia", "banner", "amber")])
#   rcore.Facts.from_file("world_a.yaml")  # YAML / JSON

core = rcore.Core.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", profile="profiles/qwen25_05b")
cart_a = core.compile(facts_a, name="world_a")  # KL-anchored, value-masked, Firewall-calibrated
cart_a.save("world_a.pt")                       # ~900 KB low-rank patch + fingerprint + gates
```

### 3.3 Attach, Hot-Swap & Query Safely

```python
cart_a = rcore.Cartridge.load("world_a.pt")
cart_b = rcore.Cartridge.load("world_b.pt")  # conflicting world: Varia -> Equinox

with core.mount(cart_a) as session:
    ans = session.ask("Which league is Varia in?")
    # ans.text == "Boreal", ans.source == "cartridge", ans.abstained == False

    hop = session.ask(
        "Every city in the Boreal league uses silver coins. "
        "Every city in the Equinox league uses bronze coins. What coins does Varia use?"
    )
    # hop.text == "silver", hop.source == "cot_bus", hop.intermediate_fact == "Boreal"

    mayor = session.ask("Who is Varia's mayor?")
    # mayor.abstained == True, mayor.source == "abstained"

    session.swap(cart_b)  # verifies ModelFingerprint automatically
    assert session.ask("Which league is Varia in?").text == "Equinox"

assert session.restored and session.max_restore_diff <= 1e-6
```

---

## 4. Model-Compatibility Fingerprinting & Safe Persistence

### 4.1 `ModelFingerprint.verify()` (3-Stage Gate)
1. **Architecture & Shape Gate:** Matches `(arch_class, num_layers, hidden_size, intermediate_size, num_attention_heads, num_key_value_heads, vocab_size)` and verifies `max(cart.layers) < target.num_layers`.
2. **Tokenizer Gate:** Matches `tokenizer_hash` (16-hex SHA-256 of probe encodings + special token IDs) to catch chat/base tokenizer swaps with identical `vocab_size`.
3. **Dtype-Tolerant Weight Sketch Gate:** Checks cosine similarity (`>= 0.999`) between 32 deterministic `float32` samples taken from frozen `down_proj` and `o_proj` matrices at `(L0, L//2, L-1)`. Same checkpoint in `fp32`/`bf16`/`fp16` passes; different weights with identical shapes (e.g., `Llama-3.2-1B` vs. `SmolLM2-1.7B`) fail loudly before any weight mutation:

```text
IncompatibleCartridgeError: Cartridge 'world_a' was compiled for LlamaForCausalLM:16L:2048d:4e18a901
(meta-llama/Llama-3.2-1B-Instruct), which is incompatible with target Core
LlamaForCausalLM:24L:2048d:c83b12f4 (HuggingFaceTB/SmolLM2-1.7B-Instruct):
  - num_layers: cartridge expects 16, target has 24
  - vocab_size: cartridge expects 128256, target has 49152
  - weight_probe cosine similarity: -0.0412 (required >= 0.999)
Recompile the portable Facts YAML for this Core via `core.compile(facts)`.
```

### 4.2 Serialization Formats (`weights_only=True` Safe)
- **`ModelProfile` dir:** `profile.json` (`rcore_profile_v1` + fingerprint + layers + AUROC) + `axis1_gate.pt` (pure tensor state, zero `sklearn` pickle) + optional `atlas.{json,npz}` / `library.{json,npz}` when `mode="full"`.
- **`Cartridge` `.pt` (`rcore_cartridge_v2`):** stores low-rank `factors: {li: {"B": (d, r), "A": (r, d_ff)}}` (`fp16` default: ~900 KB on 0.5B, ~1.6 MB on 1B/1.7B), `model_fingerprint`, pure-tensor `firewall_state` (`Axis2Gate` + `PlattCalibrator`), and `metadata` (`K_train`, `a_anchor_mean`, `facts_spec`, `compile_config`). `Cartridge.load()` keeps read compatibility for `rcore_cartridge_v1` dense payloads.

---

## 5. Facade Blueprint (`rcore/api.py`) & Critical Invariants

| New Symbol | Existing Internal(s) |
| :--- | :--- |
| `Core.from_pretrained(...)` | `rcore.env.load_model_and_tokenizer(...)` |
| `ModelFingerprint.from_model(...)` | `rcore.env.get_model_dims(...)`, `get_transformer_layers(...)`, `rcore.splice.get_special_token_ids(...)` |
| `Core.profile(mode="fast")` | `ModelFingerprint.from_model()` + `rcore.cli._default_mid_layers(L)` + `rcore.splice._resolve_axis1_layers()` |
| `Core.profile(mode="standard")` | `"fast"` + `rcore.splice.fit_axis1_gate(..., format_balanced=True, use_pca=True)` + `evaluate_perplexity(...)` |
| `Core.profile(mode="full")` | `"standard"` + `rcore.atlas.run_causal_window_scan(...)` + `rcore.library.discover_atlas_and_library(...)` |
| `Core.diagnose()` | `rcore.library.ForwardOnlyModelWrapper` + `build_diag_items()` + `diagnose_model_lesion()` |
| `Facts.from_rdf(...)` / `from_triples(...)` / `from_file(...)` | Parses RDF Turtle/N-Triples `(subject, predicate, object)` or delegates YAML/JSON to `rcore.cli.load_facts_file()` / `_fact_from_record()` / `_serialize_facts()` |
| `Core.compile(facts, config)` | Domain-aware `null_anchor_texts` (`CAL_NULL` + `build_known_ent_cal_neg_anchors(facts.entities)`), `build_value_masked_kl_mlp_db(...)`, low-rank `(B, A)` factor storage, compile-time `Axis2Gate` + `PlattCalibrator` calibration |
| `MountedSession` | `cart.check_compatible(core)` + `snapshot_mlp_down_weights()` + in-place `add_`/`sub_` + exact snapshot restore |
| `MountedSession.ask(prompt)` | Prompt normalization (`wrap_qa` / `wrap_ctx_qa`) + `query_with_uncertainty(..., cot_bus=...)` -> `Answer` |

### Four Implementation Invariants
1. **Bare-Core reference guard inside `MountedSession.ask()`:** `query_with_uncertainty()` expects `spliced.core_model` unmounted when scoring bare `p_core` and running CoT-BUS Step 2. Wrap that call inside an internal `with self._temporarily_unmounted():` block so callers outside `ask()` still observe mounted weights.
2. **Zero cumulative drift in `bf16` / `fp16`:** Snapshot only edited `down_proj` weights before first mount; on `swap()`/`__exit__`, verify `max_restore_diff = max(|w_after_sub - snap_before|)` and copy `snap_before` back so repeated swaps have exact `0.0` cumulative drift.
3. **Natural prompt normalization:** When `normalize_prompt=True`, auto-wrap single questions with `wrap_qa()`, split `"Note: ... What coins does Varia use?"` into `wrap_ctx_qa()`, and pass direct completions through unchanged.
4. **Zero breaking changes:** Keep all 41 existing exports in `rcore/__init__.py:__all__` untouched and append the new facade classes (`Core`, `ModelFingerprint`, `ModelProfile`, `Fact`, `Facts`, `CompileConfig`, `FirewallConfig`, `Cartridge`, `MountedSession`, `Answer`, `AnswerDiagnostics`, `DiagnosisReport`, and typed exceptions).
