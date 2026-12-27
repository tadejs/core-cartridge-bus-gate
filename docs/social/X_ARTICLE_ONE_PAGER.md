# Core–Cartridge–Bus–Gate (CCBG): Pluggable Memory for Language Models

*Optional X Article cover image:* `docs/social/x_launch/01_hero_ccbg.png`

---

## 1. The Engineering Problem

In software engineering, you would never compile a mutable database straight into a CPU's microcode, deploy it without a schema, and hope it refuses queries for tables that do not exist. Yet that is how we ship most pretrained language models today. Procedural reasoning, syntax, and brittle factual trivia are fused into the same dense matrices.

From a knowledge engineering perspective, that breaks three basic invariants:

- **Auditability:** you cannot inspect a fact sheet to verify what the model is allowed to answer.
- **Revocability:** removing or swapping one world state requires retraining or fragile direct edits.
- **Scoped abstention:** when a fact is absent, the model smoothly confabulates instead of returning an explicit null.

**Core–Cartridge–Bus–Gate (CCBG)** treats pluggable memory as a systems boundary: encode structured knowledge outside the base model, compile it into small reversible patches, and enforce *safety by construction* at runtime.

---

## 2. What Mech Interp Supports (and What Broke)

Before building abstractions, we red-teamed our own mechanistic assumptions across dense `0.5B–1.7B` models. Two tempting claims failed:

1. **Fine-grained MLP "books" do not exist at this scale.** Sparse 10% MLP masks barely isolated single skills (`ddi_top1 = 0.11–0.33`), and 3-seed random 10% masks matched activation-based attribution (`0.954` vs. `0.954–0.957`).
2. **Dense weight erasure is incomplete.** Late-layer channel carving left `86%–94%` of pretrained trivia intact, while hurting cartridge recall on `0.5B`.

What *did* survive strict zero-leakage controls was a much cleaner macro split:

- **Attention Purity Law:** Damping late self-attention (`o_proj`) collapses in-context conflict binding (`C_conf`) by `61%–81%`, whereas damping MLPs on the same layers leaves it nearly untouched (`0%–8%`). Even with `100%` of MLPs deleted, a linear router over attention features still separates DB-lookup prompts (`AUROC = 0.872` on `0.5B`, `0.969` on `1.7B`).
- **Safe Mid-Layer Slot:** Editing early layers (`ℓ/L < 0.15`) damages syntax, and late layers (`ℓ/L > 0.60`) collide with pretrained trivia. A narrow mid-layer band (`ℓ/L ≈ 0.17–0.35`, e.g. `L04–08` in a 24-layer model) absorbs new facts cleanly at `ppl× ≈ 1.00`.

That gives systems engineering a real physical contract: leave attention and the base stack alone, write only to the mid-layer MLP band, and handle refusal in runtime middleware rather than hoping weight pruning erases the past.

---

## 3. CCBG as Knowledge Middleware

To ground experiments without leaking pretrained trivia, we compile a fictional-city dataset (`world_a.ttl`, 12 cities × 2 relations such as `Varia -> league: Boreal`, `banner: amber`, with predicates like `mayor` intentionally absent) into a compact `.pt` cartridge.

![Four Roles, One Unmodified Transformer](x_launch/02_four_blocks_pcb.png)

In software and knowledge-engineering terms, CCBG separates four explicit contracts:

- **Core (Runtime):** The untouched pretrained Transformer. Zero attention weights, norms, or base MLPs change, preserving fluency and rule-following.
- **Cartridge (Compiled Artifact):** Portable `(subject, predicate, object)` triples (RDF Turtle/YAML) are compiled once per profiled model into rank-16 `mlp.down_proj` patches (`~560 KB–1.6 MB` fp16). A `ModelProfile` stores the safe mid-layer band, shared query router (`q_DB`), and a `ModelFingerprint` that rejects mismatched architectures at load time. Mounting follows a scoped lifecycle (`with core.mount(world_a) as session:`) and restores base weights on exit (`≤ 4.2e-7` in fp32; snapshot restore in fp16).
- **Gate (Two-Stage Middleware):** **Ingress** (`g_rel`, `3.5–8 KB`, trained without cartridge entities) detects whether the prompt's relation belongs to the cartridge schema; off-schema prompts (math, code, `Varia's mayor?`) set `γ = 0` pre-write (`ΔKL = 0.000`) and skip any extra forward pass. **Egress** (`q_DB × c_DB`) runs only when Ingress fires, checking bare-vs.-mounted counterfactual shift, activation key match (`K_train`), and output sharpness to abstain (`"I don't know"`) on unseen entities or stale pretrained facts.
- **Bus (Explicit Control Flow):** Single-pass latent edits fail multi-hop composition (`"Boreal cities use silver coins. What coins does Varia use?"`). The Bus turns this into a clean two-pass call: retrieve and verify `"Boreal"` in Pass 1, inject it as plain text, flip `γ ← 0`, and let the untouched Core apply the rule in Pass 2.

Why not just train refusal-SFT LoRA (`exp11`)? On the identical 3-way disjoint split, standard LoRA (`4.3 MB`) blew up prose perplexity (`27.4×`) with `0%` OOD abstention. Even a steel-manned refusal-SFT LoRA still learned surface relation triggers: it hallucinated `"Austral"` for unseen city *Zelvar* (`0%` OOD abstain), hit `1.23×` perplexity, and achieved `0%` hot-swap flip. Counterfactual provenance enforces *causal* ownership, not prompt phrasing.

---

## 4. Evidence Across 5 Checkpoints (0.5B to 8B)

Every model was evaluated on strictly disjoint entity and 3-way template splits (`Train ∩ Cal ∩ Eval = ∅`):

| Model | Layers | Unseen Recall | Fluency (`ppl×`) | 2-Pass Bus (MCQ / auto) | Pretrained Abstain | Gate Calibration (ECE ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | 24L | `100%` | `1.03×` | `1.00 / 0.67` | `97.2%` | `0.113` |
| **Llama-3.2-1B** | 16L | `100%` | `1.05×` | `1.00 / 1.00` | `97.2%` | `0.073` |
| **SmolLM2-1.7B** | 24L | `100%` | `0.99×` | `1.00 / 0.75` | `97.2%` | `0.073` |
| **Llama-3.1-8B** | 32L | `100%` | `1.00×` | `1.00 / 1.00` | `100.0%` | `0.039` |
| **Qwen4-3B Core*** | 36L | `100%` | `1.00×` | `0.875 (= oracle)` | `93.8%` | `0.994 AUROC` |

*\*Extracted from `Qwen/Qwen4-35B-A3B` by Shonu Sengupta (`ParkingSoman`). With a `560 KB` cartridge on `shared_expert.down_proj`, it hits `48/48` unseen recall and matches the bare Core's own oracle ceiling on multi-hop Bus (`0.875`).*

Two scaling behaviors stand out for production design: Global Gate ECE drops `2.9×` from `0.5B` to `8B` (`0.113 → 0.039`), and dynamic partial-DB swaps (`Bare ↔ DB₁ ↔ DB₂ ↔ Bare`) maintain `0.0%` cross-talk between entity halves across all four full models (`79.2%–85.4%` clean bidirectional flip).

---

## 5. Open Boundaries & Try It

- **No latent shortcut for unseen multi-hop:** Adding deep-MLP capacity and Q–V masking (`exp12`) reached at most `0.29` flip, so the 2-pass Bus stays mandatory.
- **No universal 1-pass egress probe:** Single-pass abstention probes (`exp13`) ran `3.1×` faster on `0.5B`, but dropped to `44%` OOD abstention on `SmolLM2-1.7B` (vs. `98%` 2-pass). Keeping 1-pass `g_rel` at Ingress and 2-pass counterfactual checks at Egress gives the right speed/safety split.
- **Scaling past small schemas:** The validated suite covers 24 atomic facts per cartridge; larger knowledge bases are meant to be sharded across multiple cartridges routed by their `g_rel` Ingress filters.

Explore the interactive labs, raw red-team ledger, and four `<2s` CPU toy scripts:

- **Interactive site:** https://core-cartridge-bus-gate.net
- **Code & reports:** https://github.com/tadejs/core-cartridge-bus-gate
