# Future Research Directions & Roadmap (CCBG)

This roadmap captures both the **next-generation CCBG architecture and scaling tracks** (capacity ceiling, sharded multi-cartridge routing, universal composable cartridges, and decoupled tap depths) and **two standalone research spinoffs** that emerged during the Core–Cartridge–Bus–Gate (CCBG) workstream. Separating them from the core v3/v4 runtime spec keeps the main CCBG documentation focused while preserving verified seed results, exact file pointers, architectural invariants, and concrete milestone-gated project plans.

| # | Track | Kind | Target Output / Milestone |
| :---: | :--- | :--- | :--- |
| **1** | **Low-Dimensional Causal Subspaces & Address-vs.-Contents** | Standalone MI study | Multi-template DAS & rank-gap paper |
| **2** | **Forward-Only Transformer Diagnostic & Circuit-Atlas Toolkit** | Standalone systems paper | *"Transformer MRI: A Forward-Only Fault Atlas"* |
| **3** | **Cartridge Capacity Ceiling: Under-Training vs. Entity-Key Collision** | CCBG scaling follow-up | `exp15` / `exp20` capacity ceiling controls |
| **4** | **Multi-Cartridge Composition & Sharded Routing** | CCBG composition workstream | `exp19` sharded multi-cartridge routing & revocation |
| **5** | **Universal, Composable "Lego" Cartridges (Plato's Key + Chip-Select Backplane)** | Next-gen CCBG architecture | Phases 0–4 (`exp19`–`exp22`) |
| **6** | **Decoupled Causal Tap Depths (`l_key < l_rel < L_write`)** | CCBG gating & sharding upgrade | 1-pass decoupled-tap ablation & multi-shard routing |
| **7** | **Orthogonal Adapter Composition: Attention-Behavior ⊕ MLP-Fact Grafting (`Caveling-2-Mini` duality)** | CCBG composition follow-up | `Δ_Attn ⊥ Δ_MLP` & Gate layer-depth invariance ablation |
| **8** | **Precision-Portable Cartridges: FP16 Cartridge + Gate on Quantized Cores (`GSQ-RCO`)** | CCBG systems deployment | `W4A16` / `W3A16` / mixed-precision zero-shot graft & Gate fragility test |

---

## 1. Low-Dimensional Causal Subspaces & the Address-vs.-Contents Principle

### Provenance & Motivation
During early exploration of semantic ontologies (`exp05`) and subspace-based memory erasure (`exp02` / `exp06`), we found two related geometric phenomena that belong in a standalone mechanistic interpretability study rather than inside the CCBG runtime spec:
1. Binary taxonomic inheritance can be causally swapped inside an **8-dimensional rotated subspace** even when static geometry looks completely flat.
2. Linear probes locate a low-rank **routing address** for a regime, **not** its high-dimensional computational **contents**.

Neither finding is used by `core.compile()` or the Gate, and documenting them alongside CCBG risks confusing readers into thinking CCBG runs Distributed Alignment Search (DAS) or subspace projection at inference time.

### Verified Seed Results
- **8-D DAS Taxonomy Interchange (`exp05`):**
  - Reports: [exp05_ontology_das_qwen25_05b_L18.json](file:///home/tadej/workspace/reasoning-core/reports/exp05_ontology_das_qwen25_05b_L18.json), [exp05_ontology_das_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core/reports/exp05_ontology_das_smollm2_1p7b.json)
  - Setup: 30-leaf, 3-level `isA` taxonomy (`animal → mammal/bird/fish`; `object → vehicle/tool/fruit`). Orthonormal basis $Q \in \mathbb{R}^{d \times 8}$ learned at `L18` with counterfactual subspace interchange:
    $$h_{\text{intervene}} = h_{\text{base}} + Q Q^\top (h_{\text{src}} - h_{\text{base}})$$
  - Result:
    - Static whitened cosine vs. tree distance **fails across all 24 layers**: Spearman `ρ = −0.096` (`Qwen2.5-0.5B`, `d = 896`) and `ρ = −0.060` (`SmolLM2-1.7B`, `d = 2048`).
    - Learned 8-D DAS at `L18` (`0.89%` of stream on `0.5B`, `0.39%` on `1.7B`) flips root `isA` inheritance on **`100%` (12/12) of unseen leaves** (`IIAcc = 1.000`).
    - Controls: random 8-D rotation at `L18` scores `0.000`; learned 8-D DAS at `L0` (before attention binds subject/category) scores `0.000` held-out (`loss = 1.623`).
- **Address-vs.-Contents Asymmetry (`exp02` / `exp06`):**
  - Reports: [exp02_formalisms_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp02_formalisms_qwen25_05b.json), [exp02_formalisms_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core/reports/exp02_formalisms_smollm2_1p7b.json)
  - Orthogonal DB subspace subtraction on MLP output weights:
    $$W_{\text{down}}^{(\ell)} \leftarrow \left(I - \tau_{\text{erase}}\, U_{\text{DB}}^{(\ell)} {U_{\text{DB}}^{(\ell)}}^\top\right) W_{\text{down}}^{(\ell)}$$
  - Result: Low-rank subtraction (`diff_erase`) preserves fluency (`ppl× = 1.04–1.15`), whereas projecting *onto* a low-rank reasoning probe subspace (`keep_proj`) **explodes perplexity (`32.6–115.6×`)**. Probes identify a low-rank *address*, not the high-rank *contents*.

### Open Research Questions & Proposed Next Experiments
1. **Defeat the Makelov et al. (2024) single-template subspace illusion:** Test whether the `L18` 8-D basis $Q$ transfers across unseen prompt templates, negations, paraphrased relations, and open-ended generation (not just binary `" yes" ↔ " no"`).
2. **Multi-level ontology homomorphism:** Extend from binary root `isA` to multi-level trees (WordNet / OpenCyc subtrees). Measure whether parent/child levels sit in nested or orthogonal subspaces across depth, and map the minimum rank $k(\text{depth}, |\mathcal{V}|)$.
3. **Subspace scaling law ($k/d$):** Measure minimum causal interchange rank $k$ across `Qwen2.5-0.5B → 1.5B → 3B` and `Llama-3.1-8B` to test whether $k$ stays constant (O(1) semantic axes) or grows with residual dimension $d$.
4. **Quantitative Address-vs.-Contents rank-gap curve:** Sweep subspace rank $r$ for both `diff_erase` (minimum rank needed to flip/suppress a behavior) and `keep_proj` (minimum rank needed for lossless reconstruction, `ppl× ≤ 1.10`) to quantify the exact dimensionality gap between routing addresses and computational contents.

---

## 2. Forward-Only Transformer Diagnostic & Circuit-Atlas Toolkit

### Provenance & Motivation
The `Pullback` / `Local-L2` / `Loudness` channel scoring laws, contrastive carving, Hydra redundancy metrics, ridge-refit stability bounds, and the forward-only blind fault localizer (`ccbg atlas` & `ccbg diagnose`) form a cohesive **systems & diagnostics toolkit** independent of CCBG memory mounting. They belong in a dedicated writeup focused on inspecting, debugging, and stress-testing pretrained or modified checkpoints without running backward passes.

### Verified Seed Results
- **Channel Scoring Laws (`ccbg/operators.py`, `exp02`):**
  - Unified consumer-weighted SwiGLU channel score:
    $$E_{\mathcal{D}, G}^{(\ell)}(c) \triangleq \sqrt{\mathbb{E}_{x \sim \mathcal{D},\, t \sim \tau(x)}\!\left[a_c^{(\ell)}(x,t)^2\right]} \cdot \|d_c^{(\ell)}\|_{G^{(\ell)}}, \qquad \|d_c\|_G = \sqrt{d_c^\top G d_c}$$
  - Specializes cleanly to **Loudness** ($\|d_c\|_G \equiv 1$), **Local-L2** ($G = I_d$), and trace-normalized **Pullback** ($G$ pulled back from downstream consumer projections or $W_{\text{head}}$).
- **Forward-Only Blind Fault Localization (`exp06_v2`, `ccbg atlas` / `ccbg diagnose`):**
  - Reports: [exp06_v2_circuit_library_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core/reports/exp06_v2_circuit_library_qwen25_05b.json), [exp06_v2_circuit_library_llama32_1b.json](file:///home/tadej/workspace/reasoning-core/reports/exp06_v2_circuit_library_llama32_1b.json), [exp06_v2_circuit_library_smollm2_1p7b.json](file:///home/tadej/workspace/reasoning-core/reports/exp06_v2_circuit_library_smollm2_1p7b.json), [exp06_v2_circuit_library_llama31_8b.json](file:///home/tadej/workspace/reasoning-core/reports/exp06_v2_circuit_library_llama31_8b.json)
  - **`0.0%` spatial gain-drop false alarms** on healthy models across `0.5B → 8B`.
  - **`79.2%–87.5%` module classification accuracy** (`MLP` / `Attn` / `Both`), **`4.4×–8.3×` cleaner** than naive activation drift.
  - **8B operational finding:** On `Llama-3.1-8B`, spatial `max_gain_drop` stayed at `0.0000 / 0.0022 < 0.12`, while the combined `OR (max_behav_drop > p75)` rule tripped on `EVAL` QA margin drift (`0.652 > 0.378`). Spatial fault alarms should gate on `max_gain_drop > τ_gain` alone.
- **Intervention Guardrails & Negative Results (Built-in Safety Checks):**
  - **Fine-9 10% MLP "books" falsified:** Sparse 10% masks fail to isolate single skills (`ddi_top1 = 0.111` at `0.5B/1B`, `0.22–0.33` at `1.7B/8B`); random 10% masks match activation resonance (`0.954 vs 0.954`). Only macro splits (Attention vs. mid-MLP vs. late-MLP) hold.
  - **Hydra redundancy & carving limits:** Late-layer contrastive carving (`keep_ratio = 0.85`) retains `86.1%–97.2%` of pretrained facts (`F`) and `75%–100%` of direct completions (`OLD_COMP`). Removal signature: $\delta_t(S) = u_t(M) - u_t(M \setminus S)$; redundancy index: $I_t(u, v) = \delta_t(\{u, v\}) - \delta_t(u) - \delta_t(v) \gg 0$.
  - **Small-N ridge stability bound:** Closed-form ridge refit $W_{\text{kept}} \leftarrow W_{\text{full}} A^\top A_k (A_k^\top A_k + \lambda_{\text{ridge}} I)^{-1}$ collapses at `N = 48` (`ppl× = 93.2×`). Enable only when $N_{\text{tok}} \ge 5\,d_{\text{ff}}$ with $\lambda_{\text{ridge}} \ge 5.0\times 10^{-2}\operatorname{tr}(A_k^\top A_k)/k$.
  - **Generation vs. 0-Decode Attention Purity (`exp08`):** Extreme MLP pruning (`98%–99.9%`) destroys generation (`ppl× = 15×–10^6×`) while *improving* 0-decode attention epistemic gating (`jev_db_gate` rises to `0.965` on `0.5B`, `0.977` on `1.7B`, and `1.000` on `8B`).

### Proposed Standalone Writeup Structure: *"Transformer MRI: A Forward-Only Fault Atlas"*
1. **Baseline Atlas & Consumer-Weighted (`Pullback`) Signatures:** Building a reusable per-checkpoint reference atlas in seconds with zero backward passes.
2. **Zero-Backward Fault Localization (`ccbg diagnose`):** Spatial gain-drop isolation, module attribution (`MLP` vs. `Attn` vs. `Both`), and the `max_gain_drop > τ_gain` alarm rule.
3. **Empirical Pruning & Refit Safety Bounds:** Hydra redundancy diagnostics, the $N_{\text{tok}} \ge 5\,d_{\text{ff}}$ ridge stability threshold, and the Attention Purity / 0-decode duality.
4. **Real-World Validation Targets:**
   - Pinpointing layer-specific degradation after **GGUF / AWQ / GPTQ quantization**
   - Catching **corrupted LoRA merges** or unintended attention drift
   - Detecting **MoE router collapse** or **silent GPU bit-flips / numerical overflow** (`fp16` vs. `bf16`)
   - Cross-referencing with upstream terminology from Shonu Sengupta (`ParkingSoman/Cale_Experimentation`, 2026)

---

## 3. Cartridge Capacity Ceiling: Under-Training vs. Entity-Key Collision (`exp15` Follow-Up)

### Provenance & Motivation
In `exp15` (`scale64k`, `Qwen2.5-0.5B-Instruct`, `bfloat16` on L4), `gate_up_down` decisively beat `up_down` and `down_only` iso-parameter at `N = 3,072` (`0.686` vs. `0.568` vs. `0.211`), but recall dropped sharply at `N = 16K–64K` (`0.299` at `4×/16K`, `0.253` at `16×/32K`, `0.065` at `16×/64K`). Before concluding that `~3K` facts is a hard *parametric capacity* ceiling, our diagnostics point primarily to **under-training** plus **key-collision saturation** and **layer-band interference**.

### Verified Seed Results
- Reports: [exp15_mlp_key_scaling_qwen25_05b.json](../reports/exp15_mlp_key_scaling_qwen25_05b.json), [exp10_v2_cartridge_capacity_qwen25_05b.json](../reports/exp10_v2_cartridge_capacity_qwen25_05b.json)
- **Under-training signal (`exp10_v2` vs. `exp15`):**
  - `exp10_v2` `down_only r=4, 5L` (`N = 1,536`, `75.0 params/fact`, `24 ep`, `bs = 48`, **`2.00 steps/fact`**) hit **`0.926` open recall** (`ce_end = 0.013`, **`0.0988 bpp`**).
  - `exp15` `gate_up_down r=48, 10L` (`N = 32,768`, **`253.1 params/fact`**, `5 ep`, `bs = 128`, **`0.08 steps/fact`** — `25×` fewer updates/fact, `scale = 0.333`) stalled at `0.253` (`ce_end = 2.659`, **`0.0080 bpp`** — `12×` below `exp10_v2` and `60–500×` below Tan et al.’s `2.0–3.4 bpp` LoRA ceiling).
- **Error taxonomy is `same_rel_ent_collision` (`62.7%–93.1%`):** Cross-relation bleed (`same_ent_other_rel_bleed`) stays `0.000–0.001` and `non_cartridge_drift` falls to `0.001–0.061`. The adapter learns the relation value space quickly (`ce ≈ 8.0 → 2.8–3.1`) then stalls separating `8K–32K` nonce `CVCVCVC` entities inside `d = 896` (`cos_ood = 0.733`).
- **Safe-band vs. deeper-layer trade-off (`mid5` vs. `mid10`):**
  - Rank remained unsaturated (`effective_rank / rank = 0.67–0.88`).
  - Within `mid5 = [4..8]` at `N = 16,384` (same `ep/bs/steps`), `1× (r=6)` → `4× (r=24)` lifted recall **`0.021 → 0.299` (`14×`)** at `ppl_u = 0.983×`, `core_88 = 0.920`.
  - Expanding `mid5` → `mid10 = [4..13]` halved the `K_train` cosine separation gap (`0.186 → 0.096–0.122`), raised `ppl_u` to `1.165–1.238×`, and dropped `core_88` from `0.973 → 0.800–0.813` (`R_eval: 0.75 → 0.50`).

### Proposed Next Experiments
1. **Epoch / LR / `scale` control on `mid5`:** Re-run `gate_up_down` at `N = 3,072` (`r = 6, 24`, `L04–08`) and `N = 16,384` (`r = 24`, `L04–08`) with `20–24 ep` (matching `exp10_v2`’s update budget per fact) and LR swept for `scale = sqrt(16/r) / sqrt(3)`. Separates under-training from true geometric capacity.
2. **Higher rank / full-rank strictly inside `mid5`:** Test whether scaling parameters *inside* `L04–08` avoids the `ppl_u` / `R_eval` Core tax observed on `L09–13`.
3. **Model-width scaling (`d = 896 → 2048 → 4096`):** Measure `same_rel_ent_collision` and `cos_ood` at fixed `N = 3K–16K` across `Qwen2.5-0.5B → 1.5B/3B → Llama-3.1-8B` to quantify how much of the collision floor is tiny residual width (`d = 896`).
4. **Sparse key-addressing vs. dense superposition:** Compare dense low-rank deltas against sparse/MoE-style routing for large KBs (`N ≥ 16K`).

---

## 4. Multi-Cartridge Composition & Sharded Routing

### Provenance & Motivation
CCBG currently proves **Cartridge × Reasoning Rule** composition (one mounted cartridge composing zero-shot with unseen in-context rules via the 2-Pass Bus: `exp03d`, `exp07_v2`, `exp12`, `exp15` transparent bus). However, **Cartridge × Cartridge** composition — mounting ≥2 independently compiled cartridges simultaneously (`W + ΔW_A + ΔW_B`) or executing a 2-hop lookup across two separate cartridges — is **untested** (see [PEER_REVIEW.md](../paper/PEER_REVIEW.md#L104)). `Partial-DB Toggle` only mounts `DB_1` and `DB_2` sequentially one at a time.

### Working Hypotheses
- **Disjoint-schema cartridges** (e.g., `league` in Cartridge A, `founder` in Cartridge B): additive mounting *with per-cartridge `g_rel` gating* should largely coexist, since only one cartridge activates per query.
- **Same-schema sharded cartridges** (e.g., 2–16 regional shards all storing `league`/`banner` for disjoint entity sets): blind weight summation `W + Σ_k ΔW_k` will likely suffer severe `same_rel_ent_collision` (already `63–93%` inside a *single* jointly trained cartridge) because independently trained shards share no orthogonality constraint and all trigger `g_rel ≈ 1`. Reliable sharding likely requires **per-shard routing** (e.g., `K_train` / `s_key` top-1 chip-select) rather than blind additive merging.

### Proposed Next Experiments
1. **Simultaneous mounting ablation (disjoint-schema & same-schema pairs, `N = 500–1,000` each):** Compare:
   - **(i)** Blind additive sum `W + ΔW_A + ΔW_B`
   - **(ii)** Per-cartridge `g_rel` ingress gating (`W + g_A(x) ΔW_A + g_B(x) ΔW_B`)
   - **(iii)** `K_train` / `s_key` top-1 shard chip-select routing (single active cartridge per query)
   Measure per-shard recall, cross-shard interference, `g_rel` false-pass rate, `ppl_u`, and `core_88`.
2. **Orthogonalized / subspace-projected multi-cartridge compilation:** Test whether training Cartridge B with `K_train` or gradient projection orthogonal to Cartridge A’s span reduces additive interference for same-schema shards.
3. **2-cartridge sequential multi-hop over the Bus:** Chain Hop 1 (`Cartridge A` → intermediate entity `y`) into Hop 2 (`Cartridge B` keyed on `y` → final value `z`) via the side-attached Scoped Memory-Bus (`HIT / MISS / BYPASS`).
4. **Shard-count scaling (`K = 2, 4, 8, 16` shards):** Measure top-1 `K_train` routing accuracy (with both raw `d`-dim pre-MLP keys and compressed `jl_proj_64` keys) and total end-to-end latency vs. a single monolithic cartridge at matched total `N`.

---

## 5. Universal, Composable "Lego" Cartridges via Plato's Key & CCBG Chip-Select Backplane

> **Source Plan:** Synthesized from *CCBG Universal Lego Cartridges Plan* (`Google Doc 1BCnNsozG2pp2G9ISFjyN9G5xVXvr2s8W`) and aligned to the existing `ccbg/` runtime (`PreBandIngressGate`, `LocalMidBandEgress`, `DBCartridge`, `ccbg/bus_controller.py`, `ccbg/operators.py`).

### Objective & Strategic Motivation
Evolve **Core–Cartridge–Bus–Gate (CCBG)** from model-bound mid-layer weight patches into a **base-model-agnostic, composable parametric memory system** with two core capabilities:
1. **Compile-Once, Transfer-Anywhere Cartridges (Plato's Key):** Knowledge Cartridges are compiled once on a source model (or canonical space $\mathcal{Z}$) and transferred across base models via closed-form residual-stream rotations, without retraining per base model.
2. **Plug-and-Play Composition (Token-Level Chip-Select Backplane):** Independently compiled (and optionally rotated) Cartridges snap together like Lego inside a per-token chip-select backplane, composing dynamically across multi-hop queries inside the Transformer decoding loop via CCBG's 1-pass **Gate + Scoped Memory-Bus** (`HIT / MISS / BYPASS`).

### Core Architectural Invariants (Must Preserve Across All Phases)
- **0% Self-Attention Modified:** Base model remains frozen as the reasoning Core.
- **Parallel-Branch Execution:** All cartridges run in parallel ($\gamma \in \{0, 1\}$), guaranteeing exact zero-drift restoration (`max_restore_diff == 0.0` in `fp16`/`bf16`).
- **Strict Zero-Leakage Splits:** All evaluations enforce disjoint Train / Cal / Eval phrasing templates and zero 3-character prefix overlap across mounted entities, `OOD_SYNTH`, and `CAL_NULL` (`ccbg.benchmarks.audit_zero_overlap`).
- **Non-Terminating Bus Semantics:** Missing facts emit typed `MISS(slot)` records back to the Core rather than hard-aborting turns (`ccbg/bus_controller.py`).

### Milestone Overview & Phase Gating

```mermaid
flowchart LR
    P0["Phase 0: Parallel Mini-SwiGLU Sidecar (exp19)"]
    P1["Phase 1: Plato's Key Alignment (ModelProfile v2)"]
    P2["Phase 2: Zero-Shot Gate & Cartridge Rotation (exp20)"]
    P3["Phase 3: Token-Level Chip-Select Backplane (exp21)"]
    P4["Phase 4 (Stretch): Latent Recirculation Bus (exp22)"]

    P0 -->|"MCQ=1.0, L_pplx<=1.05, Abstention=1.0"| P1
    P1 -->|"Functional layer map + plato_key.pt"| P2
    P2 -->|"Gate AUROC>=0.95, MCQ>=0.70 / 0.95"| P3
    P3 -->|"Multi-hop>=0.80, Bleed=0%, M=16 OOD=1.0"| P4
```

---

### Phase 0: Parallel Mini-SwiGLU Sidecar (Single-Model Parity)

**Why:** Standard `gate_up_down` LoRA couples into the host model's axis-aligned, permuted MLP interior ($\mathbb{R}^{d_{\text{ff}}}$), which cannot be transferred via a residual-stream rotation. Moving the cartridge into a **parallel residual-to-residual mini-SwiGLU sidecar** with its own private hidden width $d_{\text{cart}}$ makes the entire nonlinear cartridge rotation-equivariant and $d_{\text{ff}}$-agnostic.

**Technical Specification:**
- **Tap Point:** Pre-norm raw residual stream $h^{(\ell)} \in \mathbb{R}^d$ (before `post_attention_layernorm`, avoiding per-model axis-wise RMSNorm rescaling).
- **Forward Pass:**
  $$\Delta h^{(\ell)} = \gamma \cdot g_{\text{rel\_pre}}\!\big(h^{(L_{\text{pre}})}\big) \cdot W_{\text{down}}^{\text{cart}} \Big(\operatorname{SiLU}\!\big(W_{\text{gate}}^{\text{cart}} h^{(\ell)} + b_{\text{gate}}\big) \odot \big(W_{\text{up}}^{\text{cart}} h^{(\ell)} + b_{\text{up}}\big)\Big)$$
- **Default Width:** $d_{\text{cart}} \in \{48, 64\}$ across the profiled mid-layer band $\mathcal{L}_{\text{bind}}$.
- **Training Objective:** Reuse CCBG Eq. (1) from `ccbg/operators.py` (value-masked CE + KL prose anchor $\lambda_{\text{KL}} = 3.5$ + negative-relation anchor $\lambda_{\text{neg}} = 0.08$).

**Deliverables & Tasks:**
1. Implement `ParallelSwiGLUSidecar` in `ccbg/sidecar.py` matching existing cartridge hooks (`gamma`, `PreBandIngressGate` / `g_rel_pre`, `LocalMidBandEgress` telemetry, exact zero-drift unmount).
2. Add `scripts/run_exp19_sidecar_parity.py` benchmarking `ParallelSwiGLUSidecar` ($d_{\text{cart}} \in \{48, 64\}$) head-to-head against `W_down`-only CCBG (`exp15`) and `gate_up_down` LoRA (`exp16`) on `Qwen2.5-0.5B-Instruct` and `Qwen2.5-1.5B-Instruct`.

**Go / No-Go Gate:**
- **Pass:** Unseen MCQ $= 1.000$, greedy recall $\ge$ `W_down` CCBG, `L_pplx` $\le 1.05$, and 1-pass Gate out-of-scope abstention $= 1.000$ across `OOD_SYNTH`, `OLD_WORLD`, and Pool 5.

---

### Phase 1: Plato's Key Alignment (`ModelProfile` v2)

**Why:** Compute a one-time affine-orthogonal map between base models' pre-norm residual streams so any cartridge compiled on Model $A$ (or canonical space $\mathcal{Z}$) can be rotated onto Model $B$.

**Technical Specification:**
- **Alignment Map:** Between source model $A$ ($\mathbb{R}^{d_A}$) and target model $B$ ($\mathbb{R}^{d_B}$), fit:
  $$h_B \approx \mu_B + s R (h_A - \mu_A)$$
  using SVD / Orthogonal Procrustes (when $d_A = d_B$) or rectangular Procrustes / reduced-rank orthogonal projection (when $d_A \neq d_B$, e.g., `Qwen2.5-0.5B` $d = 896 \to$ `Qwen2.5-1.5B` $d = 1536$).
- **Anchor Layer Selection:** Select $(\ell_A, \ell_B)$ by **functional transfer accuracy** on a small held-out probe set (do *not* rely on CKA alone).
- **Calibration Corpus:** `512–2,048` tokens of diverse prose + generic entity-relation templates, strictly disjoint from any cartridge facts.

**Deliverables & Tasks:**
1. Implement `ccbg/alignment.py` with `fit_plato_key(core_a, core_b, cal_texts)` returning `(R, s, mu_a, mu_b, layer_map)`.
2. Persist the alignment artifact inside `ModelProfile` v2 (`profiles/<model_id>/plato_key.pt`).
3. Validate same-tokenizer transfer first (`Qwen2.5-0.5B` $\leftrightarrow$ `Qwen2.5-1.5B` $\leftrightarrow$ `Qwen2.5-3B`), then cross-family transfer (`Qwen2.5-1.5B` $\leftrightarrow$ `Llama-3.2-1B` / `SmolLM2-1.7B`).

**Go / No-Go Gate:**
- **Pass:** Reproducible functional layer pairing with held-out probe transfer above random/identity baselines on same-family pairs, and clean serialization/deserialization in `profiles/<model_id>/plato_key.pt`.

---

### Phase 2: Zero-Shot Gate & Cartridge Rotation (`exp20_plato_transfer`)

**Why:** Test whether both the epistemic Gate and the factual payload transfer across base models without retraining.

**Closed-Form Rotation Equations:**
Given $h_B \approx \mu_B + s R (h_A - \mu_A)$:
- **Ingress Gate (`PreBandIngressGate`):** $\tilde{w}_{\text{rel}} = s^{-1} R w_{\text{rel}}$, with bias shift absorbing $\mu_A, \mu_B$.
- **Key Index ($K_{\text{train}}$):** Rotate raw / Johnson-Lindenstrauss keys via $R$ before 1-bit sign quantization.
- **Sidecar Weights:**
  $$\tilde{W}_{\text{gate}} = s^{-1} W_{\text{gate}}^{\text{cart}} R^\top, \qquad \tilde{W}_{\text{up}} = s^{-1} W_{\text{up}}^{\text{cart}} R^\top, \qquad \tilde{W}_{\text{down}} = s R \, W_{\text{down}}^{\text{cart}}$$
  absorbing $(\mu_A, \mu_B)$ into $\tilde{b}_{\text{gate}}, \tilde{b}_{\text{up}}$.

**Experimental Stages (`scripts/run_exp20_plato_transfer.py`):**
1. **Stage 2A (Gate-Only Zero-Shot):** Rotate `PreBandIngressGate` and `K_train` from `Qwen2.5-0.5B` to `Qwen2.5-1.5B`. Measure RF/EF `AUROC` and `s_key` OOD separation.
2. **Stage 2B (Full Cartridge Zero-Shot):** Rotate the full `ParallelSwiGLUSidecar` (`world_a.pt`) onto `Qwen2.5-1.5B` with **0 gradient steps**. Measure unseen MCQ, greedy recall, `L_pplx`, and 1-pass Gate abstention.
3. **Stage 2C (Fast Snap Fallback):** If zero-shot verbatim recall plateaus at ~70–75% (expected Plato's Key ceiling), evaluate a lightweight **target-only snap** (closed-form ridge or $\le 5$ gradient steps on $W_{\text{down}}^{\text{cart}}$ only) to recover 95–100% verbatim recall.

**Go / No-Go Gate:**
- **Pass:** Zero-shot Gate `AUROC` $\ge 0.95$; zero-shot Payload MCQ $\ge 0.70$ (or $\ge 0.95$ after 5-step snap) with `L_pplx` $\le 1.05$.

---

### Phase 3: Token-Level Chip-Select Backplane (`exp21_lego_backplane`)

**Why:** Enable $M$ independently compiled (and optionally rotated) cartridges to snap together and compose across multi-hop queries inside the autoregressive decoding loop—with zero joint training and zero weight merging.

**Technical Specification:**
- **Stacked Ingress Matrix:** Stack $M$ cartridges' `PreBandIngressGate` vectors into $G \in \mathbb{R}^{M \times d}$ at $L_{\text{pre}}$ (`~2–8 MB` for $M = 1{,}000$).
- **Per-Token Chip-Select:** At every decoding step, compute $s = G h^{(L_{\text{pre}})} + b$. If $\max_k s_k < \tau_g$, emit `BYPASS` ($\gamma_k = 0 \;\forall k$). Otherwise, activate *only* the winning cartridge $k^* = \arg\max_k s_k$ ($\gamma_{k^*} = 1$, all others $0$).
- **Same-Pass Verification:** `LocalMidBandEgress` verifies the active cartridge's branch write and emits `HIT(value)` or non-fatal `MISS(slot)`.

**Lego Composition Benchmark (`scripts/run_exp21_lego_backplane.py`):**
1. Compile **Cartridge A** (`Cities -> Leagues`, e.g., `Varia -> Boreal`) and **Cartridge B** (`Leagues -> Currencies`, e.g., `Boreal -> silver coins`) **independently** (zero shared training).
2. *(Cross-Model Lego Test)* Compile Cartridge A on `Qwen2.5-0.5B`, Cartridge B on `Qwen2.5-1.5B`, rotate Cartridge A onto `Qwen2.5-1.5B`, and mount both on the same backplane alongside $M - 2$ distractor cartridges ($M \in \{4, 8, 16\}$).
3. Evaluate multi-hop queries (*"What coins does Varia use?"*):
   - **Step 1:** Core generates short scratchpad; token $t_1$ chip-selects Cartridge A $\to$ `HIT("Boreal")` enters KV cache.
   - **Step 2:** Token $t_2$ attends to `"Boreal"` and chip-selects Cartridge B $\to$ `HIT("silver coins")`.
   - **Step 3:** Unstored attribute (*"Who is Varia's mayor?"*) $\to$ `MISS` without aborting valid parts of a multi-part turn.

**Go / No-Go Gate:**
- **Pass:** Multi-hop bidirectional flip $\ge 0.80$ across independently compiled cartridges; cross-cartridge bleed $= 0.0\%$ across $M = 16$ mounted cartridges; OOD abstention $= 1.000$.

---

### Phase 4 (Stretch): Latent Recirculation Bus (`exp22_latent_recirculation`)

**Why:** Compose Cartridge A and Cartridge B within a *single* token's forward pass without emitting intermediate scratchpad text.
- **Mechanism:** If `LocalMidBandEgress` detects a `HIT` from Cartridge A while output entropy $H_{\text{out}}$ remains above threshold, recirculate the post-$\mathcal{L}_{\text{bind}}$ residual state back to $L_{\text{pre}}$ for one extra pass with Cartridge A masked ($\gamma_A = 0$), allowing Cartridge B to chip-select on the enriched latent state.
- **Halting Rule:** Stop when $H_{\text{out}} < \tau_H$, `g_rel_pre` emits `BYPASS`, or max hops ($H_{\max} = 2$) is reached.

---

### Implementation Map & Repo Alignment

> **Numbering Note:** All runnable experiment scripts in this repository live under `scripts/run_expNN_*.py`, and `exp18` is already occupied by [run_exp18_counterfact_mquake.py](file:///home/tadej/workspace/reasoning-core/scripts/run_exp18_counterfact_mquake.py). The Lego Cartridges workstream therefore continues sequentially at `exp19`–`exp22` (corresponding to draft plan labels `exp17_plato_transfer` $\to$ `exp20` and `exp18_lego_backplane` $\to$ `exp21`).

| Planned File | Role | Phase | Key Dependencies |
| :--- | :--- | :---: | :--- |
| `ccbg/sidecar.py` | `ParallelSwiGLUSidecar` module + pre-norm residual hooks | Phase 0 | `ccbg/operators.py`, `ccbg/bus_controller.py` |
| `scripts/run_exp19_sidecar_parity.py` | Sidecar ($d_{\text{cart}} \in \{48, 64\}$) vs. `W_down` CCBG & LoRA parity suite | Phase 0 | `ccbg/sidecar.py`, `ccbg/benchmarks.py` |
| `ccbg/alignment.py` | Plato's Key Procrustes solver + functional layer selector (`ModelProfile` v2) | Phase 1 | `ccbg/env.py`, `ccbg/hooks.py` |
| `scripts/run_exp20_plato_transfer.py` | Zero-shot Gate & Cartridge rotation + 5-step snap eval (Stages 2A–2C) | Phase 2 | `ccbg/sidecar.py`, `ccbg/alignment.py` |
| `ccbg/backplane.py` | Stacked $G \in \mathbb{R}^{M \times d}$ chip-select router + per-token Bus | Phase 3 | `ccbg/bus_controller.py`, `ccbg/sidecar.py` |
| `scripts/run_exp21_lego_backplane.py` | $M$-cartridge scaling ($M \in \{4, 8, 16\}$) & cross-model Lego multi-hop suite | Phase 3 | `ccbg/backplane.py`, `ccbg/alignment.py` |
| `scripts/run_exp22_latent_recirculation.py` | Single-token in-loop multi-hop latent recirculation stretch benchmark | Phase 4 | `ccbg/backplane.py` |

### Key Risks & Mitigations
1. **Rectangular Dimension Mismatch ($d_A \neq d_B$):** When projecting $896 \to 1536$, residual variance outside the $d_A$-dimensional subspace can attenuate zero-shot verbatim recall. *Mitigation:* Stage 2C target-only snap (closed-form ridge or $\le 5$ gradient steps on $W_{\text{down}}^{\text{cart}}$ only).
2. **Cross-Family Tokenizer Misalignment:** Same-family (`Qwen2.5` 0.5B/1.5B/3B) shares a tokenizer, whereas `Qwen2.5` $\leftrightarrow$ `Llama-3.2` / `SmolLM2` differs in subword segmentation. *Mitigation:* Gate Phase 1/2 first on same-tokenizer scaling before cross-family token-boundary alignment.
3. **Router Collision at Large $M$:** As $M$ grows, cosine similarity between `PreBandIngressGate` rows in $G \in \mathbb{R}^{M \times d}$ could cause false chip-selects. *Mitigation:* Enforce `0.0%` cross-cartridge bleed at $M = 16$ as a hard Phase 3 gate, and fall back to `LocalMidBandEgress` verification (`MISS`) on low-margin top-2 ties.

---

## 6. Decoupled Causal Tap Depths (`l_key < l_rel < L_write`)

### Provenance & Motivation
Experiment 17 (`exp17`, 90 runs across `Qwen2.5-0.5B/1.5B/3B`, `Llama-3.2-1B`, and `SmolLM2-1.7B` on `N=360` real Wikidata facts) revealed a **fundamental depth asymmetry** between entity-key recognition, relation/task ingress gating, and factual payload writing:
- **`early_mid`:** Pre-MLP entity-key cosine (`s_key_cos_max`) separates in-DB vs. OOD entities strongly (`AUROC = 0.982–0.998`), **but** `PreBandIngressGate` (`g_rel`) fails on unstored `Pool5` relations (`uns_blk = 0.017–0.300`) and prose (`0.000–0.083` on Qwen-0.5B/1.5B).
- **`late_mid` / `deep_late`:** `g_rel` succeeds (`AUROC = 0.90–0.98`, `Pool5 AUROC = 0.85–0.97`, prose block rate `0.75–1.00`) alongside peak core preservation (`ppl× = 1.000`) and counterfactual override (`WIKI_CF = 0.885–1.000`), **but** entity-key OOD separation collapses on Qwen and SmolLM2 (`s_key_cos_auroc_ood = 0.557–0.769`, Pareto90 OOD abstain `0.017–0.367`).
- **`center_mid`:** Consistently underperforms on recall across all 3 Qwen scales (`0.075–0.454` at `|L|=5`, `0.010–0.044` at `|L|=1`).

Because the peak depths fall in **strict causal layer order** (`l_key < l_rel < L_write`), no single band needs to perform all three roles.

### Architecture: Single-Pass Causal Pipeline
```mermaid
flowchart LR
    K["1. Early Tap (l_key ≈ early_mid)<br/>Compute c_DB = max_k cos(h_lkey, K_train)"]
    G["2. Late Ingress Gate (l_rel < min L_write)<br/>Compute g_rel = PreBandIngressGate(h_lrel)"]
    W["3. Late/Deep Write (L_write ≈ late_mid/deep_late)<br/>Apply gate_up_down LoRA iff g_rel > τ_g ∧ c_DB > τ_c"]
    K -->|"cached scalar c_DB"| G -->|"cached (g_rel, c_DB)"| W
```
1. **Entity-Key Tap (`l_key` ≈ `early_mid`):** Read the unperturbed pre-MLP residual $h^{(l_{\text{key}})}$ and compute $c_{\text{DB}} = \max_k \cos(h^{(l_{\text{key}})}, K_{\text{train}})$ using compressed keys (`jl_proj_64` at `112.5 KB`, AUROC `0.989–0.995`, or `1-bit sign` at `98–225 KB`, AUROC `0.991–0.998` — not chance-level `adapter_A_proj`).
2. **Relation / Task Gate (`l_rel` just before `L_write`):** Run `PreBandIngressGate` (~2 KB) on $h^{(l_{\text{rel}})}$ where schema and task intent peak.
3. **Cartridge Write Band (`L_write` ≈ `late_mid` / `deep_late`):** Execute the `gate_up_down` cartridge hooks gated by both cached scalars (or emit typed `BYPASS / HIT / MISS` decisions to `ccbg/bus_controller.py`).

### Why This Solves Multiple Open Problems at Once
- **Guaranteed true 1-pass fusion:** Because `l_key` sits strictly *upstream* of `L_write`, $h^{(l_{\text{key}})}$ inside a mounted forward pass is **identical to unmounted $M_{\text{base}}$**. This eliminates the unmounted-pass caveat flagged in `exp17_neon_review.md` for `LocalMidBandEgressCos` on `|L|=5`.
- **Clean multi-cartridge sharding:** Even if $M$ domain shards write at `L_write`, none perturb $h^{(l_{\text{key}})}$ upstream, enabling a single shared early-layer entity index lookup across all shards before late-layer relation gating selects the active shard.
- **Zero extra forward passes or backtracking:** Follows strict forward layer order (`l_key < l_rel < L_write`).

### Validation Plan & Key Caveat
- **Fast Zero-Retrain Ablation:** Pair an existing `exp17` `late_mid` / `deep_late` cartridge's (`L_write`, `g_rel`) with an `l_key` entity-key bank from layers `4–8` on `Qwen2.5-1.5B/3B` (and `SmolLM2-1.7B`). Target: simultaneously recover `early_mid`-grade OOD separation (`AUROC ≥ 0.98`) **and** `late_mid`-grade `Pool5`/prose blocking (`0.85–1.00`) with `ppl× = 1.000`.
- **Multi-entity prompt caveat:** Because $c_{\text{DB}}$ is a token-level max cosine over the prompt, test that early-layer tokens do not leak across clauses on `WIKI_MIXED_BUS` (where arithmetic, an in-DB entity, and an OOD entity co-occur). Scope $c_{\text{DB}}$ to the active bus-slot query or entity span if cross-clause bleed appears.
- **Synergy with Section 5 (Chip-Select Backplane):** Directly upgrades Phase 3's backplane router by combining an early-layer shared entity signature with a late-layer per-shard `g_rel` chip-select matrix $G \in \mathbb{R}^{M \times d}$.

### Verified Status (`exp21` — Complete, see Lab Report 09)
Full implementation and evaluation are documented in [15_lab_report_09_decoupled_causal_tap_depths.md](file:///home/tadej/workspace/reasoning-core/docs/15_lab_report_09_decoupled_causal_tap_depths.md) (`ccbg/tap_gate.py`, `ccbg/sharding.py`, `tests/test_tap_gate.py`):
- **Phase 1 (5/5 models, `bad_finite=0`):** Confirmed a two-part late-layer mechanism — **wrapper-sink collision** (raw `ent_mean` `0.533–0.739` rescued by `content_mask + ABTT-3` to `0.906–0.985`) plus **irreducible `r_eff` collapse** on Qwen2.5-0.5B/1.5B/3B and SmolLM2-1.7B (`Llama-3.2-1B` preserves late `r_eff >= 111.2`, near-`FIXED_SUFFICIENT`).
- **Phase 2 (4/5 models; `Qwen2.5-1.5B` excluded due to deterministic ROCm `gfx1030` `hipErrorLaunchFailure`):** Strictly 1-pass zero-mutation hooks (`causal_u_diff == 0.0`, `restore_diff == 0.0`, live KV-cache parity `1.000`, `disjoint_cal_audit.all_clean == True`). Over `Pinned-Upgraded-1Pass` (`jl64_fp16`, `late_mid_s7`), `CAL-Select-k1` gains `+0.133` (`Qwen2.5-0.5B`), `+0.065` (`Llama-3.2-1B`, `DECOUPLED_WIN`), and `+0.189` (`Qwen2.5-3B`); differentiable `JointTapGate-k1` unlocks `+0.190` on `SmolLM2-1.7B` (`JointTapGate-k2` hits `0.983 P5 / 0.995 OOD`).
- **Phase 3 (2/2 models, `bad_finite=0`):** On `Qwen2.5-1.5B` `K=3` domain-disjoint backplane, `Decoupled-TapGate-Backplane` hits `Top-1 = 0.989`, `Routed EM = 0.833` (`+0.227` over `Pinned-Late-Upgraded`), `Bleed = 0.000`, and `22.5 KB` `jl64` index (`5×` smaller). Track 3B (`K=6` overlap) achieves `0.989–0.994` key routing with zero bleed, but `Routed EM = 0.000` on `eval_frames[0]` because `fit_shard_ingress_gate` (`ccbg/sharding.py#L514-L529`) is called with `cal_pos_prompts_for_tau=None` (in-template `TRAIN` calibration causing cross-template overshoot).
- **Open follow-ups:** Pass disjoint `CAL` prompts to `fit_shard_ingress_gate` and stratify Phase 3 templates to unblock Track 3B; add lightweight clause/bus span scoping for Level 3A/3B dual-entity prompts (`xAttn-Lrn-top3` `0.419–0.705` vs. `clause_win` `0.823–0.932`); close `Qwen2.5-1.5B` Phase 2 and `Qwen2.5-3B` `deep_late_s7` exclusions on non-`gfx1030` hardware.
- **Completed transfer validation (`exp25` — `microsoft/Aion-1.0-Instruct-2.3B`, single seed `s7`, pure-`fp32` rescored & Carbon-audited):** Handover spec in [16_exp25_profiling_and_transfer_handover.md](file:///home/tadej/workspace/reasoning-core/docs/16_exp25_profiling_and_transfer_handover.md); full results in [17_lab_report_10_exp25_transfer_validation.md](file:///home/tadej/workspace/reasoning-core/docs/17_lab_report_10_exp25_transfer_validation.md) (`reports/exp25/`, `reports/figures/exp25_aion_2p3b_transfer.png`). **H1 PASS** (`bad_finite=0` Phase 1; key geometry flat full vs sliding `p >= 0.417`; nominal `g_last` `dz_tmpl` `p = 0.0431` downgraded to exploratory — non-significant after BH-FDR/Holm `p=0.517`, quadratic `L1–L17` `p=0.1088`, `L0–27` `p=0.4664`, neighbor Wilcoxon `p=0.4688`). **H2 PARTIAL / MIXED** against `MIXED_MODERATE` including `Coupled-Best-1Pass` (`k=1`): `CAL-k2` & `DynRtr-k4` beat ALL `k=1` baselines in **`5/9` cells** (`4/6` on `dedup_fp16`/`sign_1bit`; `Coupled=0.9556` wins `dedup_fp16` `late_mid`/`deep_late`; `JointTapGate-k2 = 0/9`). **H3 BORDERLINE:** literal pre-registered pair (`DynRtr-k4` AND `Joint-k2` `>= 0.90` on `jl64_fp16`) is `1/2` on orig GPU `fp16` (`Joint-k2=0.8998`) and `2/2` on pure CPU `fp32` rescore (`DynRtr=0.9375`, `Joint-k2=0.9009`, `bad_finite=0`; exploratory `CAL-k1=0.9444`, `CAL-k2=0.9368`). **H4 PASS** (`causal_u=0.0`, `restore=0.0`, `48` clean pairs, live KV parity `1.000` `24/24`, pure-`fp32` rescore `bad_finite=0`; stratified `fp32` audit: `PPLx=0.99755/1.00714/1.00215`, `IN_72=0.514/0.722/0.833`, `AL_24=0.125/0.208/0.250`, `OldRet_qs=0.615/0.154/0.231`, `oor=0/0/0`). On uncorrupted `n=72` `fp32` `IN_EM`, `-0.025` recall non-inferiority flips `DECOUPLED_WIN` → `MIXED_TRADEOFF`/`TRAINABLE_GAP`. **Practical conclusions:** zero-tuning profiling transfers to hybrid QK-Norm/YaRN models with flat full-vs-sliding key geometry; prefer `CAL-Select-k1` (`0.9444`, `42.5 KB`) on `jl64_fp16` late bands (`DynRtr-k4` for cross-band/`sign_1bit` floor; `Coupled-Best` on `dedup_fp16`), hold `JointTapGate` until `fit_joint_tap_gate_rel` is fixed, and resolve the `-0.025` recall trade-off, `_cal_taus` `Pool5` FPR (`pool5_block_cal=0.417–0.433`), and `gfx1030` `fp16` `generate()` eval before production. Optional stretch items (`Nanbeige4.3-3B`, Track 3B fix, `exp21` `gfx1030` reruns) remain separate.

---

## 7. Orthogonal Adapter Composition: Attention-Behavior ⊕ MLP-Fact Grafting (`Caveling-2-Mini` Duality)

### Provenance & Motivation
- **External evidence (`caveman-so/caveling-2-mini-GSQ-RCO-GGUF`):** Editing only `168` BF16 attention tensors (`2.4%` of parameters) on `Inkling-2-Mini` cuts reasoning tokens by `42.6%` (`1.68×` TTFA speedup) while maintaining `101.0%` `xhigh` accuracy across 10 suites and leaving all `1,130` MoE/expert tensors byte-identical (allowing exact SHA-256 grafting onto GSQ-RCO GGUFs).
- **CCBG contrast (ADR-001):** In [ARCHITECTURAL_DECISIONS.md](ARCHITECTURAL_DECISIONS.md), additive **MLP + MLP** cartridge merging (`W + ΔW_A + ΔW_B`) failed catastrophically (`EM = 0.006–0.028`). CCBG relies on the structural dual hypothesis that **Attention = reasoning/control Core** (`0% Self-Attention Modified`) and **MLP = factual Cartridge** — yet simultaneous composition of an independently trained **Attention-only behavioral graft** (`Δ_Attn`) with a frozen **MLP factual cartridge + Gate** (`Δ_MLP + g_rel + simhash`) has not been empirically tested.

### Working Hypotheses
- **Structural orthogonality (`Δ_Attn ⊥ Δ_MLP`):** Composing an Attention-only behavioral LoRA (`q/k/v/o`) with a CCBG MLP factual cartridge should preserve both factual recall (`eval_em`) and the target behavioral shift without the severe collision observed in `MLP + MLP` additive merging.
- **Gate layer-depth invariance:** An Attention graft touching **all layers (`0..L-1`)** may perturb early residual taps (`l_key=1`, `l_rel=3`) and degrade un-recalibrated `slda_k32` / `simhash_1layer_256bit` Gate separation, whereas restricting the Attention graft to **post-gate layers (`l > l_rel`)** should leave both Gates bit-invariant by causality.

### Proposed Next Experiments
1. **Attention-only behavioral LoRA vs. iso-param MLP-only control (`Qwen2.5-1.5B-Instruct`):**
   - Train a lightweight behavioral adapter (e.g., concise-answer / terse-CoT / style LoRA) in three variants: (i) Attention-only (`q/k/v/o`) across all layers `0..L-1`, (ii) Attention-only strictly **post-gate** (`l > l_rel`, layers `0..l_rel` frozen), and (iii) iso-parameter **MLP-only** behavioral LoRA control (`Δ_MLP_behav`).
2. **Zero-recalibration stacked mounting:**
   - Mount a frozen `canonical` (`exp22_4f_revkl`) MLP factual cartridge + `slda_k32` (`l_rel`) + `simhash_1layer_256bit` (`l_key=1`) Gate simultaneously with each behavioral adapter without refitting Gate weights or thresholds.
3. **Measure:** `eval_em`, behavioral objective metric (verbosity / token count / style score), `pool5_auroc`, `ood_key_auroc`, `prose_fpr`, `old_ret`, `l_pplx`, and `max_abs_restore_diff == 0.0`.

### Go / No-Go Gate & Falsifiers
- **GO (orthogonality confirmed):** Post-gate `Δ_Attn` preserves `eval_em` within `<= 0.05` of cartridge-alone, retains `>= 80%` of the behavioral shift, keeps `pool5_auroc` / `ood_key_auroc` unchanged (`Δ == 0.0` by causality), and beats the iso-param `Δ_MLP_behav` control by `>= +0.15` `eval_em` or behavioral retention.
- **Falsifier (depth coupling):** If all-layer `Δ_Attn` drops `slda_k32` or `simhash` AUROC by `>= 0.05` (or breaks `prose_fpr <= 0.02`), document the hard architectural rule that behavioral Attention grafts composed with frozen CCBG Gates must remain strictly downstream of `max(l_key, l_rel)`.
- **Falsifier (orthogonality fails):** If post-gate `Δ_Attn` degrades `eval_em` by `> 0.15` (comparable to `Δ_MLP_behav`), Attention-modulated value routing couples too strongly into mid-MLP cartridges for plug-and-play stacking without joint calibration.

---

## 8. Precision-Portable Cartridges: FP16 Cartridge + Gate on Quantized Cores (`GSQ-RCO`)

### Provenance & Motivation
- **External evidence (`GSQ`, `arXiv:2604.18556` & `RCO`, `arXiv:2605.00649`, IST-DASLab):** Riemannian non-uniform scalar quantization (`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`) retains `94.3%` at `2.75 bpw` (`IQ2_S`, `8.98 GB`) and `99.2%` at `3.50 bpw` (`IQ3_S`, `11.43 GB`) by separating sensitive dense attention/output paths from low-bit routed MLP experts.
- **CCBG systems implication:** In practical local deployment, the frozen Core is quantized to 3–4 bits to fit consumer VRAM while CCBG's tiny **Cartridge (`~0.5–2.8 MB`) + Gate (`~100 KB`)** remain FP16. Whether a single FP16 cartridge and Gate compiled once on an FP16 Core graft **zero-shot** onto quantized Cores (uniform vs. GSQ-style mixed-precision) is untested.

### Working Hypotheses
- **Precision portability:** Keeping the early tap layers (`0..l_rel`) or Attention projections in FP16 (GSQ-style mixed precision) will preserve both Gate separation (`slda_k32`, `simhash_1layer_256bit`) and cartridge recall (`eval_em`) far better than uniform `W4A16` / `W3A16` quantization.
- **Gate vs. payload fragility:** Because `simhash_1layer_256bit` (`l_key=1`) and `slda_k32` (`l_rel`) depend on directional cosine/Mahalanobis geometry across layers `0..l_rel`, **Gate/router calibration** (`ood_key_auroc` / `pool5_auroc` / `prose_fpr`) may drift at lower bitwidths before verbatim payload recall (`eval_em`) collapses — or conversely, `W3A16` MLP rounding noise may drown out low-rank (`r=4`) adapter deltas (`ΔW`).

### Proposed Next Experiments
1. **Zero-retrain precision sweep (`Qwen2.5-1.5B-Instruct` and `Qwen2.5-3B-Instruct`):**
   - Take a single precompiled FP16 `canonical` (`exp22_4f_revkl`) cartridge + `slda_k32` + `simhash_1layer_256bit` Gate (zero new cartridge training).
   - Mount them zero-shot onto 5 Core precision tiers:
     - **(a)** FP16 Core (baseline parity)
     - **(b)** Uniform 4-bit Core (`NF4` / simulated per-channel `W4A16`)
     - **(c)** Uniform 3-bit Core (simulated per-channel `W3A16`)
     - **(d)** GSQ-style mixed-precision Core (FP16 Attention + 3/4-bit MLP)
     - **(e)** Tap-protected mixed-precision Core (FP16 layers `0..l_rel` + 3/4-bit remaining layers)
2. **Component-level fault isolation:** Independently evaluate (i) **Cartridge payload** (`eval_em`, `rel_first`/`ent_first`, `bits_gain`), (ii) **Ingress Gate** (`pool5_auroc`, `prose_fpr`), and (iii) **Shard Router** (`simhash` `ood_key_auroc`, `top-1` routing accuracy), plus `l_pplx` and `old_ret`. Optionally measure whether re-fitting *only* the `~100 KB` Gate on the quantized Core recovers accuracy if payload stays intact.

### Go / No-Go Gate & Falsifiers
- **GO (precision-portable):** At least one mixed-precision 3/4-bit tier retains `eval_em >= 0.90 × FP16`, `pool5_auroc >= 0.95`, `ood_key_auroc >= 0.95`, and `prose_fpr <= 0.02` with zero cartridge retraining.
- **Falsifier (uniform quantization sufficient):** If uniform `W4A16` matches GSQ-style mixed precision within `<= 0.02` across all three components, FP16 Attention / early-layer protection is unnecessary at 4 bits (test 3 bits to locate the cliff).
- **Falsifier (payload incompatibility):** If `eval_em` drops below `0.60 × FP16` even with FP16 Attention + FP16 layers `0..l_rel` and Gate recalibration, FP16 cartridges must be compiled quantization-aware (QAT) or snapped per bitwidth rather than grafted zero-shot.
