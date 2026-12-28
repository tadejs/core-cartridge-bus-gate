# Future Research Directions (Spun Out from CCBG)

This memo captures standalone research directions that emerged during the **Core–Cartridge–Bus–Gate (CCBG)** workstream—either independent of the core runtime or identified as open scaling/composition questions requiring dedicated follow-up experiments. Separating them keeps the main CCBG specification focused while preserving the seed results, exact file pointers, and concrete next experiments.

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
- Reports: [exp15_mlp_key_scaling_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core-exp15-mlp-keys/reports/exp15_mlp_key_scaling_qwen25_05b.json), [exp10_v2_cartridge_capacity_qwen25_05b.json](file:///home/tadej/workspace/reasoning-core-exp15-mlp-keys/reports/exp10_v2_cartridge_capacity_qwen25_05b.json)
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
CCBG currently proves **Cartridge × Reasoning Rule** composition (one mounted cartridge composing zero-shot with unseen in-context rules via the 2-Pass Bus: `exp03d`, `exp07_v2`, `exp12`, `exp15` transparent bus). However, **Cartridge × Cartridge** composition — mounting ≥2 independently compiled cartridges simultaneously (`W + ΔW_A + ΔW_B`) or executing a 2-hop lookup across two separate cartridges — is **untested** (see [PEER_REVIEW.md](file:///home/tadej/workspace/reasoning-core-exp15-mlp-keys/paper/PEER_REVIEW.md#L104)). `Partial-DB Toggle` only mounts `DB_1` and `DB_2` sequentially one at a time.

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
