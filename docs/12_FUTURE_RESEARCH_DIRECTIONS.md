# Future Research Directions (Spun Out from CCBG)

This memo captures two standalone research directions that emerged during the **Core–Cartridge–Bus–Gate (CCBG)** workstream but are independent of cartridge compilation, two-pass Bus handoff, and the runtime Gate. Separating them keeps the main CCBG specification focused while preserving the seed results, exact file pointers, and concrete next experiments.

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
