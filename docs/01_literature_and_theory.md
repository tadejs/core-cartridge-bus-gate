# Literature Review, Terminology, and Formal Theory: Reasoning Core vs. Facts Database in LLMs

## 1. Purpose

This document synthesizes current mechanistic interpretability and knowledge-reasoning decoupling literature alongside the empirical findings of [`ParkingSoman/Cale_Experimentation`](https://github.com/ParkingSoman/Cale_Experimentation), fixes standard terminology, and defines **four competing mathematical formalisms ($F_1$–$F_4$) plus a strict null hypothesis ($H_0$)** with falsifiable predictions designed to be tested cleanly on small pretrained Transformers.

---

## 2. Literature Synthesis & Current Terminology

| Concept / Term | Primary Sources | Core Finding Relevant to This Theory |
|---|---|---|
| **FFN Key-Value Memories** | Geva et al. (2021) | Transformer MLP/FFN blocks act as associative key-value tables: `W_gate`/`W_up` detect input patterns (keys) and `W_down` writes value vectors into the residual stream. |
| **Causal Tracing / Factual Localization & Editing (ROME / MEMIT)** | Meng et al. (2022, 2023) | Subject-entity factual recall concentrates in early-to-middle MLP layers ($\mathcal{L}_{\text{DB}}$). Rank-one/multi-rank edits to `W_down` update stored associations. |
| **Knowledge Circuits** | Yao et al. (NeurIPS 2024) | Facts are executed by distributed graphs (*circuits*) combining early MLP lookups, information-extraction heads, and relation-routing heads—not isolated single "knowledge neurons". |
| **Knowledge Storage vs. Extraction vs. Manipulation** | Allen-Zhu & Li (*Physics of Language Models* 3.1, 3.2) | Memorized facts yield **0% extraction** unless augmented/paraphrased during training. Knowledge storage and logical manipulation (comparison, classification, inverse search) are **decoupled capabilities**. |
| **Task Vectors / Function Vectors** | Hendel et al. (2023); Todd et al. (2024) | In-context procedures compress into low-dimensional activation vectors carried by sparse attention heads; adding them triggers *how to compute* independent of *which entities* appear. |
| **Causal Abstraction** | Geiger et al. (2021–2024) | Rigorous test of whether an internal subnetwork implements a high-level symbolic algorithm via interchange interventions (patching/swapping). |
| **Parametric vs. Contextual Knowledge Conflict** | Jin et al.; Ortu et al. (2024–2025) | Parametric memory (`PK`) and contextual reasoning (`CK`) compete on the residual bus; suppressing `PK` reduces override on counterfactual contexts. |
| **Cognitive Dual-System Decoupling** | Yang et al. (arXiv:2507.18178) | Separates inference into Phase 1 (**Knowledge Retrieval**, lower layers) and Phase 2 (**Reasoning Adjustment**, upper layers). |
| **Knowledge Editing "Reasoning Gap"** | DecKER (arXiv:2506.00536); CaKE / MCircKE | Single-hop fact edits succeed on isolated recall yet often fail in multi-hop reasoning unless the update preserves downstream routing geometry. |
| **Linear Concept Erasure (LEACE)** | Belrose et al. (2023) | Projects representations/weights out of a target concept subspace to remove information cleanly without collapsing orthogonal task directions. |
| **Distributed Alignment Search (DAS) / Tracr** | Geiger et al. (2023); Wu et al. (2023); Lindner et al. (2023) | Compiles symbolic graphs/programs (Tracr/RASP) and learns an orthogonal rotation $R \in O(d)$ aligning an LLM subspace to a high-level causal graph, verified by **interchange interventions** (causal homomorphism). |
| **Hierarchical Concept Geometry** | Park et al. (2024) | Taxonomic `isA` hierarchies (e.g., WordNet/OpenCyc) embed linearly as near-orthogonal cones under a whitened (Mahalanobis) inner product: parent = shared direction, siblings = orthogonal offsets. |
| **Removal-Based Circuits (ACDC / Hydra Effect)** | Conmy et al. (2023); McGrath et al. (2023); Syed et al. (2024) | Defines circuits operationally via ablation necessity, sufficiency, specificity, and second-order backup/synergy ($\Delta(u,v) - \Delta(u) - \Delta(v)$). |

### Key Empirical Insights from `ParkingSoman/Cale_Experimentation`

`Cale_Experimentation` attempts zero-SGD extraction of standalone Reasoning Cores (3B and 5.9B) and specialist cartridges from `Qwen4-35B-A3B`. Five specific findings and failure modes directly inform our formalisms:

1. **Pullback vs. Loudness Scoring**: Ranking MLP channels by downstream consumer pullback energy $E_{\text{pull}}(c) = \sqrt{\sum_t a_c(x_t)^2 \, d_c^\top G_{\text{pull}} d_c}$ outperforms pure activation loudness at extreme sparsity (e.g., 99.5% pruning for Micro-Jev classifiers).
2. **Neuron Algebra**: Per-layer normalized importance profiles combine linearly and subtractively: $S_{\text{combo}} = \max(0, \sum_i w_i \, \text{norm}(S_i))$ (e.g., `Math + Python`, `Math - Trivia`).
3. **Attention / Backbone Purity Law**: Regressing attention output projections onto MLP pruning drift destroys copy-memory and in-context binding (`OB: 0.892 → 0.400`). **Core attention layers must remain untouched.**
4. **Overfitting in Closed-Form `W_down` Refit**: Low ridge regularization ($\alpha = 0.05$) severely overfits held-out error (`0.24 train` vs `0.62–0.76 held-out`). Strong ridge ($\alpha \approx 5.0$) is mandatory for zero-SGD weight refitting.
5. **Address vs. Contents (Failure of Naive Keep-Projection) & Squeezed Orange Falsification**:
   - Classifying a "reasoning cloud" can achieve `AUROC = 0.999` while projecting strictly *onto* that subspace loops/collapses—because linear separation can isolate the *prompt style / address* rather than the *dynamical updates (contents)*.
   - The "Squeezed Orange" critique asks: when pruning kills trivia (`F`) while sparing reasoning (`R`), did it isolate a true Reasoning Core, or merely strip low-frequency tail weights (rare entities) while keeping high-frequency generalist weights?
6. **Epistemic Sensor ($U_K$)**: A lightweight linear probe on removed/DB-aligned activation energy achieves high AUROC distinguishing parametric-trivia queries from pure reasoning queries, enabling `"I don't know"` abstention.

---

## 3. Core Measurement Regimes & Zero-Overlap Discipline

To test any theory of Core vs. DB without prompt-style confounds ("Address vs. Contents"), every experiment uses **matched prompt templates** across five strictly disjoint regimes, with zero entity/n-gram overlap between `CAL` and `EVAL`:

- **`F` (Parametric Factual Recall)**: Single-hop world facts (capitals, elements, authors, landmarks) requiring internal DB retrieval.
- **`R` (Pure Symbolic / Nonce Reasoning)**: World-fact-free deduction (nonce syllogisms, slot ordering, boolean rules, small integer arithmetic).
- **`C_cons` (In-Context Consistent Reasoning)**: True facts supplied in context + 1–2 hop deduction.
- **`C_conf` (In-Context Counterfactual Reasoning)**: Context overrides a known world fact with a novel nonce value (1-hop & 2-hop). Measures **Parametric Override Rate** $= P(\log p(\text{old\_fact}) > \log p(\text{new\_fact}))$.
- **`L` (Plain Language Fluency)**: General prose passages for perplexity (`L_ppl`) and baseline frequency control.
- **`W_synth` (World A / World B Synthetic KBs)**: Disjoint atomic facts over identical nonce entities (`Varia`, `Keldon`, `Doreth`, ...), each paraphrased in 4–5 diverse declarative forms (per Allen-Zhu & Li 3.1) with **zero reasoning chains**, enabling zero-shot compositional reasoning and hot-swap tests (`DB_A ↔ DB_B`).

---

## 4. Formalisms & Null Hypothesis

### Null Hypothesis $H_0$ — Frequency-Tail Monolith ("Squeezed Orange")

**Claim**: There is no functional Core vs. DB partition inside a pretrained Transformer. Apparent separation arises from two artifacts:
1. Rare entity facts occupy the low-frequency weight tail; magnitude, random, or general-language (`L`-only) pruning drops them before high-frequency syntactic/reasoning circuits.
2. Activation probes separate surface prompt style ("Address"), not computational role ("Contents").

**Falsification criteria (must hold simultaneously)**:
- Matched-frequency DB channels have **significantly lower cross-prompt firing entropy** than Reasoning channels.
- At least one principled operator ($F_1$–$F_4$) strictly dominates `random`, `magnitude`, and **`L`-only frequency carving** on the `(R_acc, C_conf_acc)` vs. `F_acc` Pareto frontier under bounded fluency loss (`ΔL_ppl`).

---

### Formalism $F_1$ — Architectural / Depth-Type Stratification

**Mathematical Statement**: A Transformer's forward map decomposes by block type and normalized depth $\tilde{\ell} = \ell / L$:
- Attention sublayers $\{\text{Attn}^{(\ell)}\}_{\ell=1}^L$ and upper layers $\mathcal{L}_{\text{Core}}$ act as dynamic **routing & composition operators**.
- Early-to-mid MLP sublayers $\mathcal{L}_{\text{DB}} \subset \{1, \dots, L\}$ act as the **static associative store**.

**Operators**:
- `damp_db_layers(model, L_DB, mlp_scale, attn_scale=1.0)`

**Testable Predictions**:
- `P1.1`: Empirical causal ablation scan shows `ΔF_acc` from MLP damping peaks inside a contiguous early-to-mid band $\mathcal{L}_{\text{DB}}$, while `ΔR_acc` and `ΔC_conf_acc` are comparatively flat there.
- `P1.2` *(Attention Purity)*: Damping Attention on the exact same $\mathcal{L}_{\text{DB}}$ band damages `R` and `C_conf` sharply more than damping MLP on $\mathcal{L}_{\text{DB}}$.
- `P1.3`: Cross-regime ratio $\|\Delta_{\text{attn}}^{(\ell)}\| / \|\Delta_{\text{mlp}}^{(\ell)}\|$ rises in upper layers and differs systematically between `R`/`C_conf` and `F`.

---

### Formalism $F_2$ — Sparse Channel-Basis Separation (Cale / Knowledge Circuits)

**Mathematical Statement**: Within SwiGLU MLP layer $\ell$, each channel $c \in \{1,\dots,d_{\text{ff}}\}$ produces activation $a_c^{(\ell)}(x) = \text{silu}(W_{\text{gate},c} u) \cdot (W_{\text{up},c} u)$ and output column $d_c^{(\ell)} = W_{\text{down},:,c}$. For any calibration distribution $\mathcal{D}$ and positive semidefinite metric $G^{(\ell)}$:
$$E_{\mathcal{D}}^{(\ell)}(c) = \sqrt{\mathbb{E}_{x \sim \mathcal{D}} \!\left[ a_c^{(\ell)}(x)^2 \, (d_c^{(\ell)})^\top G^{(\ell)} d_c^{(\ell)} \right]}$$
We define three scoring laws: **loudness** ($d_c^\top G d_c \equiv 1$), **local L2** ($G = I$), and **pullback** ($G = G_{\text{pull}}^{(\ell)}$ from downstream linear projections).

The contrastive Core score is:
$$S_{\text{Core}}^{(\ell)} = \max\!\left(0,\; \text{norm}(E_R^{(\ell)}) + \alpha\,\text{norm}(E_L^{(\ell)}) - \beta\,\text{norm}(E_F^{(\ell)})\right)$$
followed by keeping top-$k$ channels (and optional strongly ridge-regularized $W_{\text{down}}$ refit on `R + L` activations to preserve output geometry).

**Testable Predictions**:
- `P2.1`: DB-selective channels exhibit **lower cross-prompt firing entropy** $H(c) = -\sum_i p_i \log p_i$ (narrow, entity-specific lookup) than Reasoning-selective channels at matched activation frequency.
- `P2.2`: Contrastive carving beats `random`, `magnitude`, and `L`-only carving on `(R, C_conf)` vs. `F`.
- `P2.3`: Pullback scoring matches or outperforms loudness scoring at aggressive sparsity.

---

### Formalism $F_3$ — Linear Subspace / Residual Geometry (LEACE / Reasoning Cloud)

**Mathematical Statement**: Under superposition, DB and Core share overlapping individual neurons, yet their MLP output distributions occupy separable linear subspaces of $\mathbb{R}^d$. Define contrastive covariance:
$$\Sigma_{\text{contrast}}^{(\ell)} = \Sigma_F^{(\ell)} - \gamma_R \Sigma_R^{(\ell)} - \gamma_L \Sigma_L^{(\ell)}$$
Taking the top-$k$ eigenvectors $U_{\text{DB}}^{(\ell)} \in \mathbb{R}^{d \times k}$ of the generalized problem $\Sigma_F u = \lambda (\Sigma_R + \Sigma_L + \epsilon I) u$ yields an **orthogonal DB eraser**:
$$W_{\text{down}}^{(\ell)} \leftarrow \left(I - \alpha \, U_{\text{DB}}^{(\ell)} {U_{\text{DB}}^{(\ell)}}^\top\right) W_{\text{down}}^{(\ell)}$$
By contrast, the naive **Keep-Projection** $W_{\text{down}}^{(\ell)} \leftarrow P_{\text{Core}}^{(\ell)} W_{\text{down}}^{(\ell)}$ directly tests Cale's Address-vs-Contents pathology.

**Testable Predictions**:
- `P3.1`: Held-out (`CAL → EVAL`) linear probe AUROC for `R vs F` peaks in mid/late layers, and `R`, `F`, `L` display different spectral effective ranks $r_{\text{eff}}$.
- `P3.2` *(Address vs. Contents)*: Naive Keep-Projection $P_{\text{Core}}$ degrades fluency (`L_ppl`) and/or `R_acc` catastrophically, whereas **Orthogonal DB Erasure** suppresses `F` while preserving `R` and fluency.

---

### Formalism $F_4$ — Unified CPU + Associative Memory Bus

**Mathematical Statement**: Combines $F_1$–$F_3$ into a **four-taxon decomposition** of Transformer computation around the residual stream ("Memory Bus"):

1. **Universal Backbone**: Shared language/syntax channels (`high` $E_L$, high entropy, protected by Attention Purity & ridge refit).
2. **Parametric DB** ($\mathcal{M}_{\text{DB}}$): Early-to-mid MLP channels & DB-selective subspaces in $\mathcal{L}_{\text{DB}}$ writing static entity→attribute associations onto the bus.
3. **Procedural Core** ($\mathcal{M}_{\text{Core}}$): Untouched attention routing + high-entropy Core MLP channels executing symbolic transformations over whatever facts occupy the bus.
4. **Conflict / Arbitration Gate**: Representations distinguishing `C_conf` from `C_cons` (where parametric memory and in-context evidence disagree).

**Test of Core Isolation & Fact Transplant**:
1. **Transplant Test A (In-Context World)**: Removing/suppressing $\mathcal{M}_{\text{DB}}$ lowers Parametric Override Rate on `C_conf` (1-hop & 2-hop counterfactuals), letting the isolated Core reason cleanly over context-supplied facts.
2. **Transplant Test B (Parametric Weight-Level DB Cartridge & Hot-Swap)**: Keeping $\mathcal{M}_{\text{Core}}$ **100% frozen**, write a new atomic KB (`World A` or `World B`) strictly into $\mathcal{L}_{\text{DB}}$ `W_down` via either:
   - **T1 (`kv_ridge`, zero SGD)**: $\Delta W_{\text{down}} = V K^\top (K K^\top + \lambda_{\text{core}} C_{\text{core}} + \lambda I)^{-1}$, projecting updates into the nullspace of Core activations.
   - **T2 (`mlp_db_cartridge`)**: Low-rank `down_proj` adapter on $\mathcal{L}_{\text{DB}}$ fitted *exclusively* on paraphrased atomic declarative facts (zero reasoning/multi-hop examples).
   Evaluate **atomic recall**, **zero-shot compositional reasoning**, **hot-swap flip rate** (`db_A → db_B`), and a **Core-ablated negative control**.

**Testable Predictions**:
- `P4.1`: Distinct `C_conf vs C_cons` linear separability emerges in mid-to-upper layers (Conflict/Arbitration Gate).
- `P4.2`: `M_core` reduces `C_conf` override rate relative to `M_base`.
- `P4.3`: Attaching `db_A` vs `db_B` to the *same frozen* `M_core` enables zero-shot compositional reasoning over the newly transplanted facts and cleanly flips conclusions under `db_A ↔ db_B` hot-swap, while preserving `R_acc` and leaving old `F_acc` suppressed.
- `P4.4`: An epistemic sensor $U_{\text{DB}}(x)$ fitted strictly on `CAL` separates `F` from `R` and `C_conf` on `EVAL` (high AUROC), supporting abstention when parametric DB support is absent.

---

### Formalism $F_5$ — Shared Backbone + Library of Composable Circuits ("Books on a Shelf") & Two-Regime System-1 Sparsity

**Origin**: Following [`@shonuudle`'s pivot (2026-12-25)](https://x.com/shonuudle/status/2136609707129196853) and the `Cale_Experimentation` prototype results (`smorgasbord-6b-specialists` and `micro-jev-99.5pct`). Rather than *one* monolithic Reasoning Core wrapped in trivia, a large model may be a **shared, untouched routing backbone** paired with a **library of separable specialist circuit "books"** that can be pulled individually, composed algebraically, or compressed to extreme sparsity for single-pass System-1 decisions.

**Mathematical Statement**:
- For task family/subtype $t \in \mathcal{T}$, a small donor set induces a sparse circuit mask $M_t \subset \{1,\dots,L\} \times \{1,\dots,d_{\text{ff}}\}$ via pullback energy $E_{\text{pull}, t}^{(\ell)}(c)$.
- **Specialist Diagonal**: $M_t$ preserves performance on task $t$ while degrading orthogonal tasks $t' \neq t$.
- **Algebraic Composition**: Merging books $M_{t_1 \oplus t_2}$ derived from $\text{norm}(E_{t_1}) + \text{norm}(E_{t_2})$ at the *same* parameter budget recovers **both** capabilities (potentially superadditively on hybrid queries).
- **Two Regimes**: Free-form autoregressive generation requires moderate sparsity, whereas **single-forward-pass typed decisions (System-1)** survive extreme MLP deletion ($80\%$–$98\%$ pruned on dense models, $99.5\%$–$99.9\%$ routed pruned on MoE models), with **pullback scoring outperforming loudness and random selection**.

**Testable Predictions (Distinguishing Single Core $F_2/F_4$ from Library of Circuits $F_5$)**:
- `P5.1` *(Subtype Circuit Overlap Matrix)*: Within-`R` Jaccard overlap of top-10% pullback MLP channels separates into distinct specialist clusters (`R_arithmetic`, `R_syllogism`, `R_ordering`, `R_boolean`) vs. `F_capital`/`F_element`/`F_general`, testing whether `R` is a single unified core or multiple books.
- `P5.2` *(Specialist Diagonal & Composition)*: Carving `R_arith`-only, `R_logic`-only, and `F`-only circuits at matched sparsity produces a strong diagonal accuracy matrix, and their algebraic merge `R_arith + R_logic` at the *same* budget preserves both `R_arith` and `R_logic` substantially better than either single specialist.
- `P5.3` *(Two-Regime System-1 Sparsity)*: Under extreme MLP deletion (`keep_ratio ∈ {0.20, 0.10, 0.05, 0.02}`), single-pass typed decisions (`R_boolean`, `R_ordering`, `C_conf` 1-hop) degrade far more gracefully than prose fluency (`L_ppl`), with `pullback > loudness > random`.

---

### Formalism $F_6$ — Ontology-to-Circuit Homomorphism (Causal Abstraction & Orthogonal Alignment)

**Hypothesis**: A structured semantic ontology $\mathcal{O} = (V, E, \tau)$ (e.g., OpenCyc's `isA` taxonomy, `disjointWith`, `inverse`, `transitive` axioms) should be **causally homomorphic** to a subspace/circuit inside any sufficiently capable LLM: upper ontological axioms/relations map to **Core** routing circuits, while leaf entity instances map to the **DB**.

**Efficient Alignment Pipeline (No Brute-Force Search Over $O(d)$)**:
1. **Compile $\mathcal{O}$ to a Symbolic Causal Graph $\mathcal{C}$** (analogous to Tracr/RASP for algorithmic specs): nodes are latent predicates/slots; edges encode inference rules (`A isA B, B isA C ⇒ A isA C`).
2. **Geometric Initialization (Procrustes / Gromov-Wasserstein)**: Whitening the LLM activations ($h_w = \Sigma^{-1/2} h$, matching Park et al. 2024's causal inner product) turns taxonomic parent-child relations into orthogonal increments. Pairwise graph distance matrices $D_{\mathcal{O}}$ vs. $D_{\text{LLM}}$ initialize candidate alignments cheaply via CKA / Gromov-Wasserstein or orthogonal Procrustes.
3. **Causal Verification via Low-Rank Rotation Search (DAS)**: Learn an orthogonal matrix $R \in O(d)$ restricting to a $k$-dimensional subspace so that **interchange interventions**—swapping the aligned coordinates of concept $X$ from prompt $a$ into prompt $b$—match the exact counterfactual prediction of $\mathcal{C}$ (`IIAcc`).

### Operational Definition of a Circuit (Removal-Signature Equivalence)

Define the **ablation signature** of any component set $S \subseteq \mathcal{V}$ (channels, heads, subspaces) over task suite $\mathcal{T} = \{t_1, \dots, t_m\}$:
$$\delta(S) = \big(L_{t_1}(M \setminus S) - L_{t_1}(M),\;\dots,\; L_{t_m}(M \setminus S) - L_{t_m}(M)\big)$$
A **minimal causal circuit** $C_t$ for task $t$ satisfies:
1. **Necessity (Removal)**: $\delta_t(C_t) \gg 0$ (removing it breaks $t$).
2. **Sufficiency (Faithfulness)**: $L_t(M|_{C_t}) \approx L_t(M)$ (keeping *only* $C_t$ + universal backbone preserves $t$).
3. **Specificity**: $\|\delta_{-t}(C_t)\|$ is small relative to $\delta_t(C_t)$ (separable from unrelated tasks).
4. **Backup / Synergy Detection (Hydra Effect)**: Two components $u, v$ belong to the same functional circuit even when $\delta_t(u) \approx 0$ and $\delta_t(v) \approx 0$ if their **interaction term** $I_t(u,v) = \delta_t(\{u,v\}) - \delta_t(u) - \delta_t(v) \gg 0$.

This defines circuits purely by **behavioral equivalence under removal**—making "circuit" invariant to whether computation is implemented in individual neurons, heads, or rotated subspaces.

---

## 5. Summary of Predictions Matrix

| ID | Formalism | Metric | Falsification Condition |
|---|---|---|---|
| `P0` | $H_0$ | `F`-drop vs `(R, C_conf)` Pareto vs `L`-only/mag/random | No formalism dominates $H_0$ controls |
| `P1.1–P1.3` | $F_1$ | Sliding-window MLP vs Attn causal ablation + norm ratios | Flat depth profile or Attn damage < MLP damage on `R/C_conf` |
| `P2.1–P2.3` | $F_2$ | Entropy diff at matched freq + contrastive carving Pareto | `H(F) >= H(R)` or carving <= `L`-only |
| `P3.1–P3.2` | $F_3$ | Held-out probe AUROC + Erase vs Keep-Proj fluency/R | Erase fails to beat Keep-Proj or fails vs $H_0$ |
| `P4.1–P4.4` | $F_4$ | Conflict AUROC + Transplant A/B + Hot-Swap + Negative ctrl | Zero-shot compositional transfer fails or matches Core-ablated ctrl |
| `P5.1–P5.3` | $F_5$ | Subtype Jaccard matrix + 3×3 specialist diagonal + System-1 curve | No diagonal / merge fails / pullback <= random at 90–98% cut |
