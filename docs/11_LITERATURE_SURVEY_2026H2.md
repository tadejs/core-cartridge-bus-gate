# 11 — Mechanistic Interpretability Literature Survey (2026 H2 & Key 2026 Venues)

> **Scope:** Recent literature from June–December 2026 (plus key earlier 2026 ICLR/ICML/NeurIPS papers) directly relevant to **Core–Cartridge–Bus (CCB)**—covering adapter/MLP memory capacity, mechanistic abstention, temporal depth of factual recall, multi-hop editing, reasoning-core extraction, and transcoder/attribution-graph methods.

---

## 1. Adapter & MLP Memory Capacity Laws *(Directly Benchmarks `exp10`)*

* **Tan, Du & Feng (Jul/Oct 2026) — *"How Many Bits Can an Adapter Write? Measuring the Capacity and Memorization of Parameter-Efficient Fine-Tuning"*** (`arXiv:2607.21351`)
  * **Finding:** Measures directly in bits how much information LoRA adapters write into a frozen base model: roughly **2.0–3.4 bits per trainable parameter** (lower than full fine-tuning). Critically, **MLP layers store significantly more information per parameter than attention layers** at matched parameter budget.
  * **Corroborates CCB:** Independently justifies placing CCB cartridges strictly on mid-layer MLPs rather than splitting budget into attention (`q/k/v/o_proj`).
  * **Improves CCB:** Gives an exact external benchmark (`2.0–3.4 bits/param`) for `exp10`'s `HC-256` capacity law! If CCB hits ~1–2 bits/param *with* KL + negative-relation guardrails active, that cleanly quantifies the "safety tax" of non-destructive, abstention-aware cartridges.

* **Xu et al. / ZJUNLP (May 2026) — *"How LoRA Remembers? A Parametric Memory Law for LLM Finetuning"*** (`arXiv:2605.30260`)
  * **Finding:** Uses LoRA as a controlled latent-space memory probe; establishes a power law tying loss reduction to effective parameter count and sequence length, plus deterministic token-level phase transitions for exact verbatim recall.
  * **Improves CCB:** Suggests reporting both smooth continuous loss reduction and the sharp **top-1 verbatim phase transition** across rank `r` and fact count `N` in `exp10`.

* **Back et al. (Mar/Jul 2026, ICML 2026) — *"Understanding LoRA as Knowledge Memory: An Empirical Analysis"*** (`arXiv:2603.01097`)
  * **Finding:** Evaluates LoRA specifically as a modular parametric knowledge memory for dynamic factual updates outside RAG context windows.
  * **Corroborates CCB:** Validates the framing of low-rank adapters as modular K/V stores (`exp11` compares standard/hardened LoRA head-to-head against CCB).

---

## 2. Mechanistic Abstention, Hallucination & Provenance *(Path to Single-Pass Firewall)*

* **Nguyen et al. (NeurIPS 2026) — *"The Commit-Abstain Circuit: Why Language Models Hallucinate Instead of Abstaining"*** (`arXiv:2609.32964`)
  * **Finding:** Frames hallucinations as "unsupported commitments" driven by a sparse, localized **Commit-Abstain Circuit (CAC)** of attention heads and MLP sublayers across multiple model families. Uncovers an *accumulate-yet-undercorrect* dynamic: early layers build commitment pressure that later abstention signals fail to overturn.
  * **Improves CCB:** Explains why CCB's external Provenance Firewall works so reliably (`ECE 0.039–0.113`, `OLD_WORLD 0.97–1.00`)—and points directly to replacing CCB's extra bare-prefill pass (`scale=0`) with a **single-pass Provenance Head** tapping the CAC commitment/abstention balance!

* **Itai, Hirako & Yamagiwa (Nov 2026) — *"Abstention Direction in Large Language Models: Mechanistic Interpretability of Abstention Across Query Ambiguity, Knowledge Limits, and Safety Alignment"*** (`arXiv:2611.20441`)
  * **Finding:** Computes a generalized linear "abstention direction" across three causes of unanswerability (query ambiguity, knowledge limits, safety alignment) and finds a shared middle-layer directional component via activation steering.
  * **Tension worth testing vs. ICML 2026 Workshop:** Contrast with *"Two Refusals or One? Safety vs. Epistemic Abstention Directions in LLM Activations"* (ICML 2026 MI Workshop), which finds safety refusal and epistemic abstention are linearly separable and dissociable under guardrail ablation.
  * **Improves CCB:** Suggests testing whether mounting a cartridge shifts the native middle-layer epistemic abstention direction—and whether steering along that direction improves `IN_DB` vs. `KNOWN_ENT_UNSTORED_REL` separation without hurting safety.

* **Abstention Inflation (late 2026) & *ConfuseBench* (2026)**
  * **Finding:** Shows surface `"Unknown"` / refusal training can trigger a *late-layer output override* that causes models to abstain even when they know the answer (**abstention inflation**). *ConfuseBench* distinguishes three distinct root causes of uncertainty: (1) missing context/documents, (2) true parametric knowledge gaps, and (3) query ambiguity.
  * **Improves CCB:** Directly warns why SFT `"I don't know"` refusal training (our Arm L2 in `exp11`) is brittle to prompt formatting—and suggests upgrading CCB's Firewall output label from one generic `"I don't know"` to a **typed reason** (`unmounted_entity`, `unstored_relation`, `pretrained_out_of_scope`, `ambiguous_query`).

---

## 3. Temporal Depth of Factual Recall & Entity Bleed

* **Divyansh Agarwal (Sep 2026, ICML 2026 MI Workshop) — *"Relation Before Entity: Deferred Commitment in Language Model Factual Recall"*** (`arXiv:2609.17537`)
  * **Finding:** Using causal patching across decoder-only LLMs, shows **relation-type information becomes generation-controlling 10–16 layers (31–44% of depth) earlier** than entity-specific answer information. Entity info is already present locally (90–100% patchable early) but exhibits **deferred commitment** until routed to the final token later.
  * **Corroborates & Improves CCB:** Directly refines our understanding of **entity-keyed bleed** (*"Varia's mayor?"* → *"Boreal"*). In natural prompts where the relation appears *before* the entity, mid-layers (`ℓ/L ≈ 0.17–0.35`) already carry relation state—meaning CCB's negative-relation penalty (`‖ΔW·a_neg‖²`) is most critical specifically on **entity-first templates** (where relation tokens arrive *after* the entity) and suggests **relation-conditioned cartridge routing**!

---

## 4. Multi-Hop Knowledge Editing & Q–V Circuits

* **Yang et al. (ICLR 2026) — *"ACE: Attribution-Controlled Knowledge Editing for Multi-hop Factual Recall"*** (`arXiv:2510.07896`; building on **IFMET**, Zhang et al., `arXiv:2410.06331`)
  * **Finding:** Single-hop locate-then-edit methods target shallow/mid MLPs, whereas multi-hop recall retrieves implicit subjects from **deeper MLP layers**. Maps neuron-level **Query–Value (Q–V) pathways** where implicit subjects act as query neurons firing downstream value neurons.
  * **Corroborates CCB:** Independently explains why CCB's mid-layer (`L04–08`) cartridges achieve `100%` single-hop recall yet collapse in 1-pass latent multi-hop (`0.12–0.21` flip). **Key tradeoff:** ACE/IFMET edit *deeper* layers for latent 1-pass multi-hop at the cost of extra complexity and potential entanglement, whereas CCB keeps multi-hop on the **2-pass explicit token Bus (`CoT-BUS`, `1.00` closed-set / `0.67–1.00` auto on 8B)** with exact reversibility.

* **"Knowing–Using Gap" & Circuit Misalignment (2025–2026)**
  * **Finding:** Using self-patching and SAEs, shows newly injected facts can sit inside model weights without wiring into the downstream reasoning subgraphs that consume them.
  * **Corroborates CCB:** Explains why explicit Pass-1 readout + Pass-2 bare Core execution avoids circuit misalignment entirely.

---

## 5. Reasoning Core Extraction, MoE Pruning & Knowledge Conflict

* **Shonu Sengupta (`ParkingSoman` on GitHub, 2026) — `ParkingSoman/Cale_Experimentation` & `parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16`** (derived from `Qwen/Qwen4-35B-A3B`, Apache-2.0)
  * **Finding:** Zero-SGD geometric pruning extracts a `2.961B` pure-BF16 standalone reasoning core (36L, `PLE=OFF`) with `0/13` memorized trivia leaks and cold `26.2 tok/s` execution on Apple M5. Currently under live CCB cartridge evaluation in `exp09`.
* **Pruning vs. Merging in MoEs & Reasoning Models:**
  * ***REAP the Experts*** (2025/2026) and ***SHAPE*** (2025/2026) find dropping low-utility experts outperforms expert merging for generative/reasoning tasks.
  * ***Reasoning Models Can be Accurately Pruned Via Chain-of-Thought Reconstruction*** (`arXiv:2509.12464`) shows input-only calibration breaks long-CoT reasoning and must include on-policy CoT activations.
* **Memory Heads vs. Context Heads (Knowledge Conflict):**
  * Path-patching and head-pruning interventions (`PH3`, `JuICE`) confirm late-layer attention heads arbitrate between parametric MLP priors and contextual overrides—corroborating CCB's **Attention Purity Law** (100% frozen attention) and why editing attention degrades `C_conf`.

---

## 6. Transcoders, Attribution Graphs, Critical SAE Surveys & Causal Subspaces

* ***"Sparse Autoencoders for Mechanistic Interpretability in NLP: A Critical Survey"*** (Oct 2026, 138 studies) — systematically maps dictionary design, sparsity, recoverability, and downstream utility limits of SAEs.
* ***"Sparse Autoencoder Attribution Graphs Are Decided at the Margin"*** (Oct 2026) & ***DifFRACT*** (Oct 2026, extending timestep-conditioned transcoders to diffusion transformers) & ***Circuit Oracle*** (late 2026, automated multi-agent querying of attribution graphs).
  * **Improves CCB:** Instead of raw dense MLP activation vectors for `K_train` (`18.7–37.4 MB` at `N=384–768` in `exp10`!), sparse transcoder / feature-basis signatures could simultaneously make `K_train` tiny **and** enable interpretable domain routing across multiple cartridges.
* ***"The Non-Linear Representation Dilemma: Is Causal Abstraction Enough?"*** (2025/2026) & ***"Decomposing Representation Space into Interpretable Subspaces with Unsupervised Learning"*** (`arXiv:2508.01916`)
  * **Improves CCB:** Strengthens our caveat on the `8-D` DAS `isA` subspace result (`exp05`): confirms that supervised linear rotations need frozen-`R` cross-task transfer tests (and ideally unsupervised subspace comparison) to rule out optimization artifacts.

---

## Top 5 Actionable Upgrades for CCB

| Source Paper | Concrete CCB Upgrade | Expected Benefit | Effort |
| :--- | :--- | :--- | :---: |
| **Tan, Du & Feng (`arXiv:2607.21351`)** | Benchmark `exp10` against the published **2.0–3.4 bits/param** LoRA ceiling | Quantifies exact capacity "safety tax" of KL + negative-relation anchors | Low |
| **Nguyen et al. (`arXiv:2609.32964`, CAC)** | Probe the **Commit-Abstain Circuit** to build a **single-pass Provenance Head** | Eliminates the extra bare-prefill (`scale=0`) pass during Firewall scoring | Med |
| **Agarwal (`arXiv:2609.17537`, ICML 2026)** | Test **relation-first vs. entity-first** prompts in `exp10` & add relation-keyed routing | Cuts unstored-relation bleed & sharpens `K_train` matching | Low |
| **Itai et al. (`arXiv:2611.20441`) & *ConfuseBench*** | Upgrade Firewall output from flat `"I don't know"` to **typed abstention reason** + steerability check | Distinguishes unmounted entity vs. unstored relation vs. pretrained trivia vs. ambiguity | Low |
| **Yang et al. (`arXiv:2510.07896`, ACE)** | Optional **deep-layer Q–V ablation** vs. 2-pass `CoT-BUS` on multi-hop tasks | Tests whether adding a tiny deep-MLP patch closes the `auto` multi-hop gap without losing exact reversibility | High |
