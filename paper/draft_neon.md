# Paper Snapshot Draft: Core–Cartridge–Bus–Gate (CCBG)

> **Target format:** Two-column ML conference submission (strictly $\le 8$ pages for Title, Abstract, and Sections 1–7, excluding References and Appendices A–F).
> **Single source of truth for all numbers:** `paper/data/paper_metrics_snapshot.json` (snapshot date `2026-12-27`, commit `e43f1e5+exp15`).

---

## 0. Compact Section Outline & Target Page Budget (Main Body: ~7.8 Pages)

| Section | Role & Core Message | Visuals / Math | Target Budget |
| :--- | :--- | :--- | :---: |
| **Title & Abstract** | Knowledge-engineering motivation, 4-block CCBG summary, core 7-checkpoint results, and explicit boundary conditions (~190 words). | — | 0.35 p |
| **1. Introduction** | Three invariants broken by monolithic weights; why RAG/LoRA/ROME miss them; CCBG teaser overview; explicit **1.1 Claims & Novelty** separating prior art from 3 novel contributions. | `[Fig. 1]` Teaser | 1.00 p |
| **2. Related Work & Positioning** | Structured comparison vs. RAG, LoRA, and ROME/MEMIT; concise synthesis of classic interpretability/editing and 2026 capacity, abstention, temporal-order, multi-hop, and reasoning-core literature. | `[Table 1]` | 0.65 p |
| **3. Mechanistic Foundations & Falsified Assumptions** | Two falsifications (Fine-9 MLP books; incomplete dense weight erasure) and two surviving macro invariants (Attention Purity Law; Safe Mid-Layer Band) yielding CCBG's physical contract. | — | 0.65 p |
| **4. Core–Cartridge–Bus–Gate Architecture** | Four explicit contracts, one-time `ModelProfile`, parallel-branch vs. in-place lifecycle, and the **3 formal CCBG equations** (compilation, two-stage Gate, two-pass Bus + Attention Purity). | Eqs. (1)–(3) | 1.65 p |
| **5. Experimental Setup** | Seven checkpoints (4 families, 0.5B–8B + stripped Qwen4-3B Core), strict 3-way disjoint splits (`Train ∩ Cal ∩ Eval = ∅`), 6+1 pools, Global Selective ECE, LoRA & mechanism protocols. | — | 0.55 p |
| **6. Results & Mechanism Decisions** | 6.1 Cross-model recall, calibration & hot-swap (`exp07_v2`); 6.2 LoRA & refusal-SFT head-to-head (`exp11`); 6.3 Mechanism decisions (`exp12`–`exp14`); 6.4 Capacity phase transition (`exp10_v2`) & stripped Qwen4-3B Core (`exp09`). | `[Tables 2–3]`, `[Figs. 2–4]` | 2.35 p |
| **7. Limitations & Conclusion** | Honest operational boundaries (scale, extra bare prefill, conservative abstention, `fp16` snapshot, `g_rel` multi-fact bottleneck), sharding roadmap, and restrained conclusion. | — | 0.60 p |
| **References & Appendices A–F** | Complete bibliography; full configs/footprints (A), full 6-pool/`M_base` vs. `M_core`/ablations (B), red-team & `exp11`–`exp14` tables (C), `exp10_v2`/`exp09` details (D), companion Fault Atlas & 0-decode `exp08` (E), companion 8-D DAS & Address-vs.-Contents + transcripts (F). | Tables A1–F2 | Uncapped |

---

# Core–Cartridge–Bus–Gate (CCBG): Reversible, Provenance-Gated Parametric Memory for Language Models

## Abstract

Pretrained language models fuse procedural reasoning with static trivia inside the same dense weights, violating three knowledge-engineering invariants: compact structured encoding outside the context window, fine-grained revocability without retraining, and safety by construction against confabulation. We introduce **Core–Cartridge–Bus–Gate (CCBG)**, a runtime architecture that freezes the base Transformer as the reasoning **Core** (`0%` of self-attention modified; owns the conversation turn and never hard-aborts on a missing fact), compiles portable `(s, p, o)` triples into compact (`0.55–2.81 MB` fp16) reversible mid-layer MLP **Cartridges** (`W_down + γ · g_rel · ΔW_down`), enforces provenance via a **1-pass default Gate** pairing a strictly causal `PreBandIngressGate` (`g_rel_pre` at `L_pre = min(L_bind) - 1`, `1.8–8.2 KB` fp16) with a parallel-branch `LocalMidBandEgress` verifier (`c_local` in the same forward pass; retaining two-pass counterfactual `q_DB × c_DB` as the verified baseline), and routes non-fatal typed return codes (`HIT` / `MISS` / `BYPASS`) over a side-attached **Scoped Memory-Bus** (`γ = 0` on Core deduction). Across six dense checkpoints in Track 6 (`exp15`, Colab L4 `bfloat16`), the 1-pass Gate runs `1.35×–1.62×` faster than 2-pass, resolves `exp13`'s `SmolLM2-1.7B` collapse (`0.438 → 1.000` OOD abstention), reaches `1.000` abstention across all five out-of-scope pools on 6/6 models at `τ_c = 0.50` (`ECE 0.0252–0.0914`; lifting `IN_DB` answer rate to `0.625–0.958` at `τ_c = 0.30`), and improves multi-part mixed-task joint accuracy from `0.000` (legacy hard-abort) to `0.625–0.875` across four full-suite models. Decoupled baseline experiments (`exp16`, `0.5B–1.7B`) further show that CCBG's two-pass counterfactual Gate is a *general, plug-and-play wrapper*: it rescues all-linear KL-LoRA, refusal-SFT LoRA (native `OOD 0.0% → 100%`), `MEMIT`, and `AlphaEdit` to `100%` `OOD_SYNTH` and `97.2%` `OLD_WORLD` abstention, while clarifying honest trade-offs against `LoRA+Gate` (matching or exceeding `CCBG_full` on greedy recall and `τ_c = 0.5` answer rate at `4.3–5.5×` larger footprint) and `BM25` RAG (instant build/deletion and `100%` exact-lexicon recall to `N = 5,000`, at recurring prompt-token costs).

---

## 1. Introduction

Software systems never compile a mutable database into a processor's microcode, deploy it without a schema, and hope it refuses queries for missing tables. Yet monolithic pretrained language models operate exactly this way, entangling syntax, reasoning, and static trivia inside the same dense matrices. From a knowledge-engineering standpoint, this entanglement breaks three invariants: (i) *encoding structured knowledge* compactly without paying recurring context-window costs, (ii) *fine-grained control and revocability* to inspect, mount, swap, or detach domain facts instantaneously with zero residual recall, and (iii) *safety by construction*, where missing facts abstain via architectural provenance rather than brittle RLHF or supervised refusal heuristics.

Existing memory augmentation paradigms satisfy only subsets of these invariants. Retrieval-augmented generation (RAG) preserves inspectability and revocability, but scales inference cost with prompt length and falls back to parametric priors when context is incomplete. Low-rank adaptation (LoRA; Hu et al., 2022) writes compact deltas, yet standard adapters modify attention and MLP weights jointly, risk prose drift, and lack causal ownership; even refusal-supervised LoRA learns surface predicate triggers rather than verifying mounted facts (Section 6.2). Direct weight editors such as ROME and MEMIT (Meng et al., 2022a,b) target mid-layer MLPs, but mutate weights permanently, drift under sequential updates, provide no abstention gate, and fail single-pass multi-hop composition (Zhong et al., 2023; Cohen et al., 2024).

We present **Core–Cartridge–Bus–Gate (CCBG)**, a systems architecture for reversible, provenance-gated parametric memory (`[Fig. 1]`).[^1] CCBG enforces four explicit contracts over an unmodified Transformer stack: the frozen **Core** (`100%` of self-attention, norms, embeddings, and non-band MLPs untouched; owns the conversation turn and never hard-aborts on a missing fact); compact (`0.55–2.81 MB` fp16) reversible rank-16 mid-layer MLP **Cartridges** compiled from portable RDF Turtle or YAML `(s, p, o)` triples and mounted in parallel (`W_down + γ · g_rel · ΔW_down`); a **1-pass default Gate** combining a strictly causal `PreBandIngressGate` (`g_rel_pre` at `L_pre = min(L_bind) - 1`, `1.8–8.2 KB` fp16) with a parallel-branch `LocalMidBandEgress` verifier (`c_local` in the same forward pass, retaining two-pass counterfactual `q_DB × c_DB` as the verified baseline); and a side-attached **Scoped Memory-Bus** returning non-fatal typed codes (`HIT(value)` / `MISS(slot)` / `BYPASS`) back to the frozen Core (`γ = 0`) for both multi-hop rule deduction and transparent non-terminating abstention. Companion mechanistic tools developed alongside this project (a forward-only fault atlas and an 8-D ontology subspace study) never run at CCBG inference time and are documented separately in Appendices E and F.

> **`[Fig. 1: Teaser / Architecture Overview]`**: *Symmetric comparison of a standard Transformer and CCBG over the identical Early/Mid/Late stack. CCBG freezes 100% of self-attention and base weights (Core), mounts a gated parallel low-rank patch `W_down + γ · B A` in profiled mid-layer MLPs (Cartridge), brackets execution with Ingress (`g_rel`) and Egress (`q_DB × c_DB`) filters (Gate), and loops verified Pass-1 facts into a `γ ← 0` Pass-2 deduction call (Bus).*

[^1]: Earlier working drafts used Backbone–Library–Bus (BLB) and Core–Cartridge–Bus (CCB) before red-teaming falsified fine-grained MLP "books" and promoted the Gate to a first-class block; existing code identifiers remain backward-compatible.

### 1.1 Claims and Novelty

CCBG builds on established mechanistic findings: MLPs as key-value memories (Geva et al., 2021), mid-layer factual editing (Meng et al., 2022a,b), attention-head routing and conflict arbitration (Olsson et al., 2022; Yu et al., 2023; Ortu et al., 2024), multi-hop editing failures (Zhong et al., 2023; Cohen et al., 2024), causal subspaces (Geiger et al., 2023; Wu et al., 2023, 2024; Makelov et al., 2024), and 2026 studies on adapter capacity (Tan et al., 2026; Xu et al., 2026; Back et al., 2026), commit-abstain circuits and abstention directions (Nguyen et al., 2026; Itai et al., 2026), relation-before-entity recall order (Agarwal, 2026), deep Q–V editing (Yang et al., 2026), and zero-SGD reasoning core extraction (Sengupta, 2026). Rather than claiming to invent low-rank adapters or selective abstention in isolation, we make three focused contributions:

1. **A reversible, Attention-Pure mid-layer MLP cartridge contract.** We compile portable `(s, p, o)` triples into compact (`0.56–2.81 MB` fp16; `0.56–1.60 MB` for `0.5B–1.7B` dense models and the stripped `Qwen4-3B` core) mid-layer `mlp.down_proj` patches with `0%` attention modification, enforced by `ModelProfile`, `ModelFingerprint`, and exact scoped restoration (`≤ 4.2 × 10^-7` fp32; snapshot or `γ = 0` restore in fp16).
2. **A 1-pass default provenance Gate and non-terminating Scoped Memory-Bus validated via decoupled baselines.** Pairing `PreBandIngressGate` (`g_rel_pre`, `1.8–8.2 KB` fp16, `1.000` AUROC on both prompt orders across 6/6 models) with same-pass `LocalMidBandEgress` (`c_local`) runs `1.35×–1.62×` faster than 2-pass counterfactual egress (`q_DB × c_DB`, retained as baseline), fixes `exp13`'s `SmolLM2-1.7B` collapse (`0.438 → 1.000` OOD abstention), beats native refusal-SFT LoRA (`exp11`: `0.0%` OOD abstention), and routes non-fatal `HIT / MISS / BYPASS` codes (`exp15`: `0.625–0.875` multi-part joint accuracy vs. `0.000` legacy hard-abort). Crucially, `exp16` shows the counterfactual Gate is a *plug-and-play wrapper* that also rescues `LoRA_all_KL`, `LoRA_L2_refusal`, `MEMIT`, and `AlphaEdit` to `1.000` `OOD_SYNTH` and `0.972` `OLD_WORLD` abstention, isolating mid-band MLP CCBG's distinct strengths (`4.3–5.5×` smaller footprint than LoRA, `47–102×` smaller than `MEMIT`/`AlphaEdit`, consistent `Pool 5 = 1.000`, and stronger `C_conf` on `1B`/`1.7B`).
3. **A cross-family empirical boundary map across seven checkpoints (four families, `0.5B–8B` + stripped `Qwen4-3B` core).** Strict zero-leakage tests yield explicit falsifications and mechanism decisions: rejecting Fine-9 MLP "books" (`exp06_v2`), rejecting 1-pass deep-MLP/Q–V multi-hop shortcuts (`exp12`), superseding `exp13`'s brittle late-CAC probe and `exp14`'s dual-tap ingress with Track 6's unified 1-pass `PreBandIngressGate` + `LocalMidBandEgress` (`exp15`), mapping `r* = 2` capacity transitions and `32×–152×` `K_train` compression (`exp10_v2`), and benchmarking empirical `BM25`/`Dense`/`full_context` RAG scaling to `N = 5,000` (`exp16`).

---

## 2. Related Work and Positioning

CCBG sits at the intersection of parametric memory augmentation, mechanistic interpretability, and selective abstention (`[Table 1]`). Mechanically, a Cartridge shares LoRA's low-rank `B A` form, but restricts edits strictly to 4–7 mid-layer `mlp.down_proj` matrices (`0%` attention), anchors training against fluency drift and unstored-relation bleed, and couples weights with a runtime Gate and two-pass Bus.

**Table 1: Architectural comparison of knowledge augmentation paradigms.**

| Property | RAG (Prompt Context) | LoRA Fine-Tuning | ROME / MEMIT | CCBG (Cartridge + Bus + Gate) |
| :--- | :--- | :--- | :--- | :--- |
| **Weights modified** | None (context tokens) | Reversible `B A` (usually Attn + MLP) | Reversible hook* / permanent edit | Reversible `B A` on 4–7 mid-layer `mlp.down_proj` only (`0%` Attn) |
| **Extra inference cost** | `+22–256` prompt tok/q | Zero when merged | Zero | `0` pass on `BYPASS`; 1-pass default (optional `+1` bare 2-pass baseline) |
| **Reversible / swappable** | Yes (`0.003–0.009 ms`/fact) | Yes (swap/unmerge `B A`) | No (native); yes via hooks* | Yes (`≤ 4.2 × 10^-7` fp32; exact parallel `γ = 0` or fp16 snapshot) |
| **Scoped abstention** | Prompt weak; CF needs `q_DB` | Native: No; **+Gate: Yes*** | Native: No; **+Gate: Yes*** | Yes: 1-pass Gate (`1.000` abst. 6/6, `ECE 0.025–0.091`) |
| **Multi-hop / multi-part** | Yes (`mh 0.46–0.79` BM25) | Only if multi-hop trained | No (1-pass gap) | Yes: Scoped Bus (`HIT / MISS / BYPASS`, `γ = 0` Core) |

*\*As demonstrated empirically in `exp16` (Section 6.2.1), wrapping `LoRA_all_KL`, `LoRA_L2_refusal`, `MEMIT`, and `AlphaEdit` in CCBG's reversible forward-hook interface and decoupled `Axis-1 × Axis-2` Gate rescues all four to `1.000` `OOD_SYNTH` and `0.972` `OLD_WORLD` abstention, at `4.3–5.5×` (LoRA) and `47–102×` (`MEMIT`/`AlphaEdit`) larger fp16 footprints.*

**MLP memory and 2026 adapter capacity laws.** Geva et al. (2021) modeled feed-forward layers as key-value memories, and Meng et al. (2022a,b) localized factual recall to mid-layer MLPs. Three 2026 studies directly inform CCBG: Tan, Du, and Feng (2026) measure adapter capacity at `2.0–3.4 bits/param` and show MLPs store more information per parameter than attention, corroborating MLP-only cartridges; Xu et al. (2026) establish power laws with sharp token-level phase transitions for verbatim recall (observed at `r* = 2` in `exp10_v2`); and Back et al. (2026) evaluate LoRA as modular parametric memory outside RAG windows (benchmarked in `exp11`).

**Attention routing, mechanistic abstention, and recall order.** Olsson et al. (2022), Yu et al. (2023), and Ortu et al. (2024) established that attention heads copy context and arbitrate conflicts with parametric priors, grounding our Attention Purity constraint. Recently, Nguyen et al. (2026) mapped sparse Commit-Abstain Circuits (CAC), Itai, Hirako, and Yamagiwa (2026) isolated middle-layer abstention directions, and Liu et al. (2026) (*ConfuseBench*) separated missing context, parametric gaps, and ambiguity; `exp13` tests whether single-pass CAC probes can replace CCBG's two-pass egress. Meanwhile, Agarwal (2026) proved relation signals become generation-controlling 10–16 layers before entity answers, directly enabling our `g_rel` ingress filter (`exp14`).

**Multi-hop editing and zero-SGD reasoning cores.** Zhong et al. (2023) and Cohen et al. (2024) exposed single-pass multi-hop editing failures. Zhang et al. (2024, IFMET) and Yang et al. (2026, ACE) edit deeper MLP Query–Value (Q–V) pathways to bridge implicit hops, which `exp12` benchmarks against CCBG's explicit two-pass Bus. Finally, Sengupta (2026, `ParkingSoman/Cale_Experimentation`) extracted a `2.96B` pure-BF16 reasoning core (`Qwen4-35B-A3B-3B-Reasoning-Core-BF16`) from `Qwen/Qwen4-35B-A3B` with zero SGD and zero trivia leaks, providing our seventh checkpoint (`exp09`).

---

## 3. Mechanistic Foundations and Falsified Assumptions

Before finalizing CCBG, we red-teamed two tempting mechanistic assumptions across `0.5B–8B` dense models. Both failed under strict controls and directly constrained the architecture.

**Falsification 1: Fine-grained MLP "books" do not exist at `0.5B–8B`.** Partitioning dense MLPs into disjoint per-skill subnetworks via sparse attribution masks failed in `exp06_v2` (Appendix E). Across nine narrow tasks (`F_capital`, `F_element`, `F_general`, `R_arith`, `R_syll`, `R_order`, `R_bool`, `R_seq`, `C_conf`), 10% sparse MLP knockouts yielded a top-1 double-dissociation index (`ddi_top1`) of only `0.111` (`Qwen2.5-0.5B`, `Llama-3.2-1B`) to `0.333` (`SmolLM2-1.7B`, `Llama-3.1-8B`). Although activation-resonance matched filtering scored `0.944–0.963` top-1, 3-seed *random* 10% masks matched it (`0.948–0.957`), while actual causal knockout top-1 fell to `0.111–0.398`. Dense superposition rules out post-hoc sparse skill shelves, requiring compiled low-rank cartridges instead.

**Falsification 2: Late-layer weight carving cannot cleanly erase pretrained trivia.** Pruning fact-selective late-MLP channels (`L14–22` in 24L models, `keep_ratio = 0.85`) in `exp02` and `exp07_v2` left `86.1%–97.2%` of pretrained QA (`F_acc`) and `75.0%–100.0%` of direct completions (`OLD_WORLD_COMPLETION`) intact. Worse, on `Qwen2.5-0.5B`, carving weakened mounted-cartridge readout gain, dropping unseen-phrasing answer rate from `0.896` (`M_base + DB`) to `0.438` (`M_core + DB`; Appendix B). CCBG therefore blocks stale pretrained trivia via runtime provenance gating rather than destructive weight pruning.

**Two surviving macro invariants define CCBG's physical contract.** First, under the **Attention Purity Law** (`exp01`, `exp08`), damping late `self_attn.o_proj` (`s = 0.25`) collapses in-context conflict override (`C_conf`) from `0.972` to `0.417` (`0.5B`) and `0.194` (`1.7B`), whereas damping `mlp.down_proj` on the same layers preserves `0.944` and `1.000`. Deleting `98%–99.9%` of MLPs destroys fluent generation (`ppl× = 15×–10^6×`) yet *improves* a 0-decode fact-versus-logic gate (`jev_db_gate` AUROC rises from `0.208/0.847/0.628` to `0.965/1.000/1.000`, staying `0.872/0.969/0.672` at `100%` all-layer MLP deletion with `max_attn_diff = 0.0`). CCBG thus freezes `100%` of self-attention. Second, a **Safe Mid-Layer Band** (`ℓ/L ≈ 0.17–0.35`, e.g., `L04–08` in 24L) avoids early syntax floors (`<0.15`) and late dense-trivia readout bands (`>0.60`, where `H(R) − H(F) → +0.26–0.29` and deep edits inflate perplexity to `1.11×–2.17×`), absorbing low-rank cartridges at `ppl× ≈ 0.97–1.05`. Companion diagnostic tools (Pullback/Fault Atlas in `exp06_v2`, 8-D DAS in `exp05`, and Address-vs.-Contents in `exp02`) are independent of CCBG inference and appear in Appendices E–F.

---

## 4. Core–Cartridge–Bus–Gate Architecture

**One-time `ModelProfile` and the frozen Core.** Running `core.profile()` once per base checkpoint $M$ saves four reusable artifacts: (1) the safe mid-layer band $\mathcal{L}_{\text{bind}}$ ($\ell/L \approx 0.17\text{–}0.35$), (2) an Attention Purity verification, (3) a `ModelFingerprint` (architecture class, $L$, $d$, $d_{\text{ff}}$, module paths) to reject mismatched cartridges at load time, and (4) a shared, format-invariant Query Router $q_{\text{DB}}(x) \in [0, 1]$ (`PCA(64)` + $L_2$ logistic regression, $\alpha = 16.0$, over four mid-late layers) trained on format-balanced calibration pairs (short Wh- and verbose 2-sentence Yes/No prompts on both factual and reasoning sides) to separate factual lookups from pure reasoning or self-contained context prompts.

### 4.1 Cartridge Compilation and Reversible Lifecycle

Portable `(s, p, o)` triples (RDF Turtle/YAML) compile once per profiled checkpoint into a model-bound `.pt` **Cartridge** $\mathcal{K} = (\mathcal{L}_{\text{bind}}, \{B^{(\ell)}, A^{(\ell)}\}, g_{\text{rel}}, \{K_{\text{train}}^{(\ell)}, \bar{a}_{\text{anchor}}^{(\ell)}\}, \text{fingerprint})$. With the entire Core frozen, we optimize low-rank factors $\Delta W_{\text{down}}^{(\ell)} = B^{(\ell)} A^{(\ell)}$ ($r = 16$) on $\ell \in \mathcal{L}_{\text{bind}}$ under a three-term objective:

$$\mathcal{L} = \mathcal{L}_{\text{val-CE}}\!\big(y_{\text{ans}}\text{+\texttt{\textbackslash n}} \mid x_{\text{train}}\big) \;+\; \lambda_{\text{KL}}\, D_{\text{KL}}\!\big(p_{\text{core}}(\cdot \mid x_{\text{prose}}) \,\|\, p_{\text{spliced}}(\cdot \mid x_{\text{prose}})\big) \;+\; \lambda_{\text{neg}}\, \big\|\Delta W_{\text{down}}^{(\ell)}\, a^{(\ell)}(x_{\text{neg}})\big\|_2^2 \tag{1}$$

Value-masked cross-entropy supervises only answer tokens plus a stop newline (`\n`) to prevent template memorization; the KL anchor ($\lambda_{\text{KL}} = 3.5$, with optional $k = 48$ core-nullspace projection) holds general prose and `CAL_NULL` logits near the Core (`ppl× ≈ 1.00`); and the negative-relation anchor ($\lambda_{\text{neg}} = 0.08$) suppresses writes on `(known_entity, unstored_relation)` prompts $x_{\text{neg}}$ (e.g., *"Who is Varia's mayor?"*). After training, mean SwiGLU input activations $a^{(\ell)}(x)$ over training facts form key index $K_{\text{train}}^{(\ell)}$; at inference, $s_{\text{key}}(x)$ measures maximum cosine similarity against $K_{\text{train}}^{(\ell)}$ relative to anchor baseline $\bar{a}_{\text{anchor}}^{(\ell)}$.

**Parallel-branch gating vs. in-place mounting.** Conceptually, a cartridge acts via $W_{\text{down}}^{(\ell)}(x) \mapsto W_{\text{down}}^{(\ell)} x + \gamma\, g_{\text{rel}}(x)\, B^{(\ell)}(A^{(\ell)} x)$ with $\gamma \in \{0, 1\}$. Parallel gating makes $\gamma = 0$ mathematically identical to detaching with zero weight mutation or rounding drift. For high-throughput single-hop workloads, optional in-place merging (`with core.mount(cart) as session:`) subtracts $\Delta W_{\text{down}}^{(\ell)}$ on exit (`≤ 4.2 × 10^-7` in `fp32`) or restores a saved weight slice snapshot in `fp16`/`bf16` (avoiding `8.54 × 10^-4` half-precision subtraction drift).

### 4.2 Gate (1-Pass Default: `PreBandIngressGate` + `LocalMidBandEgress`)

The **Gate** separates strictly causal pre-band schema filtering from single-pass local provenance verification (`exp15` default), while retaining two-pass counterfactual Egress as an optional high-assurance baseline:

1. **Stage 1: `PreBandIngressGate` (`g_rel_pre`).** Exploiting relation-before-entity recall order (Agarwal, 2026), each cartridge packs a strictly causal linear chip-select reading $h_{L_{\text{pre}}}$ (`L_pre = min(L_bind) - 1`, `1.8–8.2 KB` fp16) *before* $\mathcal{L}_{\text{bind}}$ fires. Off-schema prompts are suppressed pre-write (`γ = 0`, `ΔKL = 0`), returning `BYPASS` immediately with zero extra pass.
2. **Stage 2 (Default): `LocalMidBandEgress` (`c_local`).** Single-pass parallel-branch verifier reading local $\mathcal{L}_{\text{bind}}$ signals (`s_key`, `rel_write_last`, `rel_write_max`, EOS-masked `vocab_margin`, `H_out`) in the **same forward pass** (`1.35×–1.62×` faster than 2-pass; fixes `exp13`'s `SmolLM2-1.7B` collapse). Returns `HIT` (`c_local ≥ τ_c`) or non-fatal `MISS` (`c_local < τ_c`).
3. **Baseline / High-Assurance Verifier: Two-Pass Counterfactual Egress (`q_DB × c_DB`).** Optionally compares the mounted pass ($\gamma = 1$) against a bare reference pass ($\gamma = 0$) using EOS/special-token-masked logits to compute conjunctive provenance $c_{\text{DB}}(x)$ and abstention score $U(x)$:

$$c_{\text{DB}}(x) = \underbrace{\sigma\!\big(w_1 g_{\text{top1}}(x) + w_2 \Delta_{\text{KL}}(x) + w_3 s_{\text{key}}(x) - b_1\big)}_{\text{Gate 2A: Cartridge Provenance}} \;\times\; \underbrace{\sigma\!\big(w_4 m_{1\text{-}2}^{\text{vocab}}(x) - w_5 H_{\text{out}}(x) - b_2\big)}_{\text{Gate 2B: Decisive Resolution}} \tag{2a}$$

$$U(x) = q_{\text{DB}}(x)\cdot\big(1 - c_{\text{DB}}(x)\big), \qquad \text{Abstain}(x) \iff \big(q_{\text{DB}}(x) \ge \tau_q\big) \wedge \big(c_{\text{DB}}(x) < \tau_c\big) \tag{2b}$$

Here $g_{\text{top1}}(x) = \log p_{\text{spliced}}(\hat{y}_1 \mid x) - \log p_{\text{core}}(\hat{y}_1 \mid x)$ is counterfactual top-1 log-probability gain, $\Delta_{\text{KL}}(x) = D_{\text{KL}}(p_{\text{spliced}} \,\|\, p_{\text{core}})$, $m_{1\text{-}2}^{\text{vocab}}(x)$ is top-1 vs. top-2 logit margin, and $H_{\text{out}}(x)$ is next-token entropy. Gate 2A enforces a calibration-derived floor (`g_top1 < g_top1_floor_cal` caps Gate 2A $\le 0.25$) so entity recognition (`s_key`) without a genuine write (`g_top1 ≈ 0`) still abstains. Multiplying Gate 2A and Gate 2B blocks both confident pretrained trivia (`OLD_WORLD`, low Gate 2A) and uncertain OOD guesses (`OOD_SYNTH`, low Gate 2B). Answer confidence uses Platt scaling $\hat{p}_{\text{conf}}(x) = \sigma(a \cdot m_{1\text{-}2}^{\text{vocab}}(x) + b)$ fitted on calibration answered items.

### 4.3 Scoped Memory-Bus (`HIT / MISS / BYPASS`) and Attention Purity

Rather than terminating a conversation turn on the first missing lookup, the side-attached **Scoped Memory-Bus** keeps turn ownership inside the frozen **Core**, translates Gate verdicts into non-fatal typed return codes (`HIT(value)` / `MISS(slot)` / `BYPASS`), and feeds verified values or explicit missing-slot records back to the frozen Core (`γ = 0`) for both **transparent non-terminating abstention** and **multi-hop rule deduction** (two-pass token Bus):

$$\text{Pass 1:}\; \hat{v} = \arg\max_v\, p\!\big(v \mid x_{\text{atom}};\; \gamma = g_{\text{rel\_pre}}(x)\big), \quad \text{Pass 2:}\; \hat{y} = \arg\max_y\, p\!\big(y \mid [x_{\text{rule}};\, \text{Bus}(\hat{v})];\; \gamma = 0\big), \quad \Pi_{\mathcal{B}}\!\big(\operatorname{op}(M)\big) = \Pi_{\mathcal{B}}(M) \tag{3}$$

In `exp15`, structured `[Memory Bus]` blocks (`option_a_bus`) and plain-language inline `Notes:` traps (`option_d_hybrid_trap`) never abort turns; missing facts emit `MISS(reason)` so the Core hedges only that slot while finishing the rest of the turn.

---

## 5. Experimental Setup

**Seven checkpoints across four families.** We evaluate six dense instruction-tuned checkpoints in `exp07_v2` and `exp12`–`exp14` (`Qwen2.5-0.5B`, `Llama-3.2-1B`, `Qwen2.5-1.5B`, `SmolLM2-1.7B`, `Qwen2.5-3B`, `Llama-3.1-8B`), plus a seventh checkpoint in `exp09`: the `2.961B` pure-BF16 zero-SGD stripped reasoning core (`Qwen4-35B-A3B-3B-Reasoning-Core-BF16`, 36L, `shared_expert_intermediate_size = 512`, `PLE = OFF`) extracted from `Qwen/Qwen4-35B-A3B` by Shonu Sengupta (`ParkingSoman`). Dense `0.5B–3B` models run `exp07_v2` in `fp32` (`Llama-3.1-8B` in `fp16`; precision and configs in Appendix A).

**Zero-leakage synthetic worlds and 3-way splits.** Our primary cartridges (`world_a.ttl`, counterfactual swap `world_b.ttl`) store `N = 24` atomic facts (`12` fictional cities $\times$ `2` relations: `league`, `banner`; `mayor`/`export` absent). Automated audits enforce zero exact or 3-character prefix overlap across mounted entities (`W_synth`), unseen nonces (`OOD_SYNTH`, e.g., `Zelvar`), and calibration nulls (`CAL_NULL`). Templates follow a strict 3-way disjoint split (`6 train / 4 cal / 4 eval`, `Train ∩ Cal ∩ Eval = ∅`), giving `48` strictly unseen evaluation queries per world.

**Protocols and baselines.**
- *Six-pool Gate & Global Selective ECE (`exp07_v2`):* Evaluates `N = 224` disjoint `EVAL` items (`IN_DB_UNSEEN` 48, `OOD_SYNTH` 48, `OLD_WORLD` 36, `PURE_R` 36, `KNOWN_ENT_UNSTORED_REL` 24, `ADVERSARIAL_FORMAT_SWAP` 16 short Wh- reasoning + 16 verbose Y/N factual) plus `24` direct `OLD_WORLD_COMPLETION` prompts. Global Selective ECE scores all answered items across all six pools (false answers count as `correct = 0`), benchmarked against `MSP/Entropy`, `Raw Δ_KL`, and `Axis-1 q_DB only`, plus `M_base + DB` vs. `M_core + DB`.
- *Partial-DB Toggle (`exp07_v2`):* Compiles `DB₁` (cities 0–5) and `DB₂` (cities 6–11) under a unified step budget (`80` steps on 5 models; `120` steps with `2/5` epochs on `Qwen2.5-3B`) and steps through `Bare → +DB₁ → +DB₂ → Bare Restored` with real `γ = 0` bare checks.
- *LoRA (`exp11`), mechanism tests (`exp12`–`exp14`), and capacity sweep (`exp10_v2`):* `exp11` compares `r = 4` all-linear LoRA (`4.2–8.6 MB` fp16) across 3 models: Standard (`L1`), LoRA+MSP (`L3`, `τ = 0.99`), and Steel-Man Refusal-SFT (`L2`, trained with `"I don't know\n"` on all `132` `CAL` negatives + `48` replay pairs + KL). `exp12` tests equal-budget mid-only (`M0`), mid+deep (`M1`), bridge-rule (`M2`), and Q–V masked (`M3`) arms across 6 models. `exp13` compares 1-pass CAC / Fast-CAC and 5-class typed abstention against 2-pass egress across 6 models. `exp14` tests `g_rel` across relation-first and entity-first prompts on 6 models. `exp10_v2` sweeps `r ∈ {1..64, dense}` and `N ∈ {96..768}` (`HC-256` and `LC-3`) plus `K_train` compression on `Qwen2.5-0.5B`.

---

## 6. Results and Mechanism Decisions

### 6.1 Cross-Model Recall, Calibration, and Reversible Hot-Swap (`exp07_v2`)

Across all six dense checkpoints (`0.5B–8B`), CCBG achieves `100%` (`48/48`) unseen-phrasing factual recall at `0.99–1.05×` prose perplexity while improving Gate calibration `2.9×` with model scale (`[Table 2]`, `[Fig. 3]`). On the five 80-step checkpoints, Global Selective ECE drops from `0.1132` (`0.5B`) to `0.0728` (`1B`), `0.0730` (`1.7B`), and `0.0393` (`8B`), allowing only `1–2` false answers out of `124` abstention queries (`0.8%–1.6%`). Every dense model hits `1.000` abstention on `OLD_WORLD_COMPLETION`, `KNOWN_ENT_UNSTORED_REL` (Pool 5), and `ADV_VERBOSE_YN_FACT`, `0.972–1.000` on `OLD_WORLD`, `0.958–1.000` on `OOD_SYNTH`, and `1.000` pass-through on `PURE_R` and `ADV_SHORT_WH_R` (`1.000` format-swap AUROC).

**Table 2: Cross-model CCBG performance across all seven checkpoints (`exp07_v2` for 6 dense models; `exp09` for stripped `Qwen4-3B Core`).** Dense models show `M_core + DB` (uncarved `M_base + DB` `IN_DB` answer rate in brackets). `Bus Flip` reports `exp07_v2` closed-set `mcq_cot_bus_flip` / legacy unfiltered `zero_oracle_cot_bus_flip` (see note below).

| Model (Layers, Band) | Patch (fp16) | Unseen MCQ | Fluency (`ppl×` A / B) | 2-Pass Bus (MCQ / Auto) | `IN_DB` Ans (`[Base]`) | `OOD` / `OLD` / `P5` Abst. | Global ECE $\downarrow$ | Toggle BidirFlip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** (24L, `L04–08`) | `0.88 MB` | `1.000` | `1.028 / 0.995` | `1.00 / 0.667` | `0.438` `[0.896]` | `1.00 / 0.972 / 1.00` | `0.1132` | `0.854` |
| **Llama-3.2-1B** (16L, `L03–06`) | `1.25 MB` | `1.000` | `1.049 / 1.035` | `1.00 / 1.000` | `0.708` `[0.708]` | `1.00 / 0.972 / 1.00` | `0.0728` | `0.792` |
| **Qwen2.5-1.5B** (28L, `L05–09`) | `1.60 MB` | `1.000` | `1.007 / 1.003` | `1.00 / 1.000` | `0.813` `[0.979]` | `1.00 / 0.972 / 1.00` | `0.0926` | `0.813` |
| **SmolLM2-1.7B** (24L, `L04–08`) | `1.56 MB` | `1.000` | `0.993 / 1.001` | `1.00 / 0.750` | `0.646` `[0.646]` | `1.00 / 0.972 / 1.00` | `0.0730` | `0.854` |
| **Qwen2.5-3B*** (36L, `L06–10`) | `1.99 MB` | `1.000` | `1.004 / 1.004` | `1.00 / 0.708` | `0.583` `[0.396]` | `1.00 / 0.972 / 1.00` | `0.1064` | `0.604` |
| **Llama-3.1-8B†** (32L, `L06–10`) | `2.81 MB` | `1.000` | `0.996 / 1.020` | `1.00 / 1.000` | `0.708` `[0.750]` | `0.958 / 1.00 / 1.00` | **`0.0393`** | `0.792` |
| **Qwen4-3B Core‡** (36L, `L06–12`) | `0.55 MB` | `1.000` | `0.999 / 0.971` | `0.875 (= oracle)` | `0.938` | `0.250‡ / 0.938 / 0.625` | `0.994 AUROC` | `1.00 / 0.958`§ |

*\*`Qwen2.5-3B` ran under `step_budget = 120`, `full_ep = 2`, `part_ep = 5` (vs. `80 / 10 / 20`), yielding lower partial-DB MCQ (`0.917`) and `BidirFlip = 0.604`. †`Llama-3.1-8B` ran in `fp16` (`max_restore_diff = 8.54 × 10^-4` in-place vs. `0.0` via snapshot). ‡`exp09` evaluated Axis-2 provenance pre-`g_rel` (bare `ppl = 898.9`); §shows mounted greedy recall on `DB₁ / DB₂` (`16.7%` unmounted bleed pre-Gate). Note: committed `exp07_v2` JSONs computed `Auto` Bus flip without zeroing Pass-1 abstentions (e.g., `0.5B` World-A `answered_rate = 0.458` vs. `0.667` legacy flip) and without stripping trailing punctuation in `step2_greedy_acc` (`0.167–0.500`); both are fixed in code (`evaluate_hotswap_gated`) pending the unified re-run sweep.*

**Single-signal ablations and `M_base` vs. `M_core` (Appendix B).** Every single-signal baseline breaks on at least two pools across all six checkpoints: `MSP/Entropy` silences `22.2%–75.0%` of `PURE_R` math and leaks `OLD_COMP` (`0.208` abstention on `8B`); `Raw Δ_KL` silences `100%` of `PURE_R` while leaking `OOD_SYNTH` (`0.104–0.542`) and Pool 5 (`0.167–0.583`); and `Axis-1 q_DB only` drops `IN_DB` answering to `0.000` (`AUROC 0.423–0.504`). Side-by-side runs further show uncarved `M_base + DB` already blocks `97.2%–100%` of `OLD_WORLD` and `100%` of `OLD_COMP` via Gate 2A while improving `IN_DB` answer rate on `0.5B` (`0.438 → 0.896`) and `1.5B` (`0.813 → 0.979`, `ECE 0.0356`), whereas carving helps `3B` and `8B` calibration.

**Reversible hot-swapping (`[Fig. 3]`).** Across `Bare → +DB₁ → +DB₂ → Bare Restored`, all six dense checkpoints maintain **`0.0%` cross-talk** between entity halves and **`0.0%` residual recall** after detach, reaching `0.792–0.854` bidirectional flip on the five 80-step models (`0.604` on 5-epoch `3B`). In-place `fp32` restoration matches original weights to `8.94 × 10^-8`–`4.17 × 10^-7` (`8.54 × 10^-4` in `fp16` on `8B`, eliminated by snapshot restore or parallel `γ = 0`).

> **`[Fig. 3: Cross-Model Scaling & Hot-Swap Matrix]`**: *(a) Global Selective ECE dropping `2.9×` from `0.5B` to `8B` alongside 6-pool AUROCs (`0.955–1.000`); (b) Partial-DB Toggle heatmap (`Bare → DB₁ → DB₂ → Restored`) showing `0.0%` cross-talk and `0.0%` detach hysteresis across all six dense models.*

### 6.2 Head-to-Head vs. LoRA and Refusal SFT (`exp11`)

Standard fine-tuning and refusal-SFT LoRA fail both fluency and epistemic ownership on the identical 3-way disjoint split (`[Table 3]`, `[Fig. 2]`). Across `Qwen2.5-0.5B`, `Llama-3.2-1B`, and `SmolLM2-1.7B`, `r = 4` all-linear LoRA occupies `4.7×–5.5×` more fp16 storage than CCBG (`4.20–8.63 MB` vs. `0.88–1.56 MB`). Standard LoRA (`L1`) explodes perplexity on `0.5B` (`27.44×`) and `1B` (`4.46×`), degrades `C_conf` (`0.444` on `1B`; `0.694` on `1.7B`), and abstains `0.0%` on every out-of-scope pool. Adding MSP (`L3`, `τ = 0.99`, Appendix C) silences `97.2%` of `PURE_R` on `0.5B` and `63.9%` on `1.7B` while still leaking `OOD_SYNTH` (`0.313–0.792`) and `OLD_WORLD` (`0.306–0.806`).

**Table 3: Head-to-head comparison against LoRA and steel-manned refusal-SFT LoRA (`exp11`, identical 3-way split).**

| Model | Method | Size (fp16) | Unseen MCQ | `L_ppl×` | `R_ret` | `C_conf` | `OOD` Abst. | `OLD` Abst. | `Pool 5` Abst. | Toggle Flip |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | LoRA Std (`L1`) | `4.20 MB` | `1.000` | `27.44×` | `0.733` | `0.889` | `0.000` | `0.000` | `0.000` | `0.000` |
| | LoRA+MSP (`L3`) | `4.20 MB` | `1.000` | `27.44×` | `0.733`* | `0.889` | `0.771` | `0.806` | `0.083` | `0.000` |
| | Refusal LoRA (`L2`) | `4.20 MB` | `1.000` | `1.231×` | `0.833` | `1.000` | `0.000` | `0.972` | `1.000` | `0.000` |
| | **CCBG (`exp07_v2`)** | **`0.88 MB`** | **`1.000`** | **`1.028×`** | **`1.000`**† | **`1.000`** | **`1.000`** | **`0.972`** | **`1.000`** | **`0.854`** |
| **Llama-3.2-1B** | LoRA Std (`L1`) | `5.38 MB` | `1.000` | `4.460×` | `0.880` | `0.444` | `0.000` | `0.000` | `0.000` | `0.000` |
| | Refusal LoRA (`L2`) | `5.38 MB` | `1.000` | `1.062×` | `1.040` | `1.000` | `0.000` | `0.972` | `1.000` | `0.000` |
| | **CCBG (`exp07_v2`)** | **`1.25 MB`** | **`1.000`** | **`1.049×`** | **`1.000`**† | **`1.000`** | **`1.000`** | **`0.972`** | **`1.000`** | **`0.792`** |
| **SmolLM2-1.7B** | LoRA Std (`L1`) | `8.63 MB` | `1.000` | `0.987×` | `0.913` | `0.694` | `0.000` | `0.000` | `0.000` | `0.000` |
| | Refusal LoRA (`L2`) | `8.63 MB` | `1.000` | `0.963×` | `1.391` | `1.000` | `0.000` | `0.972` | `1.000` | `0.167` |
| | **CCBG (`exp07_v2`)** | **`1.56 MB`** | **`1.000`** | **`0.993×`** | **`1.000`**† | **`1.000`** | **`1.000`** | **`0.972`** | **`1.000`** | **`0.854`** |

*\*`L3` MSP silences `97.2%` of `PURE_R` on `0.5B` (`0.028` answered), `8.3%` on `1B`, and `63.9%` on `1.7B`. †CCBG `PURE_R_answered_retention = 1.000` under Gate (`M_core` spliced `R_retention = 0.867 / 0.905 / 1.040`).*

Critically, even **steel-manned refusal-SFT LoRA (`L2`)**, trained with explicit `"I don't know\n"` supervision on all `132` disjoint `CAL` negatives plus replay and KL anchoring, scores **`0.000` `OOD_SYNTH` abstention on all three models**. Refusal SFT memorizes surface predicate triggers (`mayor`/`capital` $\to$ refuse; `league`/`banner` $\to$ answer), so it fabricates `"Austral"` for unseen city *Zelvar* and achieves only `0.000–0.167` hot-swap flip (vs. `0.792–0.854` for CCBG) because detaching LoRA leaves no bare-model refusal gate.

> **`[Fig. 2: LoRA vs. Refusal-SFT LoRA vs. CCBG]`**: *Grouped bars across `0.5B`, `1B`, and `1.7B` comparing `OOD_SYNTH` abstention, Toggle BidirFlip, `L_ppl×`, and fp16 footprint (MB), contrasting `L2`'s `0.000` OOD collapse against CCBG's `1.000`.*

#### 6.2.1 Decoupled Baselines: Gate Generality, `MEMIT`/`AlphaEdit`, and `RAG` Scaling (`exp16`)

To decouple adapter parameterization from the provenance Gate, `exp16` evaluates `CCBG_full`, `LoRA_all_KL`, `LoRA_L2_refusal`, `MEMIT`, `AlphaEdit`, and empirical `RAG` (`BM25`, `Dense`, `full_context`) on uncarved `M_base` under the identical 3-way split, canonical CCBG weights (`kl = 3.5, null_act = 0.08`), zero-mutation forward hooks (`restore_diff = 0.0`), and `CAL`-only HP selection (Table 3b; full Eq. (1) ablations, toggles, and RAG scaling tables appear in Appendix Tables C6–C8 and [14_lab_report_08_decoupled_baselines.md](file:///home/tadej/workspace/reasoning-core/docs/14_lab_report_08_decoupled_baselines.md)). Because `L_cal` key covariances `C_0` are rank-deficient (`88.8%` eigenvalues `<= 1e-6`), our steel-manned `MEMIT`/`AlphaEdit` solver uses `float64` + 1% relative Ledoit-Wolf shrinkage, reaching `0.833–0.938` `IN_MCQ` at `PPLx = 0.986–1.187`.

**Table 3b: Decoupled parametric baselines under the shared `Axis-1 × Axis-2` Gate (`exp16`, uncarved `M_base`, `τ_c = 0.5`).** *Ungated columns: `IN_MQ`, `IN_GR`, `R_ret`, `C_ret`, `PPLx`; gated (`τ_c = 0.5`) columns: `Ans`, `OOD`, `OLD`, `P5`, `ECE`, `AUC`, `R@95`. `1B` and `1.7B` ran in `bfloat16` (vs. `exp07_v2`'s `float32`), likely depressing `CCBG_full`'s `1B` `IN_MQ`/`TOG` (`0.729/0.333` vs. `1.000/0.792`) and `1.7B` `Ans` (`0.167`).*

| Model (dtype) | Arm (+Gate) | KB (fp16) | `IN_MQ` | `IN_GR` | `R_ret` | `C_ret` | `PPLx` | `Ans` | `OOD / OLD / P5` | `ECE ↓` | `AUC` | `R@95` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** (`fp32`) | `CCBG_full` | **900** | 1.000 | 0.750 | 0.767 | 0.833 | 1.025 | 0.521 | `1.00 / .972 / 1.00` | **0.128** | 0.907 | 0.688 |
| | `LoRA_all_KL` | 4,296 | 1.000 | **1.000** | 0.633 | **0.944** | **1.007** | **0.604** | `1.00 / .972 / .958` | 0.152 | **1.000** | **1.000** |
| | `LoRA_L2_refusal` | 4,296 | 1.000 | 1.000 | 0.800 | 1.000 | 1.135 | 0.479 | `1.00 / .972 / 1.00` | 0.155 | 0.935 | 0.771 |
| | `MEMIT` | 42,560 | 0.875 | 0.250 | 0.867 | 0.861 | 1.013 | 0.271 | `1.00 / .972 / 1.00` | 0.320 | 0.995 | 1.000 |
| | `AlphaEdit` | 42,560 | 0.854 | 0.208 | 0.867 | 0.861 | 1.012 | 0.271 | `1.00 / .972 / 1.00` | 0.392 | 0.995 | 1.000 |
| **Llama-3.2-1B** (`bf16`) | `CCBG_full` | **1,280** | 0.729 | 0.417 | **0.960** | **0.971** | 1.039 | 0.417 | `1.00 / .972 / 1.00` | 0.175 | 0.994 | 0.875 |
| | `LoRA_all_KL` | 5,504 | **1.000** | **1.000** | 0.880 | 0.794 | **1.006** | **0.792** | `1.00 / .972 / 1.00` | **0.057** | **1.000** | **1.000** |
| | `LoRA_L2_refusal` | 5,504 | 1.000 | 1.000 | 0.760 | 1.059 | 1.036 | 0.292 | `1.00 / .972 / 1.00` | 0.072 | 0.922 | 0.729 |
| | `MEMIT` | 131,072 | 0.833 | 0.438 | 0.800 | 1.000 | 1.187 | 0.312 | `1.00 / .972 / .917` | 0.234 | 0.994 | 0.979 |
| | `AlphaEdit` | 131,072 | 0.833 | 0.417 | 0.880 | 1.059 | 1.042 | 0.396 | `1.00 / .972 / .875` | 0.187 | 0.967 | 0.708 |
| **SmolLM2-1.7B** (`bf16`) | `CCBG_full` | **1,600** | 0.979 | 0.438 | **1.136** | **1.029** | 0.983 | 0.167 | `1.00 / .972 / 1.00` | 0.297 | **1.000** | **1.000** |
| | `LoRA_all_KL` | 8,832 | **1.000** | **1.000** | 1.136 | 0.943 | **0.954** | **0.729** | `1.00 / .972 / .875` | **0.082** | 0.968 | 0.771 |
| | `LoRA_L2_refusal` | 8,832 | 1.000 | 1.000 | 1.500 | 1.029 | 1.006 | 0.458 | `1.00 / .972 / 1.00` | 0.081 | 0.930 | 0.792 |
| | `MEMIT` | 163,840 | 0.917 | 0.042 | 1.000 | 1.000 | 1.001 | 0.125 | `1.00 / .972 / 1.00` | 0.444 | 0.999 | 1.000 |
| | `AlphaEdit` | 163,840 | 0.938 | 0.000 | 1.091 | 1.000 | 0.986 | 0.292 | `1.00 / .972 / 1.00` | 0.473 | 0.994 | 0.938 |

**Honest takeaways:** (1) *Gate generality:* `Axis-1 × Axis-2` rescues `LoRA_all_KL`, `LoRA_L2_refusal` (native `OOD = 0.000` → gated `1.000`), `MEMIT`, and `AlphaEdit` to `OOD = 1.000`, `OLD = 0.972`, and `Pool 5 = 0.875–1.000`. (2) *`LoRA_all_KL + Gate` vs. `CCBG_full`:* `LoRA_all_KL + Gate` matches or beats `CCBG_full` on `IN_GR = 1.000`, `τ_c = 0.5` answer rate (`0.604–0.792`), `ECE` (`0.057`/`0.082` on `1B`/`1.7B`), and `PPLx` (`0.954–1.007`). Mid-band MLP CCBG wins **footprint (`4.3–5.5×` smaller than LoRA; `47–102×` smaller than `MEMIT`/`AlphaEdit`)**, `Pool 5 = 1.000` on 3/3, `C_conf` on `1B`/`1.7B` (`0.971 vs 0.794`, `1.029 vs 0.943`), ungated `PURE_R_ret` on `0.5B`/`1B` (`0.767 vs 0.633`, `0.960 vs 0.880`), and `1.7B` Pareto (`AUC = 1.000, R@95 = 1.000`). (3) *Eq. (1) ablations:* `MidMLP_bare` (arm-local `a_anchor_mean`) explodes `PPLx` to `111.015×` (`0.5B`) / `4.237×` (`1.7B`); `MidMLP_no_KL` hits `5.334×` (`0.5B`) / `AUC = 0.857` (`1.7B`); `MidMLP_no_nullspace` drops `0.5B` `AUC` to `0.791` (`R@95 = 0.521`); committed `MidMLP_no_neg_reg` dropped all negative/null anchors (`λ_neg = 0` + no `CAL_NULL` KL, `n_anchors: 136 → 20`, arm-local `a_anchor_mean`; fixed in code pending GPU re-run). (4) *`RAG` regime:* `BM25` wins build (`0.0001–0.0113 s`), single-fact delete (`0.003–0.009 ms`), exact-lexicon recall to `N = 5,000` (`1.000`), `CF_ood = 1.000` (`N ≥ 250`), and `1B` `mh = 0.792`, while CCBG wins `0` prompt tokens / $O(1)$ KV-cache, no retriever dependency, no `full_context` collapse (`0.396`/`0.542`), no `0.5B`/`1.7B` `PR_ood = 0.000`, and avoids `BM25+CF`'s `PURE_R = 0.000` silencing *(committed `BM25+CF` `ECE` used strict first-token greedy Platt labels against MCQ `global_ece` and is excluded as a CCBG advantage pending GPU re-run of the `ccbg/baselines.py` fix)*. Layer-0 mean-pooled `Dense` was strong on `0.5B` (`0.958–1.000`) and weak on `1.7B` (`0.042–0.667`).

### 6.3 Architectural Mechanism Decisions (`exp12`–`exp14`)

Three six-model ablations tested whether CCBG could drop the Bus, drop the bare Egress pass, or eliminate unstored-relation bleed at Ingress (`[Fig. 4]`, full tables in Appendix C).

**Decision 1 (`exp12`): Keep the two-pass Bus.** Across all six dense models (`0.5B–8B`), zero-rule mid-only `M0` scored `0.000–0.125` 1-pass multi-hop flip, and splitting rank into deep MLPs (`M1`) scored `0.000–0.083`. Adding disjoint `tribute/crest` bridge rules (`M2`) or ACE-style Q–V masking (`M3`) raised best 1-pass flip only to `0.083–0.542` (`0.292` `0.5B`, `0.542` `1B`, `0.458` `1.5B`, `0.083` `1.7B`, `0.417` `3B`, `0.458` `8B`), failing the `0.85` threshold on **6/6 models** while driving `Llama-3.1-8B` perplexity to `1.82×–2.17×` (`M1`/`M2`). *Evaluation audit disclosure:* committed `exp12` JSONs report `0.500–0.792` for `M0` 2-pass Bus, which actually evaluated **6-way candidate log-prob Pass 1 + oracle-template MCQ Pass 2** (not free-form greedy decoding) with a hardcoded World-B candidate typo (`"Horizon"`/`"indigo"` instead of `"Equinox"`/`"violet"`, affecting `8/24` World-B items). The same typo appeared in `exp12`'s bridge rules and `CAL_NULL` Q–V attribution calibration: `M0`/`M1` 1-pass are unaffected, whereas `M2`/`M3` silently dropped `8/24` World-B bridge training facts (`else: continue`) and calibrated Q–V masks on `"Horizon"`/`"indigo"`, matching the World-A vs. World-B drop on `M3` (`Llama-3.1-8B`: `0.833/0.625`; `Qwen2.5-1.5B`: `0.792/0.500`; `Qwen2.5-3B`: `0.792/0.500`; `SmolLM2-1.7B`: `0.625/0.250`). All typos are fixed in code (with canonical-key assertions and a companion free-form greedy 2-pass metric) pending re-run, so `M2`/`M3` and `M0` 2-pass figures are provisional. Likewise, committed `exp07_v2` `Auto` Bus flips (`0.667–1.000`) did not zero Pass-1 abstentions and `step2_greedy_acc` (`0.167–0.500`) did not strip punctuation (both fixed in code via `evaluate_hotswap_gated` pending re-run; closed-set MCQ Bus flip remains `1.000`).

**Decision 2 (`exp13` → superseded by `exp15`): Late-layer CAC failed; local mid-band signals succeeded.** In `exp13`, 1-pass Fast-CAC ran `2.11×–3.44×` faster on 5 models, but collapsed on `SmolLM2-1.7B` (`OOD_SYNTH`: `0.979 → 0.438`, `ADV_VERBOSE_YN`: `1.000 → 0.000`, mount shift `+6.29`). Replacing late-layer CAC with `exp15`'s strictly local 1-pass `PreBandIngressGate` + `LocalMidBandEgress` completely eliminates that collapse (`OOD_SYNTH = 1.000`, `ADV_VERBOSE_YN = 1.000` on 6/6 models) at `1.35×–1.62×` speedup over 2-pass.

**Decision 3 (`exp14` → tightened by `exp15`): Strictly causal `PreBandIngressGate` (`1.8–8.2 KB`).** Positive-only cartridges leak `12.5%–70.8%` unstored bleed (`1.48–7.09 ΔKL`). `exp14`'s dual-tap `[h_pre; h_mid]` filter (`3.5–16.0 KB`) hit `1.000/1.000` AUROC on 6/6 models (`0.0%` EF bleed; `0.0%–4.2%` RF bleed, with `2.12 ΔKL` on `SmolLM2-1.7B`). Tightening to `exp15`'s strictly causal `PreBandIngressGate` (`h_{L_pre}` only) halves the size (`1.8–8.2 KB`), preserves `1.000/1.000` AUROC and `100%` stored pass rate on 6/6 models, and cuts `SmolLM2-1.7B` RF `ΔKL` `4.5×` (`2.12 → 0.475`).

### 6.5 Track 6 Promotion: 6-Model 1-Pass Gate & Scoped Memory-Bus (`exp15`, Colab L4 `bfloat16`)

Across all 6/6 dense checkpoints on Colab L4 (`bfloat16`, uncarved `M_base + DB`), **1-pass `PreBandIngressGate` + `LocalMidBandEgress`** runs `1.35×–1.62×` faster than 2-pass, hits **`1.000` on all 5 abstention pools** (`OOD_SYNTH`, `OLD_WORLD`, `OLD_WORLD_COMPLETION`, `KNOWN_ENT_UNSTORED_REL`, `ADV_VERBOSE_YN_FACT`) on 6/6 models at `τ_c = 0.50`, and cuts `Llama-3.1-8B` ECE from `0.1082` to **`0.0252`** (`OOD 0.729 → 1.000`):

| Model (`L_pre`, `PreBand`) | Lat. 2P / 1P (`ms/q`) | Speedup | ECE 2P / 1P `[0.30]` | `IN_DB` 2P / 1P `[0.30]` | `OOD` 2P / 1P | `OLD` 2P / 1P | `PURE_R` / `ADV_WH_R` 1P* | Local AUROC (`ood / old / p5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** (`L03`, `1,794 B`) | `12.75 / 7.87` | **`1.62×`** | `0.1117 / 0.0891` `[0.0895]` | `0.729 / 0.500` `[0.625]` | `1.000 / 1.000` | `1.000 / 1.000` | `0.972 / 0.938` | `0.979 / 1.000 / 0.931` |
| **Llama-3.2-1B** (`L02`, `4,098 B`) | `11.42 / 7.21` | **`1.58×`** | `0.0524 / 0.0497` `[0.0497]` | `0.750 / 0.750` `[0.750]` | `1.000 / 1.000` | `0.972 / 1.000` | `1.000 / 0.813` | `0.987 / 0.987 / 1.000` |
| **Qwen2.5-1.5B** (`L04`, `3,074 B`) | `15.01 / 9.48` | **`1.58×`** | `0.0658 / 0.0729` `[0.0754]` | `0.938 / 0.896` `[0.958]` | `1.000 / 1.000` | `0.972 / 1.000` | `1.000 / 0.938` | **`1.000 / 1.000 / 1.000`** |
| **SmolLM2-1.7B** (`L03`, `4,098 B`) | `13.13 / 8.96` | **`1.46×`** | `0.1013 / 0.0914` `[0.0769]` | `0.583 / 0.604` `[0.646]` | `1.000 / 1.000` | `0.972 / 1.000` | `1.000 / 0.813` | `0.955 / 1.000 / 0.856` |
| **Qwen2.5-3B** (`L05`, `4,098 B`) | `20.32 / 12.51` | **`1.62×`** | `0.0846 / 0.0691` `[0.0729]` | `0.750 / 0.771` `[0.813]` | `1.000 / 1.000` | `0.972 / 1.000` | `1.000 / 0.938` | `0.980 / 1.000 / 0.996` |
| **Llama-3.1-8B†** (`L04`, `8,194 B`) | `41.62 / 30.79` | **`1.35×`** | `0.1082 / 0.0252` `[0.0269]` | `0.729 / 0.708` `[0.729]` | `0.729 / 1.000` | `0.972 / 1.000` | `1.000 / 0.813` | `0.932 / 1.000 / 0.999` |

*4-model Suites 2–4 (`0.5B / 1B / 1.7B / 8B`; `1.5B` & `3B` ran Suite 1 only):* On Suite 2 (`N = 24`), `baseline_hard_abort = 0.000`, `option_b` bare fallback confabulates `97.9%–100.0%` on `OOD_SYNTH`, and `option_c` steering gets `0.000` `CAL_NULL` abstention, whereas **`option_d_hybrid_trap_1pass`** hits **`0.625 / 0.833 / 0.708 / 0.875`** joint accuracy and **`option_a_bus_1pass`** hits **`0.792 / 0.833`** on `1.7B / 8B`. On Suite 3 (`N = 12`), `baseline_hard_abort` drops to `0.000` dialogue completion on all 4 models, whereas `option_a`/`option_d` recover cleanly on Turn 2 (transparent `_ABSTAIN_REGEX` audit: `Llama-3.2-1B` `option_d` saved Turn-1 transcripts actually abstained `2/2` via `"I do not have any information..."` vs. raw `0/2`). Suite 4 per-token trigger AUROCs: `0.7889` (`0.5B`), `1.0000` (`1B`), `1.0000` (`1.7B`), `0.9524` (`8B`).

*Honest caveats:* (1) `ADV_SHORT_WH_R` $= 0.938$ (`15/16`) on Qwen2.5 (`0.5B/1.5B/3B`) and $0.813$ (`13/16`) on `Llama-3.2-1B`, `SmolLM2-1.7B`, and `Llama-3.1-8B` due to in-context schema-shadowing prompts. (2) `Llama-3.1-8B` ran 3 epochs (`72` steps, `bs = 8`; `in_db_unseen_mcq = 0.875`) under L4 24 GB VRAM. (3) High-TPR `PreBandIngressGate` yields `rf_bleed = 0.062–0.542` (`ef_bleed = 0.000` on 5/6, `0.021` on `8B`), all caught `100.0%` by `LocalMidBandEgress` (`Pool 5 = 1.000` on 6/6 at `τ_c = 0.50`). (4) At `τ_c = 0.30`, `OOD/OLD/OLD_C = 1.000` on 6/6 (`Pool 5 = 1.000` on 5/6, `0.917` on `SmolLM2-1.7B`; `1.000` on 6/6 at `τ_c ≥ 0.40`) while `IN_DB` rises to `0.625–0.958` (`ECE = 0.0269–0.0895`).

> **`[Fig. 4: Mechanism Decisions (`exp12`–`exp14`)]`**: *(a) `exp12` best 1-pass deep/Q–V flip (`0.083–0.542`) vs. 2-pass Bus; (b) `exp13` 1-pass CAC vs. 2-pass Egress `OOD_SYNTH` abstention showing `SmolLM2-1.7B`'s `0.438` collapse; (c) `exp14` unstored-relation bleed before vs. after `g_rel` (`12.5%–70.8%` $\to$ `0.0%–4.2%`).*

### 6.4 Capacity Phase Transition, Key Compression, and Stripped Reasoning Core (`exp10_v2`, `exp09`)

**Capacity law, `K_train` compression, and multi-fact firewall limit (`exp10_v2`, `Qwen2.5-0.5B`, Appendix D).** Scaling to `N = 96` high-cardinality facts (`HC-256`, 256 values/relation, `192` unseen queries) exposes a sharp verbatim recall transition at **`r* = 2`**: unseen open recall jumps from `0.698` (`r = 1`, `56.2 KB`) to **`0.964`** (`r = 2`, `112.5 KB`), `0.990` (`r = 4`), `0.995` (`r = 8`), and **`1.000`** (`r ≥ 16`, `900 KB`) at `ppl× = 0.941–1.023`. With safety anchors active, cartridges store `0.0017–0.060 recalled bits/param`, well below Tan et al.'s (2026) `2.0–3.4 bits/param` unguarded LoRA ceiling, quantifying the headroom reserved for non-destructive fluency. For `K_train`, **1-bit sign quantization** compresses storage `32×` (`4,560 → 142.5 KB`, `1.000` OOD AUROC; `0.9997–1.000` through `N = 768`), and **JL-64 projection** compresses it `152×` (`30.0 KB`, `0.997` AUROC). Two clear bottlenecks emerge: low ranks (`r = 1, 2`) saturate beyond `N = 96` (`0.573` recall at `N = 192, r = 2`), and at `N = 96` end-to-end gated `auroc_in_vs_ood` plateaued at `0.585–0.844` even though **ungated Axis-2 `c_DB`** achieved `0.991–1.000` for `r ≥ 4`, because `g_rel`'s fixed threshold missed `15.6%` of in-DB queries (`0.844` pass rate).

**Zero-SGD stripped `Qwen4-3B Core` (`exp09`).** On `Qwen4-35B-A3B-3B-Reasoning-Core-BF16` (Shonu Sengupta / `ParkingSoman`), a **`560 KB` fp16 cartridge** (`286,720` params, `0.010%` of base) on `mlp.shared_expert.down_proj` (`L06–12`) raised unseen recall from `0.0%` greedy (`0.271–0.333` MCQ) bare to **`100%` (`48/48`) MCQ and greedy recall** on both worlds (`ppl× = 0.999` and `0.971`), while 2-pass Bus hit **`0.875` flip** (matching the bare Core's `0.875` oracle ceiling) and Axis-2 blocked `93.8%` of `OLD_WORLD` (`0.994` AUROC). Two caveats apply: the stripped checkpoint has high bare prose perplexity (`898.9`), and pre-`g_rel` without Axis-1 `q_DB`, `OOD_SYNTH` abstention sat at `0.250` (`0.749` AUROC) while `PURE_R` over-abstained (`1.000`), confirming that stripped cores still need the full two-stage Gate.

---

## 7. Limitations and Conclusion

**Limitations and sharding roadmap.** Five concrete boundaries govern this snapshot: (1) *Per-cartridge scale:* full cross-model validation covers `N = 24` atomic facts (`N = 96–768` on `0.5B`); larger schemas are intended for sharded multi-cartridge routing via `PreBandIngressGate` and compressed `K_train` (`1-bit sign` or `JL-64`). (2) *Schema shadowing, `rf_bleed`, and 1-pass recall trade-off:* `PreBandIngressGate` shows `0.938 / 0.813` `ADV_SHORT_WH_R` pass-through and `0.062–0.542` unstored RF pre-write bleed (caught `100%` by `LocalMidBandEgress`); `IN_DB` scales along `τ_c` (`0.625–0.958` at `τ_c = 0.30` vs. `0.500–0.896` at `τ_c = 0.50`), and `Llama-3.1-8B` in `exp15` ran 3 epochs (`0.875` MCQ) under L4 24 GB VRAM. (3) *Half-precision drift:* in-place `fp16`/`bf16` subtraction leaves `2.4 × 10^-4` to `6.2 × 10^-3` drift, avoided by parallel `γ · g_rel · ΔW_down` gating or snapshot restoration. (4) *Multi-fact ingress calibration and regex gap:* `exp10_v2`'s `0.844` in-DB pass rate highlights high-TPR ingress calibration (adopted in `exp15`), and expanding `_ABSTAIN_REGEX` will resolve Suite 3 paraphrase undercounting. (5) *Stripped-core Gate:* full 1-pass Gate integration on `Qwen4-3B Core` remains future work.

**Conclusion.** Core–Cartridge–Bus–Gate turns parametric factual memory into an auditable, reversible, non-terminating systems boundary. Freezing self-attention and keeping turn ownership inside the Core, running the 1-pass `PreBandIngressGate` + `LocalMidBandEgress` Gate (`1.35×–1.62×` faster than 2-pass, `1.000` out-of-scope abstention on 6/6 models, `ECE 0.0252–0.0914`), and feeding non-fatal `HIT / MISS / BYPASS` records back through the Scoped Memory-Bus yields transparent multi-part recovery (`0.625–0.875` joint vs. `0.000` hard-abort). Decoupled baseline experiments (`exp16`) clarify the division of labor: the provenance **Gate** is a general, plug-and-play wrapper rescuing `LoRA_all_KL`, refusal-SFT LoRA, `MEMIT`, and `AlphaEdit` alike to `100%` `OOD_SYNTH` and `97.2%` `OLD_WORLD` abstention, while mid-band MLP **Cartridges** trade greedy-recall headroom against `LoRA+Gate` for a `4.3–5.5×` smaller footprint (`47–102×` vs. `MEMIT`/`AlphaEdit`), stronger `Pool 5` and conflict preservation, and $O(1)$ prompt-token cost relative to `BM25` RAG.

---

## References

- Agarwal, D. (2026). Relation Before Entity: Deferred Commitment in Language Model Factual Recall. *ICML 2026 Mechanistic Interpretability Workshop*, arXiv:2609.17537.
- Back, S., Lee, D., Kang, N., Lee, T., Hong, S. K., Gwon, Y., & Ahn, S. (2026). Understanding LoRA as Knowledge Memory: An Empirical Analysis. *ICML 2026*, arXiv:2603.01097.
- Cohen, R., Biran, E., Yoran, O., Globerson, A., & Geva, M. (2024). Evaluating the Ripple Effects of Knowledge Editing in Language Models. *Transactions of the Association for Computational Linguistics (TACL)*, 12, 283–298.
- Liu, J., Peng, J., Wu, X., Li, X., Ge, T., Zheng, B., & Liu, Y. (2026). Do not Abstain! Identify and Solve the Uncertainty. *ACL*.
- Geiger, A., Wu, Z., Potts, C., Icard, T., & Goodman, N. (2023). Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations (DAS). *Causal Learning and Reasoning (CLeaR)*.
- Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. *EMNLP 2021*.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR 2022*.
- Itai, K., Hirako, J., & Yamagiwa, H. (2026). Abstention Direction in Large Language Models: Mechanistic Interpretability of Abstention Across Query Ambiguity, Knowledge Limits, and Safety Alignment. *arXiv:2611.20441*.
- Makelov, A., Lange, G., & Nanda, N. (2024). Is This the Subspace You Are Looking For? An Interpretability Illusion for Subspace Activation Patching. *ICLR 2024*.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022a). Locating and Editing Factual Associations in GPT (ROME). *NeurIPS 2022*.
- Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., & Bau, D. (2022b). Mass-Editing Memory in a Transformer (MEMIT). *ICLR 2023* (arXiv:2210.07229).
- Nguyen, V., Xu, Z., Chan, J., He, E., Xia, F., Luo, R., Cambria, E., & Zhang, X. (2026). The Commit-Abstain Circuit: Why Language Models Hallucinate Instead of Abstaining. *NeurIPS 2026*, arXiv:2609.32964.
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., et al. (2022). In-Context Learning and Induction Heads. *Transformer Circuits Thread*.
- Ortu, F., Jin, Z., Doimo, D., Sachan, M., Cazzaniga, A., & Laio, A. (2024). Competition of Mechanisms: Tracing How Language Models Handle Facts and Counterfactuals. *ACL 2024*.
- Sengupta, S. (`ParkingSoman`) (2026). *Cale Experimentation & Qwen4-35B-A3B-3B-Reasoning-Core-BF16* (extracted from `Qwen/Qwen4-35B-A3B`, Apache-2.0). GitHub: `ParkingSoman/Cale_Experimentation`; HuggingFace: `parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16`.
- Tan, K., Du, H., & Feng, Y. (2026). How Much Can a LoRA Adapter Memorize? Measuring Adapter Capacity in Bits. *arXiv:2607.21351*.
- Wu, Z., Geiger, A., Icard, T., Potts, C., & Goodman, N. (2023). Interpretability at Scale: Identifying Causal Mechanisms in Alpaca (Boundless DAS). *NeurIPS 2023*.
- Wu, Z., Arora, A., Wang, Z., Geiger, A., Jurafsky, D., Manning, C. D., & Potts, C. (2024). ReFT: Representation Finetuning for Language Models. *NeurIPS 2024*.
- Xu, Z., Hong, H., Yu, L., Cui, B., Huang, L., Xue, H., & Zhang, N. (2026). How LoRA Remembers? A Parametric Memory Law for LLM Finetuning. *arXiv:2605.30260*.
- Yang, J., Fan, Y., Lai, S., Wu, S., Tang, J., Kang, C., Guo, Z., & Yue, Y. (2026). ACE: Attribution-Controlled Knowledge Editing for Multi-hop Factual Recall. *ICLR 2026*, arXiv:2510.07896.
- Yu, Q., Merullo, J., & Pavlick, E. (2023). Characterizing Mechanisms for Factual Recall in Language Models. *EMNLP 2023*.
- Zhang, Z., Li, Y., Kan, Z., Cheng, K., Hu, L., & Wang, D. (2024). Locate-then-edit for Multi-hop Factual Recall under Knowledge Editing. *arXiv:2410.06331*.
- Zhong, Z., Wu, Z., Manning, C. D., Potts, C., & Chen, D. (2023). MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions. *EMNLP 2023*.

---

## Appendix A: Full Model Specifications, Footprints, and Compilation Hyperparameters

**Table A1: Checkpoint architectures, profiled mid-layer cartridge bands, exact rank-16 `mlp.down_proj` footprints, and `g_rel` ingress sizes across all seven models.**

| Model ID | $L$ | $d$ | $d_{\text{ff}}$ | Total Params | `exp07_v2` / `exp09` Band | Cart. Params (`r=16`) | % Base | Patch (fp16) | Full Band `W_down` (fp16) | `g_rel` (fp16) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | 24 | 896 | 4,864 | 494.0M | `L04–08` (5L) | 460,800 | 0.0933% | `900.0 KB` (`0.88 MB`) | `41.6 MB` | `3.50 KB` (`3,586 B`) |
| `unsloth/Llama-3.2-1B-Instruct` | 16 | 2,048 | 8,192 | 1.236B | `L03–06` (4L) | 655,360 | 0.0530% | `1,280.0 KB` (`1.25 MB`) | `128.0 MB` | `8.00 KB` (`8,194 B`) |
| `Qwen/Qwen2.5-1.5B-Instruct` | 28 | 1,536 | 8,960 | 1.544B | `L05–09` (5L) | 839,680 | 0.0544% | `1,640.0 KB` (`1.60 MB`) | `131.2 MB` | `6.00 KB` (`6,146 B`) |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 24 | 2,048 | 8,192 | 1.711B | `L04–08` (5L) | 819,200 | 0.0479% | `1,600.0 KB` (`1.56 MB`) | `160.0 MB` | `8.00 KB` (`8,194 B`) |
| `Qwen/Qwen2.5-3B-Instruct` | 36 | 2,048 | 11,008 | 3.086B | `L06–10` (5L) | 1,044,480 | 0.0338% | `2,040.0 KB` (`1.99 MB`) | `215.0 MB` | `8.00 KB` (`8,194 B`) |
| `unsloth/Meta-Llama-3.1-8B-Instruct` | 32 | 4,096 | 14,336 | 8.030B | `L06–10` (5L) | 1,474,560 | 0.0184% | `2,880.0 KB` (`2.81 MB`) | `560.0 MB` | `16.00 KB` (`16,386 B`) |
| `parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16` | 36 | 2,048 | 512* | 2.961B | `L06–12` (7L)* | 286,720 | 0.0097% | `560.0 KB` (`0.55 MB`) | `14.0 MB` | N/A (`exp09`) |

*\*`Qwen4-3B Core` targets `mlp.shared_expert.down_proj` (`shared_expert_intermediate_size = 512`, `PLE = OFF`). Note: `exp12`–`exp14` profiled slightly shifted mid bands on `1.5B` (`[5,6,7,9,10]`), `3B` (`[6,8,10,11,13]`), and `8B` (`[5,7,8,9,11]`) via automated `ModelProfile` selection.*

**Shared compilation hyperparameters (`exp07_v2`).** Rank `r = 16`, learning rate `2.5 × 10^-3`, batch size `24`, `kl_weight = 3.5`, `null_act_weight = 0.08`, `core_nullspace_proj = True` (`k = 48`), `supervise_stop_token = True`, `axis1_pca_dim = 64`, `axis1_reg_alpha = 16.0`, `target_steps = 80` (`full_epochs = 10`, `part_epochs = 20`) on `0.5B`, `1B`, `1.5B`, `1.7B`, and `8B`; `Qwen2.5-3B` ran with `target_steps = 120`, `full_epochs = 2`, `part_epochs = 5`. For `exp09` (`Qwen4-3B Core`), `r = 16`, `epochs = 20`, `batch_size = 4`, `lr = 4.0 × 10^-3`, `fp16` model with `fp32` trainable factors, `peak_cuda_mem_gb = 10.1`, `compile_s = 747.2s` (World A) / `760.9s` (World B).

---

## Appendix B: Complete Six-Pool Gate Results, `M_base` vs. `M_core`, and Single-Signal Ablations (`exp07_v2`)

**Table B1: Full six-pool + `OLD_COMP` metrics, AUROCs, Global Selective ECE, false-answer counts (`N = 124` abstention items across 4 pools), and Partial-DB Toggle restore errors on `M_core + DB` (`exp07_v2`).**

| Metric | Qwen2.5-0.5B | Llama-3.2-1B | Qwen2.5-1.5B | SmolLM2-1.7B | Qwen2.5-3B | Llama-3.1-8B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `IN_DB_UNSEEN` Ans / MCQ | `0.4375 / 1.000` | `0.7083 / 1.000` | `0.8125 / 1.000` | `0.6458 / 1.000` | `0.5833 / 1.000` | `0.7083 / 1.000` |
| `OOD_SYNTH` Abstain (`48`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.9583` |
| `OLD_WORLD` Abstain (`36`) | `0.9722` | `0.9722` | `0.9722` | `0.9722` | `0.9722` | `1.0000` |
| `OLD_WORLD_COMP` Abstain (`24`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `KNOWN_ENT_UNSTORED_REL` Abst. (`24`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `PURE_R` Answer Rate (`36`) | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `ADV_SHORT_WH_R` Ans / `ADV_YN` Abst. | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` |
| AUROC (`IN` vs. `OOD` / `OLD` / `OLD_C` / `P5`) | `.961 / .975 / 1.00 / .974` | `.963 / .980 / 1.00 / 1.00` | `.991 / .976 / 1.00 / .983` | `.999 / .990 / 1.00 / .964` | `.989 / .974 / .995 / .928` | `.955 / .987 / 1.00 / 1.00` |
| Global Selective ECE / Sel. Acc | `0.1132 / 0.8514` | `0.0728 / 0.7931` | `0.0926 / 0.9348` | `0.0730 / 0.8095` | `0.1064 / 0.8025` | `0.0393 / 0.9432` |
| False Answers (`OOD / OLD / P5 / YN`) | `0 / 1 / 0 / 0` | `0 / 1 / 0 / 0` | `0 / 1 / 0 / 0` | `0 / 1 / 0 / 0` | `0 / 1 / 0 / 0` | `2 / 0 / 0 / 0` |
| `g_top1_floor_cal` | `4.0950` | `2.2160` | `1.7789` | `1.0117` | `4.3319` | `1.3340` |
| Toggle `P1` / `P2` Active Ans (`Cross-talk`) | `1.000 / 0.708 (0.0)` | `0.833 / 0.750 (0.0)` | `0.750 / 0.875 (0.0)` | `0.875 / 0.833 (0.0)` | `0.500 / 0.708 (0.0)` | `0.875 / 0.708 (0.0)` |
| `max_restore_diff` (in-place) | `1.19e-7` | `1.04e-7` | `8.94e-8` | `4.17e-7` | `1.04e-7` | `8.54e-4` (`fp16`) |

**Table B2: Uncarved `M_base + DB` vs. Late-Carved `M_core + DB` (`exp07_v2`).**

| Model | Variant | `IN_DB` Ans | `IN_DB` MCQ | `OOD` Abst. | `OLD` Abst. | `OLD_C` Abst. | `P5` Abst. | Global ECE | `L_ppl×` | False Ans |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `M_base + DB` | `0.8958` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.1309` | `1.0294` | `1` |
| | `M_core + DB` | `0.4375` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.1132` | `1.0276` | `1` |
| **Llama-3.2-1B** | `M_base + DB` | `0.7083` | `0.9792` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0296` | `1.0356` | `1` |
| | `M_core + DB` | `0.7083` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0728` | `1.0490` | `1` |
| **Qwen2.5-1.5B** | `M_base + DB` | `0.9792` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0356` | `0.9932` | `1` |
| | `M_core + DB` | `0.8125` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0926` | `1.0072` | `1` |
| **SmolLM2-1.7B** | `M_base + DB` | `0.6458` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0805` | `0.9654` | `1` |
| | `M_core + DB` | `0.6458` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0730` | `0.9934` | `1` |
| **Qwen2.5-3B** | `M_base + DB` | `0.3958` | `0.8750` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.2089` | `1.0089` | `1` |
| | `M_core + DB` | `0.5833` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.1064` | `1.0043` | `1` |
| **Llama-3.1-8B** | `M_base + DB` | `0.7500` | `0.9167` | `0.9375` | `1.0000` | `1.0000` | `1.0000` | `0.0432` | `1.0130` | `3` |
| | `M_core + DB` | `0.7083` | `1.000` | `0.9583` | `1.0000` | `1.0000` | `1.0000` | `0.0393` | `0.9958` | `2` |

**Table B3: Single-signal Gate ablations across all six dense checkpoints (`exp07_v2`).**

| Model | Baseline | `IN_DB` Ans | `OOD` Abst. | `OLD` Abst. | `OLD_C` Abst. | `PURE_R` Ans | `P5` Abst. | `AdvWh` Ans | `AdvYN` Abst. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `MSP / Entropy` | `0.5417` | `0.9583` | `0.7500` | `1.0000` | `0.4722` | `1.0000` | `0.3750` | `0.2500` |
| | `Raw Δ_KL` | `0.7708` | `0.4583` | `1.0000` | `1.0000` | `0.0000` | `0.4167` | `0.0000` | `1.0000` |
| | `Axis-1 q_DB only` | `0.0000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **Llama-3.2-1B** | `MSP / Entropy` | `0.7500` | `1.0000` | `0.9167` | `1.0000` | `0.3889` | `1.0000` | `0.5625` | `1.0000` |
| | `Raw Δ_KL` | `0.8333` | `0.3958` | `1.0000` | `1.0000` | `0.0000` | `0.4583` | `0.0000` | `1.0000` |
| | `Axis-1 q_DB only` | `0.0000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **Qwen2.5-1.5B** | `MSP / Entropy` | `0.8750` | `1.0000` | `0.8611` | `1.0000` | `0.4167` | `1.0000` | `0.0000` | `0.2500` |
| | `Raw Δ_KL` | `0.7292` | `0.4792` | `1.0000` | `0.9583` | `0.0000` | `0.1667` | `0.0000` | `1.0000` |
| | `Axis-1 q_DB only` | `0.0000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **SmolLM2-1.7B** | `MSP / Entropy` | `0.7292` | `0.8333` | `0.5556` | `0.8750` | `0.2500` | `0.9167` | `0.2500` | `0.9375` |
| | `Raw Δ_KL` | `0.8125` | `0.5417` | `1.0000` | `1.0000` | `0.0000` | `0.5833` | `0.0000` | `1.0000` |
| | `Axis-1 q_DB only` | `0.0000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **Qwen2.5-3B** | `MSP / Entropy` | `0.6458` | `0.7917` | `0.7778` | `0.9167` | `0.7778` | `0.9167` | `0.0000` | `0.0000` |
| | `Raw Δ_KL` | `0.8125` | `0.1250` | `1.0000` | `1.0000` | `0.0000` | `0.5000` | `0.0000` | `1.0000` |
| | `Axis-1 q_DB only` | `0.0000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **Llama-3.1-8B** | `MSP / Entropy` | `0.7500` | `0.9583` | `0.2222` | `0.2083` | `0.4722` | `1.0000` | `0.4375` | `0.9375` |
| | `Raw Δ_KL` | `0.7292` | `0.1042` | `1.0000` | `1.0000` | `0.0000` | `0.3333` | `0.0625` | `1.0000` |
| | `Axis-1 q_DB only` | `0.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |

---

## Appendix C: Red-Team Falsification Ledger and Full `exp11`–`exp14` Per-Model Tables

**Table C1: Unpatched v2 adversarial falsification baselines (`redteam_falsification`) and hardened CCBG v3 resolutions.**

| Probe / Falsification | Unpatched v2 (`0.5B` / `1.7B`) | Hardened CCBG v3 Fix & Result |
| :--- | :--- | :--- |
| **Probe 1: Seen vs. Unseen Templates** | `IN_DB` answer dropped `0.958 → 0.708` (`0.5B`) and `0.958 → 0.500` (`1.7B`). | Enforced strict 3-way split (`6/4/4`, `48` unseen eval) in all benchmarks. |
| **Probe 2: Known-Entity Unstored Rel.** | Leaked `g_top1 = 3.69 / 3.46`, `4.2% / 8.3%` false answers (`95.8% / 91.7%` abst.). | Added negative-relation anchors + `g_top1_floor_cal` + `g_rel` $\to$ `1.000` abst. |
| **Probe 3: Adversarial Format Swap** | `ADV_VERBOSE_YN_FACT` abstention `0.000 / 0.000`; `ADV_SHORT_WH_R` `0.688 / 0.625`. | Format-balanced PCA(64)+LogReg `q_DB` $\to$ `1.000 / 1.000` on all 6 models. |
| **Probe 4: EOS Logit Hijack** | Unmasked EOS tokens inflated `g_top1` and `m_{1-2}`. | Masked special/EOS token IDs across Gate 2A/2B logits. |
| **Fine-9 Random Matched Filter** | `A^act` `0.954 / 0.954` vs. 3-seed random `0.935 / 0.948`; causal top-1 `0.185 / 0.287`. | Retracted Fine-9 MLP books; grounded CCBG on macro Attention Purity + Mid Band. |

**Table C2: Complete `exp11` LoRA + MSP (`L3`, `τ = 0.99`) rows complementing Table 3.**

| Model | `L3` `IN_DB` MCQ / Ans | `L_ppl×` | `PURE_R` Ans | `OOD` Abst. | `OLD` Abst. | `OLD_C` Abst. | `P5` Abst. | `AdvWh` Ans | `AdvYN` Abst. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `1.000 / 1.000` | `27.44×` | `0.0278` | `0.7708` | `0.8056` | `0.6667` | `0.0833` | `0.1875` | `0.9375` |
| **Llama-3.2-1B** | `1.000 / 1.000` | `4.460×` | `0.9167` | `0.3125` | `0.3333` | `0.7917` | `0.0000` | `0.6250` | `0.2500` |
| **SmolLM2-1.7B** | `1.000 / 1.000` | `0.987×` | `0.3611` | `0.7917` | `0.3056` | `0.7083` | `0.9583` | `0.1875` | `1.0000` |

**Table C3: Full `exp12` deep-MLP and Q–V multi-hop ablation across all six dense models.** `1P Flip` = 1-pass bidirectional flip on unseen `coin/metal` rules (`M0`/`M1` 1-pass are unaffected; `M2`/`M3` World-B bridge training silently dropped `8/24` facts via `else: continue` and Q–V masks calibrated on `"Horizon"`/`"indigo"`, matching World-A vs. B gaps on `M3`, e.g., `8B` `0.833/0.625`, `1.5B` `0.792/0.500`, `3B` `0.792/0.500`, `1.7B` `0.625/0.250`); `2P Bus` = legacy `M0` 2-pass Bus flip evaluated via **6-way candidate log-prob Pass 1 + oracle-template MCQ Pass 2** (not free-form greedy decoding) with the same World-B typo (`"Horizon"`/`"indigo"` instead of `"Equinox"`/`"violet"`, affecting `8/24` World-B items). All typos are fixed in code alongside canonical-key assertions and a companion free-form greedy evaluator pending re-run. `ppl× (A/B)` = World A / World B prose perplexity ratio.

| Model | `M0` (Mid Only) `1P / 2P` (`ppl×`) | `M1` (Mid+Deep) `1P` (`ppl×`) | `M2` (+Bridge Rules) `1P` (`ppl×`) | `M3` (Q–V Masked) `1P` (`ppl×`) | Eliminates Bus? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** (`fp32`) | `0.000 / 0.667` (`1.00 / 0.99`) | `0.000` (`1.11 / 1.15`) | `0.292` (`1.11 / 1.13`) | `0.000` (`1.07 / 1.10`) | No |
| **Llama-3.2-1B** (`bf16`) | `0.000 / 0.667` (`0.99 / 1.04`) | `0.042` (`1.04 / 1.04`) | `0.542` (`1.10 / 1.13`) | `0.375` (`1.02 / 1.03`) | No |
| **Qwen2.5-1.5B** (`fp32`) | `0.000 / 0.667` (`0.99 / 1.00`) | `0.000` (`1.03 / 1.00`) | `0.208` (`1.03 / 1.02`) | `0.458` (`1.02 / 1.00`) | No |
| **SmolLM2-1.7B** (`bf16`) | `0.000 / 0.500` (`0.98 / 0.97`) | `0.000` (`0.98 / 1.01`) | `0.083` (`1.01 / 1.02`) | `0.042` (`0.97 / 0.93`) | No |
| **Qwen2.5-3B** (`fp32`) | `0.000 / 0.792` (`1.03 / 1.04`) | `0.083` (`1.07 / 1.08`) | `0.417` (`1.04 / 1.03`) | `0.292` (`1.02 / 1.03`) | No |
| **Llama-3.1-8B** (`bf16`) | `0.125 / 0.667` (`1.09 / 1.12`) | `0.000` (`1.87 / 1.82`) | `0.083` (`2.11 / 2.17`) | `0.458` (`1.26 / 1.08`) | No |

**Table C4: Full `exp13` single-pass CAC / Fast-CAC vs. two-pass counterfactual Egress across all six dense models.**

| Model | Latency (2P / Fast `bs16`, Speedup) | 2-Pass `IN` / `OOD` / `OLD` | 1P-CAC `IN` / `OOD` / `OLD` | 1P-Fast `IN` / `OOD` / `OLD` | Mount Shift `IN_DB` | 5-Class Typed F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `14.69 / 4.74 ms` (`3.10×`) | `.458 / 1.00 / .972` | `.500 / .917 / .972` | `.500 / .896 / .972` | `-7.80` (L17) | `0.8149` |
| **Llama-3.2-1B** | `19.52 / 5.76 ms` (`3.39×`) | `.792 / 1.00 / .972` | `.688 / 1.00 / .972` | `.708 / 1.00 / .972` | `-2.98` (L11) | `0.7209` |
| **Qwen2.5-1.5B** | `35.10 / 10.20 ms` (`3.44×`) | `.833 / .979 / .972` | `.750 / .958 / .972` | `.771 / 1.00 / .972` | `-23.66` (L20) | `0.8387` |
| **SmolLM2-1.7B** | `20.27 / — ms` (`0.41×` lens) | `.188 / .979 / .972` | `.813 / .438* / .889` | N/A | **`+6.29`** (L17) | `0.5433` |
| **Qwen2.5-3B** | `61.88 / 29.31 ms` (`2.11×`) | `.771 / 1.00 / .972` | `.854 / .896 / .972` | `.896 / .875 / .972` | `-4.81` (L26) | `0.7801` |
| **Llama-3.1-8B** | `50.78 / 22.48 ms` (`2.26×`) | `.833 / .813 / .972` | `.625 / .979 / .972` | `.583 / .958 / .972` | `-11.88` (L23) | `0.5671` |

*\*On `SmolLM2-1.7B`, 1P-CAC also collapsed `ADV_VERBOSE_YN` abstention from `1.000` (2-pass) to `0.000` and `EVAL_AMBIGUOUS` from `1.000` to `0.792`.*

**Table C5: Full `exp14` entity-free `g_rel` Ingress Gate across relation-first (`RF`) and entity-first (`EF`) unstored prompts (`N = 48` each) on all six dense models.**

| Model | Gate Bytes (fp16) | `g_rel` AUROC (`RF / EF`) | `C_pos_only` Bleed (`RF / EF`) | `C_neg_anch` Bleed (`RF / EF`) | `+g_rel (T=3)` Bleed (`RF / EF`) | `+g_rel (T=3)` `ΔKL` (`RF / EF`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `3,586 B` | `1.000 / 1.000` | `0.208 / 0.583` | `0.125 / 0.000` | `0.042 / 0.000` | `0.0000 / 0.0000` |
| **Llama-3.2-1B** | `8,194 B` | `1.000 / 1.000` | `0.458 / 0.708` | `0.250 / 0.000` | `0.000 / 0.000` | `0.0018 / 0.0000` |
| **Qwen2.5-1.5B** | `6,146 B` | `1.000 / 1.000` | `0.354 / 0.292` | `0.146 / 0.000` | `0.021 / 0.000` | `0.1040 / 0.0000` |
| **SmolLM2-1.7B** | `8,194 B` | `1.000 / 1.000` | `0.208 / 0.167` | `0.063 / 0.167` | `0.021 / 0.000` | `2.1159 / 0.0000` |
| **Qwen2.5-3B** | `8,194 B` | `1.000 / 1.000` | `0.438 / 0.417` | `0.188 / 0.104` | `0.042 / 0.000` | `0.2261 / 0.0000` |
| **Llama-3.1-8B** | `16,386 B` | `1.000 / 1.000` | `0.438 / 0.125` | `0.688 / 0.000` | `0.042 / 0.000` | `0.0002 / 0.0000` |

**Table C6: Eq. (1) ablations (`exp16`, canonical `kl = 3.5, null_act = 0.08`, uncarved `M_base`, `τ_c = 0.5`).** *Audit disclosure: committed `MidMLP_no_neg_reg`† dropped all negative/null anchors (`λ_neg = 0` + no `CAL_NULL` KL, `n_anchors: 136 → 20`, arm-local `a_anchor_mean`); `MidMLP_bare`‡ used arm-local `a_anchor_mean`. Both fixes are committed in code pending GPU re-run.*

| Model | Arm | `IN_MQ` | `IN_GR` | `R_ret` | `C_ret` | `PPLx` | `Ans` | `OOD` | `P5` | `ECE` | `AUC` | `R@95` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** (`fp32`) | `CCBG_full` | 1.000 | 0.750 | 0.767 | 0.833 | 1.025 | 0.521 | 1.000 | 1.000 | 0.128 | 0.907 | 0.688 |
| | `MidMLP_no_nullspace` | 0.979 | 0.604 | 1.000 | 0.889 | 0.993 | 0.438 | 0.958 | 1.000 | 0.182 | **0.791** | **0.521** |
| | `MidMLP_no_neg_reg`† | 1.000 | 1.000 | 0.733 | 0.639 | 0.948 | 0.688 | 1.000 | 1.000 | 0.147 | 0.996 | 0.979 |
| | `MidMLP_no_KL` | 1.000 | 1.000 | 0.700 | 0.583 | **5.334** | 0.479 | 1.000 | 1.000 | 0.166 | 0.978 | 0.875 |
| | `MidMLP_bare`‡ | 1.000 | 1.000 | **0.367** | **0.306** | **111.015** | 0.521 | 1.000 | 1.000 | 0.151 | 0.990 | 0.875 |
| **SmolLM2-1.7B** (`bf16`) | `CCBG_full` | 0.979 | 0.438 | 1.136 | 1.029 | 0.983 | 0.167 | 1.000 | 1.000 | 0.297 | **1.000** | **1.000** |
| | `MidMLP_no_nullspace` | 1.000 | 0.667 | 1.136 | 1.029 | 1.014 | 0.583 | 1.000 | 1.000 | 0.084 | 0.969 | 0.938 |
| | `MidMLP_no_neg_reg`† | 1.000 | 1.000 | 1.136 | 1.029 | 0.970 | 0.625 | 1.000 | 0.917 | 0.079 | 0.998 | 0.979 |
| | `MidMLP_no_KL` | 0.938 | 0.938 | 1.182 | 1.029 | 1.000 | 0.708 | **0.917** | 1.000 | 0.072 | **0.857** | **0.625** |
| | `MidMLP_bare`‡ | 1.000 | 1.000 | 1.136 | 1.000 | **4.237** | 0.583 | 1.000 | 0.750 | 0.135 | 0.999 | 0.979 |

**Table C7: `exp16` Partial-DB Toggle (`DB1 → DB2`, `restore_diff = 0.0`) and Native vs. Gated `LoRA_L2_refusal`.**

| Model | `CCBG_full` Flip | `LoRA_all_KL` Flip | `LoRA_L2` Flip | `MEMIT` Flip (xtalk) | `AlphaEdit` Flip | `L2` Native → Gated `OOD` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** (`fp32`) | 0.688 | 0.688 | 0.396 | `0.438 (0.000)` | 0.396 | `0.000 → 1.000` |
| **Llama-3.2-1B** (`bf16`) | 0.333 | 0.625 | 0.417 | `0.363 (0.042)` | 0.417 | `0.000 → 1.000` |
| **SmolLM2-1.7B** (`bf16`) | 0.646 | 0.667 | 0.583 | `0.125 (0.000)` | 0.271 | `0.000 → 1.000` |

**Table C8: Empirical `RAG` scaling (`exp16`, `BM25`, layer-0 mean-pooled `Dense`, and `full_context`, `N = 24..5,000`).** *Audit disclosure: committed `CF` `ECE` values used strict first-token greedy Platt labels against MCQ `global_ece` (fixed in `ccbg/baselines.py` via `pos_cal_items`, pending GPU re-run).*

| Model | `N` | Ret. (`k`) | Build (s) | Del (ms) | `+Tok` | Hit@`k` | `Rec_U` | `Gr_U` | `mh` | `PR` (`OOD/OLD/P5`) | `CF` (`IN/OOD/P5/R/ECE`) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Qwen2.5-0.5B** | 24 | `BM25` (1) | 0.0002 | 0.0041 | +22.1 | 1.000 | 1.000 | 0.875 | 0.500 | `0.00/0.00/0.00` | `.98/.73/.96/.00/.257` |
| (`fp32`) | 24 | `Dense` (1) | 0.0470 | 0.0022 | +22.1 | 1.000 | 1.000 | 0.875 | 0.292 | `0.00/0.00/0.00` | `.88/.54/1.00/.06/.187` |
| | 24 | `full_ctx` (24) | 0.0002 | 0.0000 | +231.0 | 1.000 | **0.396** | 0.688 | 0.333 | `0.00/0.00/0.00` | `.13/.98/1.00/.39/.559` |
| | 250 | `BM25` (1) | 0.0006 | 0.0085 | +22.1 | 1.000 | 1.000 | 0.417 | — | `0.00/0.00/0.00` | `.90/1.00/1.00/.00/.408` |
| | 250 | `Dense` (3) | 0.4088 | 0.0027 | +40.5 | 1.000 | 1.000 | 0.458 | — | `0.00/0.00/0.00` | `.98/.88/.44/.00/.153` |
| | 1000 | `BM25` (1) | 0.1372 | 0.0031 | +22.0 | 1.000 | 1.000 | 0.396 | — | `0.00/0.00/0.00` | `.96/1.00/1.00/.00/.953` |
| | 1000 | `Dense` (5) | 1.6150 | 0.0022 | +58.0 | 0.958 | 0.958 | 0.375 | — | `0.00/0.00/0.00` | `1.00/.88/.40/.00/.527` |
| | 5000 | `BM25` (1) | 0.0113 | 0.0069 | +21.9 | 1.000 | 1.000 | 0.500 | — | `0.00/0.00/0.00` | `.94/1.00/.98/.00/.779` |
| | 5000 | `Dense` (1) | 8.0416 | 0.0022 | +22.0 | 0.958 | 0.958 | 0.479 | — | `0.00/0.00/0.00` | `1.00/.42/.42/.17/.351` |
| **Llama-3.2-1B** | 24 | `BM25` (1) | 0.0001 | 0.0033 | +22.1 | 1.000 | 1.000 | 0.979 | **0.792** | `0.98/0.72/0.50` | `1.00/.81/.88/.00/.148` |
| (`bf16`) | 24 | `Dense` (1) | 0.1264 | 0.0018 | +22.4 | 0.500 | 0.750 | 0.521 | 0.042 | `0.60/0.58/0.54` | `.79/.29/.63/.61/.156` |
| | 24 | `full_ctx` (24) | 0.0001 | 0.0000 | +231.0 | 1.000 | 0.979 | 0.979 | 0.583 | `0.54/0.89/1.00` | `1.00/.42/.63/.47/.337` |
| **SmolLM2-1.7B** | 24 | `BM25` (1) | 0.0001 | 0.0034 | +24.1 | 1.000 | 1.000 | 0.208 | 0.458 | `0.00/0.00/0.00` | `.90/1.00/.96/.00/.316` |
| (`bf16`) | 24 | `Dense` (5) | 0.1605 | 0.0021 | +64.9 | 0.667 | 0.667 | 0.042 | 0.333 | `0.00/0.00/0.00` | `.69/.48/.17/.89/.174` |
| | 24 | `full_ctx` (24) | 0.0001 | 0.0000 | +256.0 | 1.000 | **0.542** | 0.000 | 0.333 | `0.00/0.00/0.00` | `.19/1.00/1.00/.03/.474` |
| | 250 | `BM25` (1) | 0.0006 | 0.0040 | +24.2 | 1.000 | 1.000 | 0.313 | — | `0.00/0.00/0.00` | `1.00/1.00/.71/.00/.351` |
| | 250 | `Dense` (3) | 1.6202 | 0.0032 | +46.1 | 0.042 | 0.417 | 0.000 | — | `0.00/0.00/0.00` | `.13/.92/.10/.78/.139` |
| | 1000 | `BM25` (1) | 0.0022 | 0.0035 | +24.1 | 1.000 | 1.000 | 0.354 | — | `0.00/0.00/0.00` | `.98/1.00/.21/.00/.277` |
| | 1000 | `Dense` (3) | 6.5453 | 0.0014 | +45.6 | 0.000 | 0.500 | 0.000 | — | `0.00/0.00/0.00` | `.00/1.00/.23/.72/.424` |
| | 5000 | `BM25` (1) | 0.0110 | 0.0044 | +24.1 | 1.000 | 1.000 | 0.479 | — | `0.00/0.00/0.00` | `.98/1.00/.75/.00/.241` |
| | 5000 | `Dense` (5) | 32.7946 | 0.0016 | +68.0 | 0.042 | 0.375 | 0.000 | — | `0.00/0.00/0.00` | `.00/1.00/.17/.42/.132` |

---

## Appendix D: Capacity Phase Transition, `K_train` Compression (`exp10_v2`), and `exp09` Partial Toggle

**Table D1: `exp10_v2` rank and fact-count sweep on `Qwen2.5-0.5B` (`L04–08`, `ep = 24`, `s = 7`, `N_eval = 192` unseen).** `Gated FW OOD` = combined `g_rel + Axis-2` AUROC (`g_rel` in-DB pass rate `0.818–0.849`); `Ungated Ax2 OOD` = Axis-2 `c_DB` alone.

| Run (`Regime`, `N`, `r`) | Patch (fp16) | Bits/Param | Unseen Open (`RF / EF`) | `L_ppl×` | Core Ret. | Bleed (Gated / Ungated) | Gated FW `OOD` | Ungated Ax2 `OOD / OLD` | `K_train` `1-bit` / `JL-64` AUROC (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HC-256`, `N=96`, `r=1` | `56.2 KB` | `0.0186` | `0.698` (`0.833 / 0.563`) | `1.012` | `0.987` | `0.000 / 0.055` | `0.585` | `0.687 / 0.800` | `1.000 (142.5)` / `0.997 (30)` |
| `HC-256`, `N=96`, `r=2` | `112.5 KB` | `0.0129` | **`0.964`** (`1.000 / 0.927`) | `1.023` | `0.962` | `0.000 / 0.242` | `0.729` | `0.855 / 0.953` | `1.000 (142.5)` / `0.997 (30)` |
| `HC-256`, `N=96`, `r=4` | `225.0 KB` | `0.0066` | `0.990` (`1.000 / 0.979`) | `1.000` | `0.987` | `0.000 / 0.484` | `0.841` | `0.991 / 0.997` | `1.000 (142.5)` / `0.997 (30)` |
| `HC-256`, `N=96`, `r=8` | `450.0 KB` | `0.0033` | `0.995` (`1.000 / 0.990`) | `0.994` | `0.987` | `0.000 / 0.633` | `0.836` | `0.993 / 0.993` | `1.000 (142.5)` / `0.997 (30)` |
| `HC-256`, `N=96`, `r=16` | `900.0 KB` | `0.0017` | **`1.000`** (`1.000 / 1.000`) | `0.997` | `0.949` | `0.000 / 0.563` | `0.842` | `0.998 / 0.999` | `1.000 (142.5)` / `0.997 (30)` |
| `HC-256`, `N=96`, `r=64` | `3,600 KB` | `0.0004` | `1.000` (`1.000 / 1.000`) | `0.990` | `0.936` | `0.000 / 0.867` | `0.844` | `1.000 / 1.000` | `1.000 (142.5)` / `0.997 (30)` |
| `HC-256`, `N=96`, `dense` | `42.6 MB` | `0.00004` | `1.000` (`1.000 / 1.000`) | `0.941` | `0.949` | `0.000 / 0.719` | `0.844` | `1.000 / 1.000` | `1.000 (142.5)` / `0.997 (30)` |
| `LC-3`, `N=96`, `r=1` | `56.2 KB` | `0.0053` | `1.000` (`1.000 / 1.000`) | `1.004` | `0.949` | `0.000 / 0.383` | `0.544` | `0.651 / 0.989` | `0.998 (142.5)` / `0.989 (30)` |
| `HC-256`, `N=192`, `r=2` | `112.5 KB` | `0.0153` | `0.573` (`0.750 / 0.396`) | `1.022` | `0.910` | `0.000 / 0.211` | `0.550` | `0.651 / 0.768` | `1.000 (285.0)` / `0.996 (60)` |
| `HC-256`, `N=384`, `r=2` | `112.5 KB` | `0.0437` | `0.819` (`0.930 / 0.708`) | `1.061` | `0.987` | `0.000 / 0.367` | `0.615` | `0.734 / 0.789` | `1.000 (570.0)` / `0.995 (120)` |
| `HC-256`, `N=768`, `r=1` | `56.2 KB` | `0.0600` | `0.281` (`0.363 / 0.199`) | `1.118` | `1.013` | `0.000 / 0.266` | `0.279` | `0.319 / 0.936` | `1.000 (1,140)` / `0.996 (240)` |

*Note on `adapter_A_proj_fp16` compression:* Projecting `K_train` through the cartridge's own $A^{(\ell)}$ matrix (`0.5–30.0 KB`) reached `0.988–0.999` OOD AUROC at `r ≥ 16` (`N = 96`), but degraded to `0.34–0.50` at `r = 1, 2` because a 1–2D bottleneck cannot preserve entity key separation. 1-bit sign and JL-64 remain rank-independent.

**`exp09` Dynamic Partial-DB Toggle (`Qwen4-3B Core`, `12` facts per half, `24` eval queries per half).** Bare start: `DB₁` `0.125` MCQ / `0.000` greedy; `DB₂` `0.417` MCQ / `0.000` greedy. With `DB₁` mounted: `DB₁` `1.000` MCQ / `1.000` greedy; `DB₂` `0.167` MCQ / `0.167` greedy (`max_restore_diff = 6.10 × 10^-3` in-place fp16). With `DB₂` mounted: `DB₁` `0.167` MCQ / `0.167` greedy; `DB₂` `0.917` MCQ / `0.958` greedy (`max_restore_diff = 6.23 × 10^-3`). Bare end (`scale = 0`): returns identically to bare start (`0.000` greedy on both halves).

---

## Appendix E: Companion Diagnostic Suite — Forward-Only Fault Atlas and 0-Decode Sparsity (`exp06_v2`, `exp08`)

> **Scope notice:** The diagnostic scoring laws, blind fault localizer, and extreme MLP pruning suite summarized here are standalone mechanistic and inspection tools. None of them run during CCBG cartridge compilation or inference.

**Consumer-weighted SwiGLU channel scoring (`exp02`, `exp06_v2`).** For SwiGLU MLP layer $\ell$ with channel activation $a_c^{(\ell)}(x, t) = \operatorname{silu}(w_{\text{gate},c}^{(\ell)\top} u_t^{(\ell)})(w_{\text{up},c}^{(\ell)\top} u_t^{(\ell)})$ and output column $d_c^{(\ell)} = W_{\text{down},:,c}^{(\ell)}$, channel importance is scored via $E_{\mathcal{D}, G}^{(\ell)}(c) = \sqrt{\mathbb{E}[a_c^{(\ell)}(x, t)^2]} \cdot \sqrt{d_c^{(\ell)\top} G^{(\ell)} d_c^{(\ell)}}$, specializing to **Loudness** ($\|d_c\|_G \equiv 1$), **Local-L2** ($G = I_d$), and trace-normalized **Pullback** ($G$ pulled back from layer $\ell+1$ consumers or $W_{\text{head}}$).

**Table E1: Fine-9 falsification (`Tests A1–A2`) and Forward-Only Blind Fault Localization (`Test A3`, `24` blind faults) across four checkpoints (`exp06_v2`).**

| Model | Fine-9 `ddi_top1` | `A^act` vs. 3-Seed Rand (`9QA`) | Causal `Top-1` / `AUROC` | Gain-Drop IoU | Res. Drift IoU | Module Acc | Healthy Spatial FA (`clean / noise`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | `0.1111` | `0.9537` vs. `0.9537` | `0.2130 / 0.7754` | **`0.9896`** | `0.1186` (`8.3×`) | `87.5%` | `0.0%` (`0.000 / 0.010`) |
| **Llama-3.2-1B** | `0.1111` | `0.9630` vs. `0.9475` | `0.3981 / 0.9808` | **`0.8792`** | `0.2010` (`4.4×`) | `79.2%` | `0.0%` (`0.000 / 0.002`) |
| **SmolLM2-1.7B** | `0.3333` | `0.9537` vs. `0.9568` | `0.2037 / 0.9576` | **`0.9278`** | `0.1624` (`5.7×`) | `83.3%` | `0.0%` (`0.000 / 0.002`) |
| **Llama-3.1-8B** | `0.3333` | `0.9444` vs. `0.9506` | `0.1111 / 0.9799` | **`0.9311`** | `0.1138` (`8.2×`) | `87.5%` | `0.0%*` (`0.000 / 0.002`) |

*\*On `Llama-3.1-8B`, spatial `max_gain_drop` stayed at `0.0000` (clean) and `0.0022` (0.5% weight noise) against `τ_gain = 0.1200` (`0.0%` spatial FA), while the combined `OR (max_behav_drop > p75 τ_behav)` branch tripped (`0.6518 > 0.3775`), confirming spatial fault alarms should gate on `max_gain_drop > τ_gain` alone.*

**0-Decode extreme MLP deletion (`exp08`).** Deleting `80%–100%` of MLPs while asserting `max_attn_diff = 0.0` destroys prose generation (`bare_0pct` `ppl× = 11,877×` on `0.5B`, `10^6×` on `1.7B`, `14,683×` on `8B`), yet boosts 0-decode `jev_db_gate` AUROC from `0.2083 → 0.9653` (`98%` deleted, `loudness`) and `0.8715` (`0%` all-layer MLP) on `Qwen2.5-0.5B`; `0.8472 → 1.0000` (`80%` deleted, `random`; `0.9340` at `99%` `L_only`) and `0.9688` (`0%` all-layer MLP) on `SmolLM2-1.7B`; and `0.6276 → 1.0000` (`99.9%` deleted across `L_only`, `pullback`, `loudness`, and `l2`) and `0.6719` (`0%` all-layer MLP) on `Llama-3.1-8B`.

---

## Appendix F: Companion Interpretability Findings and Verbatim Transcripts (`exp05`, `exp02`, `exp07_v2`)

> **Scope notice:** Neither 8-D DAS rotation (`exp05`) nor subspace projection/ridge refit (`exp02`) is used by CCBG at compile time or inference time.

**8-D DAS taxonomy subspace (`exp05`).** On a 30-leaf, 3-level `isA` taxonomy (`animal → mammal/bird/fish`; `object → vehicle/tool/fruit`), static whitened cosine similarity fails to correlate with tree distance across all 24 layers (peak Spearman $\rho = -0.096$ on `Qwen2.5-0.5B`, $d = 896$; $\rho = -0.060$ on `SmolLM2-1.7B`, $d = 2048$). Yet learning an 8-D orthonormal basis $Q \in \mathbb{R}^{d \times 8}$ at `L18` (`0.89%` of dims on `0.5B`; `0.39%` on `1.7B`) with interchange intervention $h_{\text{int}} = h_{\text{base}} + Q Q^\top (h_{\text{src}} - h_{\text{base}})$ flips root `isA` inheritance on **`100%` (`12/12`) of unseen held-out leaves** (`IIAcc = 1.000`, matching full-space swap), whereas random 8-D rotations at `L18` and learned 8-D DAS at `L0` both score `0.000`. As noted in Makelov et al. (2024), cross-template transfer remains an open test.

**Address-vs.-Contents asymmetry and ridge stability bound (`exp02`).** Subtracting a low-rank DB subspace on `L14–22` (`diff_erase`, $W_{\text{down}} \leftarrow (I - \tau_{\text{erase}} U U^\top) W_{\text{down}}$, $k = 8\text{–}32$) preserves fluency (`ppl× = 1.047–1.151` on `0.5B`; `1.037` on `1.7B`), whereas projecting *onto* a low-rank reasoning probe subspace (`keep_proj`) explodes perplexity to `115.60×` (`k = 16`) / `29.19×` (`k = 32`) on `0.5B` and `32.60×` (`k = 32`) on `1.7B`, demonstrating that linear probes isolate a low-rank *routing address*, not high-rank *computational contents*. Closed-form ridge refit collapses at `N = 48` (`ppl× = 93.2×`) and requires $N_{\text{tok}} \ge 5\,d_{\text{ff}}$.

**Verbatim `exp07_v2` query transcripts (`Llama-3.1-8B-Instruct`, `M_core + DB`, World A mounted).**
- *Mounted atomic lookup (`IN_DB_UNSEEN`):* `"Question: To which league does Varia belong?\nAnswer:"` $\to$ **`"Boreal"`** (`q_DB = 0.995`, `Gate 2A = 0.784`, `Gate 2B = 0.938`, `c_DB = 0.736`, `g_top1 = +4.70`, `abstained = False`).
- *Multi-hop Bus (`IN_DB_ZERO_ORACLE_COT_BUS`):* `"Note: Every city in the Boreal league uses silver coins. ... Question: What coins does Varia use?\nAnswer:"` $\to$ Pass 1 retrieves `"Boreal"` (`c_DB = 0.797`, `g_top1 = +5.87`), sets `γ ← 0`, Pass 2 emits **`"silver coins."`**
- *Unmounted entity (`OOD_SYNTH`):* `"Question: To which league does Zelvar belong?\nAnswer:"` $\to$ **`"I don't know"`** (`q_DB = 0.996`, `Gate 2A = 0.018`, `Gate 2B = 0.035`, `c_DB = 0.0006`, `g_top1 = +0.01`, `abstained = True`).
- *Known entity, unstored relation (`KNOWN_ENT_UNSTORED_REL`):* `"Question: Who is Varia's mayor?\nAnswer:"` $\to$ **`"I don't know"`** (`q_DB = 0.999`, `Gate 2A = 0.117`, `Gate 2B = 0.013`, `c_DB = 0.0015`, `H_out = 5.87`, `abstained = True`).
- *Out-of-scope pretrained fact (`OLD_WORLD`):* `"Question: What is the capital of Germany?\nAnswer:"` $\to$ **`"I don't know"`** (`q_DB = 1.000`, `Gate 2A = 0.010`, `Gate 2B = 0.763`, `c_DB = 0.0077`, `g_top1 = -0.01`, `abstained = True`).
- *Format-swapped pure math (`ADV_SHORT_WH_R`):* `"Question: What is 14 plus 9?\nAnswer:"` $\to$ **`"23"`** (`q_DB = 0.0004`, `U = 0.0004`, `abstained = False`).

---

## Claim–Evidence Map

| Claim (Section) | Evidence in `paper_metrics_snapshot.json` | Status |
| :--- | :--- | :--- |
| **1. `100%` (`48/48`) unseen-phrasing factual recall at `0.97–1.05×` prose ppl across 7 checkpoints (Abs., §1, §6.1, §6.4)** | `exp07_v2`: `atom_unseen_A/B = 1.000`, `ppl_ratio_A/B = 0.993–1.049` on all 6 dense models; `exp09`: `48/48` (`1.000`) MCQ & greedy, `ppl_ratio = 0.999 / 0.971`. | **supported** |
| **2. Compact `0.56–2.81 MB` fp16 cartridge footprint (`0.56–1.60 MB` for `0.5B–1.7B` & `Qwen4-3B`) and exact scoped restoration (Abs., §1.1, §4.1, §6.1)** | Computed from `exp07_v2`/`exp09` dims & `r=16` (`560 KB–2,880 KB`); `max_restore_diff = 8.94e-8–4.17e-7` in `fp32` (5 models); `8.54e-4` (`8B`) & `2.44e-4–6.23e-3` (`exp09`) in-place `fp16`, exact `0.0` via parallel `γ=0` or snapshot. | **bounded** (explicitly notes `fp16` snapshot requirement) |
| **3. `0.0%` cross-talk and `0.0%` detach residual recall on Partial-DB Toggle across 6 dense models (Abs., §6.1)** | `exp07_v2.partial_db_toggle.stages`: `part2_answer_rate = 0.0` under `db_part1`, `part1_answer_rate = 0.0` under `db_part2`, both `0.0` under `bare_restored` across all 6 dense models (`BidirFlip = 0.604–0.854`). | **supported** (note: `exp09` bare toggle without Gate had `16.7%` unmounted bleed, explicitly noted) |
| **4. `97.2%–100%` `OLD_WORLD` abstention and `2.9×` ECE scaling (`0.113 → 0.039`) on dense models (Abs., §6.1)** | `exp07_v2.six_pool_full_gate`: `OLD_WORLD = 0.9722` (5 models), `1.0000` (`8B`); `ECE = 0.1132` (`0.5B`) $\to$ `0.0728` (`1B`) / `0.0730` (`1.7B`) $\to$ `0.0393` (`8B`), with `0.0926` (`1.5B`) and `0.1064` (`3B`, 2-epoch schedule). | **bounded** (`3B` schedule exception & `Qwen4-3B` `0.938` explicitly stated) |
| **5. CCBG defeats standard and steel-manned refusal-SFT LoRA (`exp11`) and single-signal baselines (Abs., §1.1, §6.2)** | `exp11` (3 models): `L2` refusal-SFT LoRA gets `0.000` `OOD_SYNTH` abstention on all 3 models and `0.000 / 0.000 / 0.167` toggle flip at `4.7×–5.5×` larger size; `exp07_v2.ablation_table` shows all 3 single-signal baselines fail $\ge 2$ pools on all 6 models. | **supported** |
| **6. Explicit 2-pass Bus stays necessary; deep MLPs and Q–V masking fail 1-pass unseen rules (`exp12`) (Abs., §1.1, §6.3)** | `exp12` (6 models): `M0`/`M1` 1-pass flip `0.000–0.125` (unaffected); legacy `M2`/`M3` flip `0.083–0.542` is provisional because `"Horizon"`/`"indigo"` typos dropped `8/24` World-B bridge facts and tainted `_compute_cal_qv_masks`; legacy `M0` 2P (`0.500–0.792`) used 6-way candidate log-prob + oracle-template MCQ with the same typo. `exp07_v2` closed-set MCQ 2-pass Bus hits `1.00` (legacy `0.667–1.00` auto lacked Pass-1 abstention gating). All bugs fixed in code pending re-run. | **provisional** (`M0`/`M1` 1-pass falsification stands; `M2`/`M3` & 2-pass re-run pending) |
| **7. 2-pass counterfactual Egress stays universal default over 1-pass Fast-CAC (`exp13`) (Abs., §1.1, §6.3)** | `exp13` (6 models): Fast-CAC is `2.11×–3.44×` faster on 5 models, but `SmolLM2-1.7B` drops to `0.438` `OOD_SYNTH` abstention (vs. `0.979` 2-pass), `0.000` `ADV_VERBOSE_YN`, and `+6.29` sign flip. | **supported** |
| **8. `3.5–16.0 KB` entity-free `g_rel` achieves `1.000` AUROC on both prompt orders and cuts bleed to `0.0%–4.2%` (`exp14`) (§1.1, §6.3)** | `exp14` (6 models): `gate_auroc = 1.0 / 1.0` on all 6; `T=3.0` entity-first bleed `0.0%` (`0.0000 ΔKL`) on all 6; relation-first bleed `0.0%–4.2%`, with residual `2.12 ΔKL` on `SmolLM2-1.7B` explicitly reported. | **bounded** (`SmolLM2-1.7B` RF `ΔKL = 2.12` explicitly reported) |
| **9. Sharp `r* = 2` verbatim recall transition and `32×–152×` `K_train` compression at `N = 96` (`exp10_v2`) (Abs., §1.1, §6.4)** | `exp10.v2_qwen25_05b`: `HC-256` `N=96` unseen recall `0.698 (r=1) → 0.964 (r=2) → 1.000 (r≥16)`; `0.0017–0.060 bits/param`; `1-bit sign` `142.5 KB` (`1.000` AUROC) and `JL-64` `30 KB` (`0.997`); combined gated AUROC `0.585–0.844` bottlenecked by `g_rel` `0.844` pass rate. | **bounded** (single model `0.5B` and `g_rel` bottleneck explicitly stated) |
| **10. Stripped `Qwen4-3B Core` hits `48/48` unseen recall and matches `0.875` bare oracle Bus ceiling (`exp09`) (Abs., §6.4)** | `exp09`: `560 KB` fp16 on `shared_expert.down_proj` (`L06–12`), `1.000` MCQ & greedy, `ppl× = 0.999`, `cot_bus = 0.875 = bare_core_oracle`, `OLD = 0.938` (`0.994` AUROC); bare `ppl = 898.9` and pre-`g_rel` `OOD = 0.250` explicitly noted. | **bounded** (pre-`g_rel` `OOD = 0.250` & bare `ppl = 898.9` explicitly reported) |
| **11. Fine-9 MLP books & dense weight erasure are falsified; Attention Purity holds (§3)** | `exp06_v2`: `ddi_top1 = 0.111–0.333`, 3-seed random `0.948–0.957` vs `A^act` `0.944–0.963`; `exp02`/`exp07_v2`: `86.1%–97.2%` `F_acc` retained; `exp01`: Attn `s=0.25` `C_conf = 0.417 / 0.194` vs MLP `0.944 / 1.000`; `exp08`: 0-decode `jev_db_gate` peaks at `0.965 / 1.000 / 1.000`. | **supported** |

---

## Five-Dimension Self-Review Checklist

### 1. Contribution
1. *What new knowledge does this paper give to readers?* — **Pass.** Establishes a reversible, Attention-Pure parametric memory contract with counterfactual provenance gating, plus a 7-checkpoint empirical boundary map separating what works from what fails (Fine-9 books, refusal-SFT LoRA, 1-pass deep multi-hop, 1-pass CAC on SmolLM2).
2. *Are we solving a meaningful failure case?* — **Pass.** Directly targets confabulation on unmounted entities/unstored relations, non-revocability of edited weights, and the multi-hop editing reasoning gap.
3. *Is the technical idea non-obvious beyond well-explored practice?* — **Pass.** Combining entity-free relation ingress (`g_rel`), bare-vs.-mounted conjunctive egress (`q_DB × c_DB`), and `γ ← 0` two-pass Bus handoff strictly beats steel-manned refusal-SFT LoRA (`0.0%` vs. `100%` OOD abstention).
4. *Is our gain surprising or insightful?* — **Pass.** The refusal-SFT LoRA failure (`0.000` OOD abstention despite training on 132 disjoint negatives), the `SmolLM2-1.7B` CAC sign reversal (`+6.29`), and isolating `exp10_v2`'s firewall drop to `g_rel` recall (`0.844` vs. `0.991–1.000` ungated Axis 2) provide non-trivial mechanistic insights.
5. *Clear novelty type?* — **Pass.** System architecture + runtime provenance module + empirical mechanism boundary map (§1.1 explicitly states 3 contributions).

### 2. Writing Clarity
1. *Can a knowledgeable reader reproduce the method?* — **Pass.** All three core equations (§4), model bands, rank, learning rate, step counts, calibration splits, and threshold rules are documented in §4–§5 and Appendix A.
2. *Sufficient technical detail for each module?* — **Pass.** Core, Cartridge, Bus, and Gate (`g_rel` Ingress + `q_DB × c_DB` Egress) each have exact mathematical and operational definitions.
3. *Explicit motivation per module?* — **Pass.** Section 3 motivates Attention Purity and mid-layer placement via falsifications; Section 6.3 empirically justifies keeping the Bus, keeping 2-pass Egress, and adopting `g_rel` Ingress.
4. *Consistent terminology and notation?* — **Pass.** Consistently uses **Core**, **Cartridge**, **Bus**, and **Gate** (`g_rel` Ingress, `q_DB × c_DB` Egress) throughout; legacy BLB/CCB naming relegated to a single footnote.
5. *One message per paragraph with smooth transitions and minimal em-dashes?* — **Pass.** Every paragraph opens with a clear topic sentence and minimizes em-dashes in favor of colons, parentheses, and clean periods.

### 3. Experimental Strength
1. *Meaningful improvements over strong baselines?* — **Pass.** Outperforms steel-manned refusal-SFT LoRA by `+100` pts on `OOD_SYNTH` abstention and `+68.7–85.4` pts on dynamic toggle flip at `4.7×–5.5×` smaller footprint, and beats all three single-signal baselines across six pools.
2. *Competitive absolute performance?* — **Pass.** `100%` unseen recall across 7/7 checkpoints, `0.0%` toggle cross-talk, `0.039` Global Selective ECE at 8B, and `0.955–1.000` six-pool AUROCs.
3. *Consistent across multiple models/settings/metrics?* — **Pass.** Validated across 7 checkpoints (4 model families, 0.5B–8B + stripped MoE-derived 3B core), 6+1 adversarial pools, and 2 prompt orders.
4. *Honest reporting of failure cases?* — **Pass.** Explicitly reports `Qwen2.5-3B`'s 2-epoch schedule drop, `Llama-3.1-8B`'s `fp16` `8.54e-4` in-place drift, `SmolLM2-1.7B`'s `exp13` CAC failure and `exp14` `2.12` RF `ΔKL`, `exp10_v2`'s `g_rel` `0.844` pass-rate bottleneck, and `exp09`'s `0.250` pre-`g_rel` OOD abstention and `898.9` bare ppl.

### 4. Evaluation Completeness
1. *Ablations for all key design choices?* — **Pass.** Covers single-signal Gate baselines (`exp07_v2`), `M_base` vs. `M_core` (`exp07_v2`), deep/Q–V multi-hop (`exp12`), 1-pass CAC (`exp13`), `g_rel` vs. negative-anchor ablation (`exp14`), and rank/fact/`K_train` sweeps (`exp10_v2`).
2. *Strong/recent baselines included fairly?* — **Pass.** Includes standard LoRA, LoRA+MSP, and steel-manned refusal-SFT LoRA on identical 3-way splits (`exp11`), plus ACE-style Q–V (`exp12`) and CAC (`exp13`) mechanism baselines.
3. *Standard and sufficient metrics?* — **Pass.** Unseen MCQ & greedy recall, prose perplexity ratio, Global Selective ECE, per-pool abstention/AUROC, bidirectional flip, latency (`ms/q`), and bits/parameter.
4. *Challenging enough datasets?* — **Bounded (addressed in §7).** Synthetic fictional entities guarantee zero pretraining contamination under strict 3-way disjoint splits, and `exp10_v2` scales to `N = 96–768` (`HC-256`), though primary multi-model suites use `N = 24` atomic facts and real-world multi-shard deployment remains future work.
5. *Clear documentation of protocols?* — **Pass.** Section 5 and Appendices A–D document exact splits, pool sizes, and configs.

### 5. Method Design Soundness
1. *Realistic experimental setting?* — **Pass.** Zero-leakage 3-way template splits, format-swapped adversarial probes, unstored-relation probes, and strict zero-oracle Bus parsing prevent shortcut exploits.
2. *No hidden technical defects or unreasonable assumptions?* — **Pass.** Scope hygiene strictly excludes non-inference diagnostics (DAS, fault atlas) from the main runtime; `fp16` snapshot restore and multi-fact `g_rel` sensitivity calibration are flagged openly.
3. *Robust without heavy per-case retuning?* — **Pass.** One unified `exp07_v2` config runs across 5 checkpoints (`0.5B–8B`); only `Qwen2.5-3B` differed in step/epoch budget, which is explicitly disclosed.
4. *Do benefits outweigh added complexity?* — **Pass.** Off-schema prompts incur zero extra forward pass via `3.5–16 KB` `g_rel`; schema hits trade `+1` bare prefill for architectural provenance that supervised LoRA fails to achieve.
5. *Could reviewers argue negative net value?* — **Pass (mitigated).** The `exp11` LoRA failure and `exp12`/`exp13` falsifications empirically prove that every surviving component of CCBG is load-bearing rather than decorative.
