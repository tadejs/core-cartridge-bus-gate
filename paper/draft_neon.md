# Paper Snapshot Draft: Core–Cartridge–Bus–Gate (CCBG)

> **Target format:** Two-column ML conference submission (strictly $\le 8$ pages for Title, Abstract, and Sections 1–7, excluding References and Appendices A–F).
> **Single source of truth for all numbers:** `paper/data/paper_metrics_snapshot.json` (snapshot date `2026-12-28`, `main(2ca9f44)+exp20(3b19b5d)`), `reports/exp17_wikidata_compression_summary.md`, and `reports/exp17_neon_review.md`.

> **Current-First Architecture Note:** The primary CCBG stack evaluated in this draft is: **(1) uncarved frozen `M_base` Core** (`0%` self-attention and non-band MLPs modified), **(2) `gate_up_down` SwiGLU low-rank mid-layer MLP Cartridges**, **(3) fused 1-pass `PreBandIngressGate` (`L_pre`) + `LocalMidBandEgress` Gate**, and **(4) non-terminating Scoped Memory-Bus (`HIT / MISS / BYPASS`)**. Earlier configurations (`down_only` cartridges, late-layer-pruned `M_core`, hard-terminating egress, and rigid legacy 2-pass Bus) are explicitly tagged **`[LEGACY / SUPERSEDED]`** where retained for historical context (`exp07_v2`, `exp11`, `exp16`).

---

## 0. Compact Section Outline & Target Page Budget (Main Body: ~8.0 Pages)

| Section | Role & Core Message | Visuals / Math | Target Budget |
| :--- | :--- | :--- | :---: |
| **Title & Abstract** | Knowledge-engineering motivation, current-first 4-block CCBG stack, core Track 6 (`exp15`), `scale64k`/`exp20`, `exp16`, and real-world Wikidata (`exp17`) results with explicit caveats. | — | 0.35 p |
| **1. Introduction** | Three invariants broken by monolithic weights; why RAG/LoRA/ROME miss them; CCBG teaser overview; explicit **1.1 Claims & Novelty**. | `[Fig. 1]` Teaser | 1.00 p |
| **2. Related Work & Positioning** | Structured comparison vs. RAG, LoRA, and ROME/MEMIT; concise synthesis of interpretability, editing, capacity, abstention, recall order, and multi-hop literature. | `[Table 1]` | 0.60 p |
| **3. Mechanistic Foundations & Falsified Assumptions** | Two falsifications (Fine-9 MLP books; incomplete dense weight erasure) and two surviving macro invariants (Attention Purity Law; Safe Mid-Layer Band). | — | 0.55 p |
| **4. Core–Cartridge–Bus–Gate Architecture** | Uncarved `M_base` Core, `gate_up_down` Cartridges, 1-pass `PreBandIngressGate` + `LocalMidBandEgress` (with optional 2-pass counterfactual baseline), and non-terminating Scoped Memory-Bus. | Eqs. (1)–(3) | 1.50 p |
| **5. Experimental Setup** | Seven checkpoints (4 families, `0.5B–8B` + stripped `Qwen4-3B` Core), synthetic 3-way disjoint splits, `N = 360` real-world Wikidata snapshot (`exp17`), and capacity/baseline protocols. | — | 0.55 p |
| **6. Results & Mechanism Decisions** | 6.1 Track 6 1-pass Gate & Scoped Bus (`exp15`); 6.2 `scale64k` & `exp20` capacity ceiling + `exp10_v2` (`0.5B`/`1B`); 6.3 Real-world Wikidata (`exp17`, H1 falsified + H2 tension + audit caveats); 6.4 Decoupled baselines (`exp16`, legacy `down_only`+2P caveats); 6.5 Mechanism decisions & legacy cross-model history (`exp07_v2`, `exp09`, `exp11`–`exp14`). | `[Tables 2–5]`, `[Figs. 2–4]` | 2.85 p |
| **7. Limitations & Conclusion** | Honest operational boundaries (H1 falsified, Wikidata gating tension & aliases, `N=16k–64k` wall, `exp18`/`exp19` pending GPU runs, `exp16` refresh) and restrained conclusion. | — | 0.60 p |
| **References & Appendices A–F** | Verified bibliography; full specs/footprints (A), legacy `exp07_v2` 6-pool & `M_base` vs. `M_core` (B), `exp11`–`exp14` & `exp16` tables (C), `exp10_v2` (`0.5B`/`1B`) & `exp09` (D), Fault Atlas & 0-decode `exp08` (E), 8-D DAS & transcripts (F). | Tables A1–F2 | Uncapped |

---

# Core–Cartridge–Bus–Gate (CCBG): Reversible, Provenance-Gated Parametric Memory for Language Models

## Abstract

Pretrained language models fuse procedural reasoning with static trivia inside the same dense weights, violating three knowledge-engineering invariants: compact structured encoding outside the context window, fine-grained revocability without retraining, and safety by construction against confabulation. We introduce **Core–Cartridge–Bus–Gate (CCBG)**, a runtime architecture that freezes the uncarved base Transformer **`M_base`** as the reasoning **Core** (`0%` of self-attention and non-band MLPs modified; owns turn execution and never hard-aborts), compiles portable `(s, p, o)` triples into reversible mid-layer SwiGLU **`gate_up_down`** low-rank MLP **Cartridges** (`0.55–2.81 MB` fp16 at legacy `r=16` `down_only`; `173–783 KB` `gate_up_down` at `N=360` Wikidata; `1.01–4.05 MB` at `N=3,072`) mounted via zero-mutation parallel hooks (`W + γ · g_rel_pre · ΔW`), enforces provenance with a **1-pass fused Gate** (`PreBandIngressGate` at `L_pre`, `1.8–8.2 KB` fp16 + `LocalMidBandEgress`, retaining 2-pass counterfactual `q_DB × c_DB` as an optional baseline), and routes typed non-fatal return codes (`HIT / MISS / BYPASS`) over a side-attached **Scoped Memory-Bus** (`γ = 0` on Core deduction). Across six dense checkpoints (`0.5B–8B`, `exp15` Track 6, Colab L4 `bfloat16`), the 1-pass Gate runs **`1.35×–1.62×` faster** than 2-pass, resolves `SmolLM2-1.7B`'s `exp13` collapse (`0.438 → 1.000` OOD abstention), reaches **`1.000` abstention across all five out-of-scope pools on 6/6 models** at `τ_c = 0.50` (`ECE 0.0252–0.0914`; `IN_DB` answer rate `0.625–0.958` at `τ_c = 0.30`; `Qwen2.5-0.5B` Suite 4 trigger AUROC `0.8716`), and achieves **`0.625–0.875` multi-part mixed joint accuracy** (vs. `0.000` legacy hard-abort). Scaling tests on `Qwen2.5-0.5B` (`exp15` `scale64k`, `exp20`) show `gate_up_down` beats `down_only` by **`+47.6 pp` at `N = 3,072`** (`0.6865` vs. `0.2109`), hits **`1.0000` unseen recall at `N = 3,072` (`r = 24, ep = 24, lr = 0.0025`, `ppl_u = 1.2067`)**, and encounters a hard single-cartridge capacity wall at **`N = 16,384–65,536`** (`0.000–0.299`, `ppl_u = 3.03–152.30×`), while `exp10_v2` extends `Llama-3.2-1B` to `N = 1,536` (`0.9984` at `r=16`, 3-seed verified at `N=96/768`). On **`N = 360` real-world Wikidata facts across 5 models (`exp17`, 90 runs)**, exact iso-param/iso-rsLoRA `gate_up_down` outperforms `down_only` by **`+21.9 pp` (`0.5B`) and `+41.8 pp` (`1.5B`)** by curbing template overfitting (`gen_gap = 0.722` on `1.5B`). Crucially, `exp17` **falsifies the hypothesis that larger models compress facts more efficiently** (`L5_~690K` `eval_em`: `0.944 → 0.942 → 0.829 → 0.819 → 0.782`, exact two-sided permutation `p = 0.0167`), uncovers a bimodal **Ingress-vs-Egress depth tension** alongside weak alias recall (`0.177–0.371`), and reveals that stock `LocalMidBandEgress` degrades under `gate_up_down` (rescued on `early_mid` by an unmounted-`M_base` cosine variant requiring 1-pass fusion). Decoupled baseline experiments (`exp16`, legacy `down_only` + 2-pass Gate; `gate_up_down` + 1-pass refresh queued) show CCBG's counterfactual Gate is a plug-and-play wrapper rescuing `LoRA_all_KL`, refusal-SFT LoRA, `MEMIT`, and `AlphaEdit` to `1.000` `OOD_SYNTH` and `0.972` `OLD_WORLD` abstention, while `BM25` RAG dominates build, deletion, and exact-lexicon recall to `N = 5,000` at recurring prompt-token costs.

---

## 1. Introduction

Software systems never compile a mutable database into a processor's microcode, deploy it without a schema, and hope it refuses queries for missing tables. Yet monolithic pretrained language models entangle syntax, reasoning, and static trivia inside the same dense matrices. From a knowledge-engineering standpoint, this breaks three invariants: (i) *encoding structured knowledge* compactly without paying recurring context-window costs, (ii) *fine-grained control and revocability* to inspect, mount, swap, or detach domain facts instantaneously with zero residual recall, and (iii) *safety by construction*, where missing facts abstain via architectural provenance rather than brittle supervised refusal heuristics.

Existing memory augmentation paradigms satisfy only subsets of these invariants. Retrieval-augmented generation (RAG) preserves inspectability and revocability, but scales inference cost with prompt length and falls back to parametric priors when context is incomplete. Low-rank adaptation (LoRA; Hu et al., 2022) writes compact deltas, yet standard adapters modify attention and MLP weights jointly, risk prose drift, and lack causal ownership; even refusal-supervised LoRA learns surface predicate triggers rather than verifying mounted facts (`exp11`, Section 6.5). Direct weight editors such as ROME and MEMIT (Meng et al., 2022a,b) target mid-layer MLPs, but mutate weights permanently, drift under sequential updates, provide no abstention gate, and fail single-pass multi-hop composition (Zhong et al., 2023; Cohen et al., 2024).

We present **Core–Cartridge–Bus–Gate (CCBG)**, a systems architecture for reversible, provenance-gated parametric memory (`[Fig. 1]`).[^1] CCBG enforces four explicit contracts over an uncarved Transformer stack **`M_base`**:
1. **Frozen Core (`M_base`):** `100%` of self-attention, layer norms, embeddings, and non-band MLPs remain untouched; the Core owns conversation turn-taking and never hard-aborts on a missing lookup.
2. **SwiGLU `gate_up_down` Cartridges:** Portable `(s, p, o)` triples compile into compact reversible low-rank MLP patches (`gate_proj`, `up_proj`, `down_proj` across 4–5 profiled mid-layers), mounted in parallel (`W + γ · g_rel_pre · ΔW`) with exact `0.0` restoration (`max_abs_restore_diff = 0.0`).
3. **1-Pass Default Gate:** A strictly causal `PreBandIngressGate` (`g_rel_pre` at `L_pre = min(L_bind) - 1`, `1.8–8.2 KB` fp16) pairs with same-pass `LocalMidBandEgress` (retaining 2-pass counterfactual `q_DB × c_DB` as an optional baseline).
4. **Scoped Memory-Bus:** Non-fatal typed return codes (`HIT(value)` / `MISS(slot)` / `BYPASS`) return to the frozen Core (`γ = 0`) for both multi-hop rule deduction and transparent non-terminating abstention.

> **`[Fig. 1: Teaser / Current CCBG Architecture]`**: *Symmetric comparison of a standard Transformer and CCBG over the identical uncarved `M_base` stack. CCBG freezes 100% of self-attention and non-band weights (Core), mounts zero-mutation parallel SwiGLU `gate_up_down` low-rank patches (`0.55–2.81 MB` fp16 legacy `r=16`; `173–783 KB` `exp17`; `1.01–4.05 MB` `exp20`) in profiled mid-layer MLPs (Cartridge), brackets execution with 1-pass `PreBandIngressGate` (`L_pre`) and `LocalMidBandEgress` (Gate), and returns non-fatal `HIT / MISS / BYPASS` codes to the `γ = 0` Core (Bus).*

[^1]: Earlier drafts used Backbone–Library–Bus (BLB), Core–Cartridge–Bus (CCB), late-pruned `M_core`, and `down_only` cartridges before red-teaming falsified fine-grained MLP "books" (`exp06_v2`), late-layer pruning (`exp02`/`exp07_v2`), and `down_only` template overfitting (`exp15` `scale64k`, `exp17`).

### 1.1 Claims and Novelty

CCBG builds on established mechanistic findings: MLPs as key-value memories (Geva et al., 2021), mid-layer factual editing (Meng et al., 2022a,b), attention-head routing and conflict arbitration (Olsson et al., 2022; Yu et al., 2023; Ortu et al., 2024), multi-hop editing failures (Zhong et al., 2023; Cohen et al., 2024), causal subspaces (Geiger et al., 2023; Wu et al., 2023, 2024; Makelov et al., 2024), and 2026 studies on adapter capacity (Tan et al., 2026; Xu et al., 2026; Back et al., 2026), commit-abstain circuits and abstention directions (Nguyen et al., 2026; Itai et al., 2026), relation-before-entity recall order (Agarwal, 2026), deep Q–V editing (Yang et al., 2026), and zero-SGD reasoning core extraction (Sengupta, 2026). We make three focused contributions:

1. **A reversible, Attention-Pure `gate_up_down` mid-layer MLP cartridge contract on uncarved `M_base`.** Compact parallel low-rank patches (`0.55–2.81 MB` fp16 at legacy `r=16` `down_only`; `173–783 KB` `gate_up_down` at `N=360` Wikidata; `1.01–4.05 MB` at `N=3,072`) achieve exact `0.0` restoration via parallel hooks (`γ = 0`) and crush iso-parameter `down_only` on paraphrase generalization (`+47.6 pp` at `N=3,072` in `scale64k`; `+21.9 pp` / `+41.8 pp` exact iso-param/iso-rsLoRA on `0.5B`/`1.5B` Wikidata in `exp17`).
2. **A 1-pass default provenance Gate and non-terminating Scoped Memory-Bus validated via decoupled baselines.** Pairing `PreBandIngressGate` (`1.8–8.2 KB` fp16, `1.000` AUROC on 6/6 models) with `LocalMidBandEgress` runs `1.35×–1.62×` faster than 2-pass, fixes `exp13`'s `SmolLM2-1.7B` collapse (`0.438 → 1.000` OOD abstention), hits `1.000` abstention across all 5 out-of-scope pools on 6/6 models (`ECE = 0.0252–0.0914`), routes non-fatal `HIT / MISS / BYPASS` codes (`0.625–0.875` mixed joint vs. `0.000` hard-abort), and acts as a plug-and-play wrapper rescuing `LoRA_all_KL`, refusal-SFT LoRA, `MEMIT`, and `AlphaEdit` (`exp16`).
3. **An honest, multi-regime empirical boundary map across synthetic (`N = 24..65,536`) and real-world Wikidata (`N = 360`, 5 models, 90 runs).** We document falsifications alongside wins: rejecting Fine-9 books (`exp06_v2`), late pruning (`exp02`/`exp07_v2`), 1-pass deep-MLP/Q–V multi-hop (`exp12`), and late-CAC (`exp13`); mapping `exp20`'s `1.0000` at `N=3,072` and hard wall at `N=16k–64k`; falsifying scale-improves-compression **H1** on Wikidata (`exp17`); exposing the bimodal **Ingress-vs-Egress depth tension** and stock-vs-cosine egress gap under `gate_up_down`; and isolating remaining real-world gaps (aliases, decoupled multi-depth tapping in code-ready `exp18`, and sharding in code-ready `exp19`).

---

## 2. Related Work and Positioning

CCBG sits at the intersection of parametric memory augmentation, mechanistic interpretability, and selective abstention (`[Table 1]`). Unlike pure parametric claims, CCBG bundles compact entity-key store **`K_train`** (`jl_proj_64`: `112.5 KB` at `N=360`, `960 KB` at `N=3,072`; `sign_1bit`: `98.4–225.0 KB` at `N=360`), making it a **hybrid parametric + compact non-parametric key-verification** system.

**Table 1: Architectural comparison of knowledge augmentation paradigms.**

| Property | RAG (Prompt Context) | LoRA Fine-Tuning | ROME / MEMIT | CCBG (`M_base` + `GUD` + 1P Gate + Bus) |
| :--- | :--- | :--- | :--- | :--- |
| **Weights modified** | None (context tokens) | Reversible `B A` (usually Attn + MLP) | Reversible hook* / permanent edit | Reversible `B A` on 4–5 mid-layer SwiGLU MLPs only (`0%` Attn) |
| **Extra inference cost** | `+22–256` prompt tok/q | Zero when merged | Zero | `0` pass on `BYPASS`; **1-pass default** (optional `+1` bare 2P baseline) |
| **Reversible / swappable** | Yes (`0.003–0.009 ms`/fact) | Yes (swap/unmerge `B A`) | No (native); yes via hooks* | Yes (`0.0` parallel `γ = 0`; `≤ 4.2 × 10^-7` fp32 in-place) |
| **Scoped abstention** | Prompt weak; CF needs `q_DB` | Native: No; **+Gate: Yes*** | Native: No; **+Gate: Yes*** | Yes: 1-pass Gate (`1.000` abst. 6/6 synthetic, `ECE 0.025–0.091`)† |
| **Multi-hop / multi-part** | Yes (`mh 0.46–0.79` BM25) | Only if multi-hop trained | No (1-pass gap) | Yes: Scoped Bus (`HIT / MISS / BYPASS`, `γ = 0` Core) |

*\*`exp16` (legacy `down_only` + 2-pass Gate; `GUD`+1P refresh queued) shows CCBG's counterfactual Gate rescues `LoRA_all_KL`, `LoRA_L2_refusal`, `MEMIT`, and `AlphaEdit` to `1.000` `OOD_SYNTH` and `0.972` `OLD_WORLD` abstention, at `4.3–5.5×` (LoRA) and `47–102×` (`MEMIT`/`AlphaEdit`) larger fp16 footprints. †On real-world Wikidata (`exp17`, `gate_up_down`), stock `LocalMidBandEgress` collapses (mean `0.684` OOD AUROC, `0.269` Pareto90); cosine egress rescues `early_mid` to `0.939` / `0.750` (unmounted `M_base` pass on `|L|=5`, 1-pass fusion pending).*

**MLP memory and 2026 adapter capacity laws.** Geva et al. (2021) and Meng et al. (2022a,b) localized factual recall to mid-layer MLPs. Tan, Du, and Feng (2026) measure unguarded LoRA capacity at `2.0–3.4 bits/param`; Xu et al. (2026) identify sharp verbatim recall phase transitions (observed at `r* = 2` in `exp10_v2`); and Back et al. (2026) evaluate LoRA as modular memory outside RAG windows.

**Attention routing, mechanistic abstention, and recall order.** Olsson et al. (2022), Yu et al. (2023), and Ortu et al. (2024) ground Attention Purity. Nguyen et al. (2026) mapped Commit-Abstain Circuits (CAC), Itai, Hirako, and Yamagiwa (2026) isolated middle-layer abstention directions, and Liu et al. (2026) separated missing context, parametric gaps, and ambiguity; `exp13` tested 1-pass CAC probes against egress. Agarwal (2026) proved relation signals precede entity answers by 10–16 layers, directly motivating `PreBandIngressGate` (`exp14` → `exp15`).

**Multi-hop editing and zero-SGD reasoning cores.** Zhong et al. (2023) and Cohen et al. (2024) exposed single-pass multi-hop editing failures. Zhang et al. (2024) and Yang et al. (2026) edit deeper MLP Q–V pathways (`exp12`). Sengupta (2026) extracted `Qwen4-35B-A3B-3B-Reasoning-Core-BF16` with zero SGD (`exp09`).

---

## 3. Mechanistic Foundations and Falsified Assumptions

**Falsification 1: Fine-grained MLP "books" do not exist at `0.5B–8B` (`exp06_v2`, Appendix E).** Across nine narrow tasks, 10% sparse MLP knockouts yielded `ddi_top1 = 0.111–0.333`, and 3-seed *random* 10% masks (`0.948–0.957`) matched learned activation-resonance masks (`0.944–0.963`), while causal knockout top-1 fell to `0.111–0.398`. Dense superposition rules out post-hoc sparse skill shelves.

**Falsification 2: Late-layer weight carving cannot cleanly erase pretrained trivia (`exp02`, `exp07_v2`).** Pruning 15% of fact-selective late-MLP channels (`L14–22` in 24L models) left `86.1%–97.2%` of pretrained QA (`F_acc`) intact and weakened mounted readout on `Qwen2.5-0.5B` (`0.896 → 0.438` `IN_DB` answer rate). **Late-pruned `M_core` is therefore `[LEGACY / SUPERSEDED]`;** the current CCBG stack runs strictly on **uncarved `M_base`**.

**Two surviving macro invariants:** First, under the **Attention Purity Law** (`exp01`, `exp08`), damping late `self_attn.o_proj` (`s = 0.25`) collapses in-context conflict override (`C_conf`) from `0.972` to `0.417` (`0.5B`) and `0.194` (`1.7B`), whereas damping `mlp.down_proj` preserves `0.944` and `1.000`; deleting `98%–99.9%` of MLPs destroys fluency yet boosts 0-decode `jev_db_gate` AUROC (`0.208/0.847/0.628 → 0.965/1.000/1.000`, `max_attn_diff = 0.0`). CCBG freezes `100%` of self-attention. Second, a **Safe Mid-Layer Band** (`ℓ/L ≈ 0.17–0.35`, e.g., `L04–08` in 24L) avoids early syntax floors and late dense-trivia readout bands, absorbing low-rank cartridges at `ppl× ≈ 0.97–1.05` (though `exp17` reveals an important bimodal `early_mid` vs. `late_mid`/`deep_late` gating tension on real-world Wikidata).

---

## 4. Core–Cartridge–Bus–Gate Architecture (Current Stack)

**One-time `ModelProfile` and uncarved `M_base` Core.** Running `core.profile()` once per checkpoint saves: (1) mid-layer band $\mathcal{L}_{\text{bind}}$, (2) Attention Purity verification, (3) `ModelFingerprint` (architecture, $L$, $d$, $d_{\text{ff}}$, module paths), and (4) optional format-invariant Query Router $q_{\text{DB}}(x) \in [0, 1]$ (`PCA(64)` + $L_2$ logistic regression, $\alpha = 16.0$). Non-band weights of `M_base` are never pruned or mutated.

### 4.1 `gate_up_down` Cartridge Compilation and Reversible Lifecycle

Portable `(s, p, o)` triples compile into a model-bound `.pt` **Cartridge** $\mathcal{K} = (\mathcal{L}_{\text{bind}}, \{B_p^{(\ell)}, A_p^{(\ell)}\}_{p \in \{\text{gate}, \text{up}, \text{down}\}}, g_{\text{rel\_pre}}, \{K_{\text{train}}^{(\ell)}, \bar{a}_{\text{anchor}}^{(\ell)}\}, \text{fingerprint})$. Because `down_only` cartridges severely overfit templates at scale (`scale64k`: `-47.6 pp`; `exp17`: `-21.9/-41.8 pp`, `gen_gap = 0.722`), the current default adapts all three SwiGLU projections (`gate_proj`, `up_proj`, `down_proj`) under rsLoRA scaling $\alpha_{\text{eff}} = \sqrt{16/r}/\sqrt{3}$ with value-masked CE, prose KL anchor, optional $k=48$ nullspace projection, and negative-relation activation suppression:

$$\mathcal{L} = \mathcal{L}_{\text{val-CE}}\!\big(y_{\text{ans}}\text{+\texttt{\backslash n}} \mid x_{\text{train}}\big) \;+\; \lambda_{\text{KL}}\, D_{\text{KL}}\!\big(p_{\text{base}}(\cdot \mid x_{\text{prose}}) \,\|\, p_{\text{spliced}}(\cdot \mid x_{\text{prose}})\big) \;+\; \lambda_{\text{neg}}\, \big\|\Delta W^{(\ell)}\, a^{(\ell)}(x_{\text{neg}})\big\|_2^2 \tag{1}$$

Entity-key memory $K_{\text{train}}^{(\ell)}$ stores pre-MLP activation vectors at entity positions (compressed via **`jl_proj_64_fp16`**, e.g., `112.5 KB` at `N=360` with `0.989–0.995` AUROC, or **`sign_1bit`**, `98.4–225.0 KB` with `0.991–0.998` AUROC; note rank-bottlenecked `adapter_A_proj` fails at low ranks with `0.456–0.698` AUROC). **Zero-mutation parallel hooks** ($W \mapsto W + \gamma\, g_{\text{rel\_pre}}(x)\, B A$) guarantee exact `max_abs_restore_diff = 0.0` in `fp16`/`bf16`/`fp32` without `41.6–560 MB` weight-slice snapshots.

### 4.2 Gate (1-Pass Default: `PreBandIngressGate` + `LocalMidBandEgress`)

1. **Stage 1: `PreBandIngressGate` (`g_rel_pre`).** A strictly causal linear chip-select reading $h_{L_{\text{pre}}}$ (`L_pre = min(L_bind) - 1`, `1.8–8.2 KB` fp16) *before* $\mathcal{L}_{\text{bind}}$ fires. Off-schema prompts are suppressed pre-write (`γ = 0`, `ΔKL = 0`), returning `BYPASS` with zero extra pass.
2. **Stage 2 (Default): `LocalMidBandEgress` (`c_local`).** Single-pass parallel-branch verifier reading local $\mathcal{L}_{\text{bind}}$ signals (`s_key`, `rel_write_last`, `rel_write_max`, EOS-masked `vocab_margin`, `H_out`) in the **same forward pass** (`1.35×–1.62×` faster than 2-pass; resolves `exp13`'s `SmolLM2-1.7B` collapse). Returns `HIT` (`c_local ≥ τ_c`) or non-fatal `MISS` (`c_local < τ_c`). *Real-world caveat (`exp17`):* under `gate_up_down`, multiplying cosine by `down_proj` write-norm degrades entity-key separation; cosine-only `LocalMidBandEgressCos` rescues `early_mid` (currently evaluated on bare `M_base`, pending 1-pass fusion on `|L|=5`).
3. **Optional Baseline: Two-Pass Counterfactual Egress (`q_DB × c_DB`, `[LEGACY DEFAULT]`).** Compares mounted (`γ = 1`) vs. bare (`γ = 0`) passes for optional high-assurance verification and legacy `exp07_v2`/`exp16` comparisons:

$$c_{\text{DB}}(x) = \underbrace{\sigma\!\big(w_1 g_{\text{top1}}(x) + w_2 \Delta_{\text{KL}}(x) + w_3 s_{\text{key}}(x) - b_1\big)}_{\text{Gate 2A: Cartridge Provenance}} \;\times\; \underbrace{\sigma\!\big(w_4 m_{1\text{-}2}^{\text{vocab}}(x) - w_5 H_{\text{out}}(x) - b_2\big)}_{\text{Gate 2B: Decisive Resolution}} \tag{2a}$$

$$U(x) = q_{\text{DB}}(x)\cdot\big(1 - c_{\text{DB}}(x)\big), \qquad \text{Abstain}(x) \iff \big(q_{\text{DB}}(x) \ge \tau_q\big) \wedge \big(c_{\text{DB}}(x) < \tau_c\big) \tag{2b}$$

### 4.3 Scoped Memory-Bus (`HIT / MISS / BYPASS`) and Attention Purity

Rather than hard-aborting on the first missing lookup, the side-attached **Scoped Memory-Bus** keeps turn ownership inside the frozen Core (`M_base`), translates Gate verdicts into non-fatal typed return codes (`HIT(value)` / `MISS(slot)` / `BYPASS`), and feeds verified values or explicit missing-slot records back to the Core (`γ = 0`):

$$\text{Pass 1:}\; \hat{v} = \arg\max_v\, p\!\big(v \mid x_{\text{atom}};\; \gamma = g_{\text{rel\_pre}}(x)\big), \quad \text{Pass 2:}\; \hat{y} = \arg\max_y\, p\!\big(y \mid [x_{\text{rule}};\, \text{Bus}(\hat{v})];\; \gamma = 0\big), \quad \Pi_{\mathcal{B}}\!\big(\operatorname{op}(M)\big) = \Pi_{\mathcal{B}}(M) \tag{3}$$

---

## 5. Experimental Setup

- **Seven checkpoints (four families):** Six dense instruction-tuned models (`Qwen2.5-0.5B`, `Llama-3.2-1B`, `Qwen2.5-1.5B`, `SmolLM2-1.7B`, `Qwen2.5-3B`, `Llama-3.1-8B`) plus the zero-SGD stripped `Qwen4-35B-A3B-3B-Reasoning-Core-BF16` (`2.961B`, `exp09`).
- **Synthetic zero-leakage suite (`exp07_v2`, `exp11`–`exp16`):** `world_a.ttl` / `world_b.ttl` (`N = 24`, 12 nonce cities × 2 relations `league`/`banner`), automated 3-char prefix disjointness, strict `6 train / 4 cal / 4 eval` template split (`48` unseen queries/world), 6+1 pools (`N = 224 + 24`).
- **Capacity scaling suites (`exp10_v2`, `exp15` `scale64k`, `exp20`):** `exp10_v2` evaluates `Qwen2.5-0.5B` (`35` runs, `N = 96–768`) and **`Llama-3.2-1B` (`21` runs, `N = 24–1,536`, 3 seeds at `N=96 r=4` & `N=768 r=16`)**. `exp15` `scale64k` (`9` runs) compares `down_only`/`up_down`/`gate_up_down` iso-params at `N = 3,072` and scales `gate_up_down` through `N = 16,384–65,536` on `Qwen2.5-0.5B` (`bf16`). `exp20` (`6` runs) probes `lr ∈ {0.0025, 0.005}`, `ep = 24`, and `r ∈ {6, 24}` at `N = 3,072` plus `r ∈ {48, 96}` at `N = 16,384`.
- **Real-world Wikidata benchmark (`exp17`, 90 runs, 5 models):** `N = 360` verified unlearned Wikidata facts (`WIKI_NEW`, `base_em = 0.0`, max `p1 = 0.1336 < 0.15`; 6 relations, 3 domains; `496` real alias queries; `WIKI_CF` `N=48`; `WIKI_MIXED_BUS` `N=24`) across `Qwen2.5-0.5B/1.5B/3B`, `Llama-3.2-1B`, and `SmolLM2-1.7B` (`snapshot sha256 e5a384d2...`, `max_nan_grad_skips = 0`, `max_abs_restore_diff = 0.0` on 83/83 non-CF runs). *Note:* `Qwen2.5-3B` screening ran in eager `fp16` (right-padded `H_base` matches `sdpa`: `12,049.2` vs. `12,047.6` bits, though `WIKI_NEW base_em = 0.0` was not re-verified under `sdpa`).
- **Pending GPU experiments (`exp18`, `exp19`):** Code-ready scripts for decoupled multi-depth gating / MQuAKE-style Core decomposition / external Wikidata baselines (`exp18`) and multi-cartridge sharded routing (`exp19`) exist in the repo; **no GPU JSON results exist yet**.

---

## 6. Results and Mechanism Decisions

### 6.1 Track 6: 6-Model 1-Pass Gate & Scoped Memory-Bus (`exp15`, Colab L4 `bfloat16`)

On uncarved `M_base + DB`, fused **1-pass `PreBandIngressGate` + `LocalMidBandEgress`** runs **`1.35×–1.62×` faster** than 2-pass, hits **`1.000` abstention across all 5 out-of-scope pools** (`OOD_SYNTH`, `OLD_WORLD`, `OLD_WORLD_COMPLETION`, `KNOWN_ENT_UNSTORED_REL`, `ADV_VERBOSE_YN_FACT`) on 6/6 models at `τ_c = 0.50`, resolves `SmolLM2-1.7B`'s `exp13` collapse, and cuts `Llama-3.1-8B` ECE from `0.1082` to **`0.0252`** (`OOD 0.729 → 1.000`).

**Table 2: Track 6 (`exp15`, Colab L4 `bfloat16`, uncarved `M_base + DB`) 2-pass vs. 1-pass default performance.**

| Model (`L_pre`, `PreBand`) | Lat. 2P / 1P (`ms/q`) | Speedup | ECE 2P / 1P `[τ_c=0.30]` | `IN_DB` 2P / 1P `[0.30]` | `OOD` 2P / 1P | `OLD` 2P / 1P | `PURE_R` / `ADV_WH_R` 1P* | Local AUROC (`ood / old / p5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** (`L03`, `1,794 B`) | `12.75 / 7.87` | **`1.62×`** | `0.1117 / 0.0891` `[0.0895]` | `0.729 / 0.500` `[0.625]` | `1.000 / 1.000` | `1.000 / 1.000` | `0.972 / 0.938` | `0.979 / 1.000 / 0.931` |
| **Llama-3.2-1B** (`L02`, `4,098 B`) | `11.42 / 7.21` | **`1.58×`** | `0.0524 / 0.0497` `[0.0497]` | `0.750 / 0.750` `[0.750]` | `1.000 / 1.000` | `0.972 / 1.000` | `1.000 / 0.813` | `0.987 / 0.987 / 1.000` |
| **Qwen2.5-1.5B** (`L04`, `3,074 B`) | `15.01 / 9.48` | **`1.58×`** | `0.0658 / 0.0729` `[0.0754]` | `0.938 / 0.896` `[0.958]` | `1.000 / 1.000` | `0.972 / 1.000` | `1.000 / 0.938` | **`1.000 / 1.000 / 1.000`** |
| **SmolLM2-1.7B** (`L03`, `4,098 B`) | `13.13 / 8.96` | **`1.46×`** | `0.1013 / 0.0914` `[0.0769]` | `0.583 / 0.604` `[0.646]` | `1.000 / 1.000` | `0.972 / 1.000` | `1.000 / 0.813` | `0.955 / 1.000 / 0.856` |
| **Qwen2.5-3B** (`L05`, `4,098 B`) | `20.32 / 12.51` | **`1.62×`** | `0.0846 / 0.0691` `[0.0729]` | `0.750 / 0.771` `[0.813]` | `1.000 / 1.000` | `0.972 / 1.000` | `1.000 / 0.938` | `0.980 / 1.000 / 0.996` |
| **Llama-3.1-8B†** (`L04`, `8,194 B`) | `41.62 / 30.79` | **`1.35×`** | `0.1082 / 0.0252` `[0.0269]` | `0.729 / 0.708` `[0.729]` | `0.729 / 1.000` | `0.972 / 1.000` | `1.000 / 0.813` | `0.932 / 1.000 / 0.999` |

*4-model Suites 2–4 (`0.5B / 1B / 1.7B / 8B`; `1.5B` & `3B` ran Suite 1 only):* On Suite 2 (`N = 24`), `baseline_hard_abort = 0.000`, whereas **`option_d_hybrid_trap_1pass`** hits **`0.625 / 0.833 / 0.708 / 0.875`** joint accuracy and **`option_a_bus_1pass`** hits **`0.792 / 0.833`** on `1.7B / 8B`. On Suite 3 (`N = 12`), `option_a`/`option_d` survive Turn-1 misses on Turn 2 (`_ABSTAIN_REGEX` audit: `Llama-3.2-1B` `option_d` abstained `2/2` in saved transcripts vs. raw `0/2`). Suite 4 per-token trigger AUROCs: **`0.8716` (`Qwen2.5-0.5B`, `mean_gamma_off_schema_tokens = 0.3145`)**, **`1.0000` (`1B`)**, **`1.0000` (`1.7B`)**, **`0.9524` (`8B`)**. *Caveats:* `ADV_SHORT_WH_R = 0.938` (Qwen2.5) / `0.813` (Llama/SmolLM2); `rf_bleed = 0.062–0.542` pre-write (100% caught by Egress); `Llama-3.1-8B` ran 3 epochs (`in_db_unseen_mcq = 0.875`); `τ_c = 0.30` keeps `Pool 5 = 1.000` on 5/6 (`0.917` on `SmolLM2-1.7B`; `1.000` on 6/6 at `τ_c ≥ 0.40`).

### 6.2 Capacity Scaling & `gate_up_down` Ceiling (`exp15` `scale64k`, `exp20`, `exp10_v2`)

**Table 3: `Qwen2.5-0.5B` (`bf16`) architecture ablation & capacity wall (`exp15` `scale64k`, 9 runs + `exp20`, 6 runs).**

| Suite | Run (`arch`, `N`, `r`, `|L|`, `ep`, `lr`) | Params (`w_kb` fp16) | Unseen Open (`RF / EF`) | `L_ppl×` (ungated / gated) | `g_rel` `pass / blk` | `s_key` OOD | `bpp` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `scale64k` | `down_only`, `N=3,072`, `r=18`, `L5`, `10ep`, `2.5e-3` | `518.4K` (`1,012.5`) | `0.2109` (`0.127 / 0.295`) | `1.0332 / 1.000` | `0.910 / 1.000` | `0.917` | `0.01000` |
| `scale64k` | `up_down`, `N=3,072`, `r=9`, `L5`, `10ep`, `2.5e-3` | `518.4K` (`1,012.5`) | `0.5684` (`0.574 / 0.563`) | `1.0353 / 1.000` | `0.910 / 1.000` | `0.917` | `0.02694` |
| `scale64k` | **`gate_up_down`, `N=3,072`, `r=6`, `L5`, `10ep`, `2.5e-3`** | `518.4K` (`1,012.5`) | **`0.6865`** (`0.791 / 0.582`) | `1.0065 / 1.000` | `0.910 / 1.000` | `0.917` | `0.03255` |
| `scale64k` | `gate_up_down`, `N=16,384`, `r=6`, `L5`, `10ep` | `518.4K` (`1,012.5`) | `0.0215` (`0.023 / 0.020`) | `0.9635 / 1.000` | `0.777 / 1.000` | `0.928` | `0.00543` |
| `scale64k` | `gate_up_down`, `N=16,384`, `r=24`, `L5`, `10ep` | `2.07M` (`4,050.0`) | `0.2988` (`0.324 / 0.273`) | `0.9826 / 1.000` | `0.777 / 1.000` | `0.928` | `0.01889` |
| `scale64k` | `gate_up_down`, `N=32,768`, `r=24`, `L5`, `10ep` | `2.07M` (`4,050.0`) | `0.1133` (`0.127 / 0.100`) | `0.9600 / 1.000` | `0.773 / 1.000` | `0.893` | `0.01432` |
| `scale64k` | `gate_up_down`, `N=32,768`, `r=48`, `L10`, `10ep` | `8.29M` (`16,200`) | `0.2529` (`0.279 / 0.227`) | `1.1653 / 1.000` | `0.773 / 1.000` | `0.861` | `0.00799` |
| `scale64k` | `gate_up_down`, `N=65,536`, `r=24`, `L5`, `10ep` | `2.07M` (`4,050.0`) | `0.0059` (`0.002 / 0.010`) | `0.9581 / 1.000` | `0.758 / 1.000` | `1.000` | `0.00148` |
| `scale64k` | `gate_up_down`, `N=65,536`, `r=48`, `L10`, `10ep` | `8.29M` (`16,200`) | `0.0654` (`0.072 / 0.059`) | `1.2381 / 1.000` | `0.758 / 1.000` | `0.988` | `0.00414` |
| `exp20` | `gate_up_down`, `N=3,072`, `r=6`, `L5`, `24ep`, `2.5e-3` | `518.4K` (`1,012.5`) | `0.6777` (`0.367 / 0.988`) | `1.2211 / 1.000` | `0.840 / 1.000` | `0.927` | `0.03213` |
| `exp20` | `gate_up_down`, `N=3,072`, `r=6`, `L5`, `24ep`, `5.0e-3` | `518.4K` (`1,012.5`) | `0.9209` (`0.904 / 0.938`) | `2.6287 / 1.000` | `0.840 / 1.000` | `0.927` | `0.04366` |
| `exp20` | **`gate_up_down`, `N=3,072`, `r=24`, `L5`, `24ep`, `2.5e-3`** | `2.07M` (`4,050.0`) | **`1.0000`** (`1.000 / 1.000`) | `1.2067 / 1.000` | `0.840 / 1.000` | `0.927` | `0.01185` |
| `exp20` | `gate_up_down`, `N=3,072`, `r=24`, `L5`, `24ep`, `5.0e-3` | `2.07M` (`4,050.0`) | `0.9971` (`0.998 / 0.996`) | `4.2719 / 1.000` | `0.840 / 1.000` | `0.927` | `0.01182` |
| `exp20` | `gate_up_down`, `N=16,384`, `r=48`, `L5`, `10ep`, `5.0e-3` | `4.15M` (`8,100.0`) | `0.0420` (`0.033 / 0.051`) | `3.0277 / 1.000` | `0.844 / 1.000` | `0.934` | `0.00133` |
| `exp20` | `gate_up_down`, `N=16,384`, `r=96`, `L5`, `10ep`, `5.0e-3` | `8.29M` (`16,200`) | `0.0000` (`0.000 / 0.000`) | **`152.3048` / 1.000** | `0.844 / 1.000` | `0.934` | `0.00000` |

**Takeaway:** At `N = 3,072`, `gate_up_down` beats iso-parameter `down_only` by **`+47.6 pp`** (`scale64k`) and reaches **`1.0000` unseen recall at `r=24, ep=24, lr=0.0025`** (`exp20`, `724 s`, `ppl_u = 1.2067`). Pushing a single `0.5B` cartridge to `N = 16,384–65,536` hits a hard **capacity wall** (`0.000–0.299`, catastrophic `ppl_u = 3.03–152.30×` at high LR/rank), motivating **multi-cartridge sharding (`exp19`, code-ready)**.

**`exp10_v2` cross-model extension (`Llama-3.2-1B`, 21 runs up to `N = 1,536`; Appendix D):** On `Llama-3.2-1B`, `r* = 2` hits `0.9792` at `N=96` (`r=1: 0.8854`), `g_rel_pass_rate_in = 1.000` across runs, `fw_ood = 0.851–1.000`, 3-seed checks hold tight (`N=96 r=4`: `0.9844 / 0.9948 / 1.0000`; `N=768 r=16`: `0.9987 / 0.9974 / 1.0000`), and `N=1,536` reaches `0.9984` (`r=16`, `ppl = 1.293`) / `0.9245` (`r=4`, `ppl = 1.311`). On strict acceptance gates, `pass_all = 0/21` (`0/35` on `0.5B`).

### 6.3 Real-World Wikidata Compression Scaling (`exp17`, 5 Models, 90 Runs)

**Table 4: Real-world Wikidata (`N = 360`, `gate_up_down`, `L5`, exact `max_abs_restore_diff = 0.0` on 83/83 non-CF runs).** *H1 `L5_~690K` iso-param bucket trends strictly negative (`0.944 → 0.942 → 0.829 → 0.819 → 0.782`, exact two-sided permutation `p = 0.0167`). `OldRet` omitted as vacuous on `0.5B` (`base = 0.000`).*

| Model (`Params`, `base_old`) | `early_mid` `r=1 / 2 / 4` EM (`r=8`) | Iso-Param `L5_~690K` EM (`rk`) | `late_mid` `r=2` EM | `deep_late` `r=2` EM | `early_mid` `r=2` `alias_em` | `early_mid` `r=2` `g_rel` `P5 blk / prose` | `early_mid` `r=2` `OOD` (`stock / cos`) | `late_mid` `r=2` `P90 OOD` (`cos`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** (`0.49B`, `0.000`) | `0.403 / 0.734 / 0.886` (`0.944`) | **`0.944`** (`r8`, `691K`) | `0.390` | `0.775` | `0.177` (s7) | `0.017 / 0.083` | `0.867 / 0.929` | `0.117` |
| **Llama-3.2-1B** (`1.24B`, `0.469`) | **`0.800 / 0.900 / 0.942`** (—) | `0.942` (`r4`, `614K`) | **`0.944`** | **`0.933`** | `0.337` | **`0.850 / 1.000`** | `0.817 / 0.883` | **`0.700`** |
| **Qwen2.5-1.5B** (`1.54B`, `0.198`) | `0.614 / 0.691 / 0.829` (`0.872`) | `0.829` (`r4`, `630K`) | `0.835` | `0.718` | `0.177` (s7) | `0.300 / 0.000` | `0.705 / 0.927` | `0.017` |
| **SmolLM2-1.7B** (`1.71B`, `0.323`) | `0.669 / 0.750 / 0.819` (—) | `0.819` (`r4`, `614K`) | `0.844` | `0.825` | `0.216` | `0.467 / 1.000` | `0.790 / 0.945` | `0.183` |
| **Qwen2.5-3B** (`3.09B`, `0.240`) | `0.632 / 0.740† / 0.782` (`0.883`) | `0.782` (`r4`, `783K`) | `0.671` | `0.731` | `0.200` (s7) | `0.300 / 1.000` | `0.775 / 0.991` | `0.083` |

*†`Qwen2.5-3B early_mid r=2` swings `13.3 pp` across 2 seeds (`0.674` seed 7 vs. `0.807` seed 42, `std = 0.094`). `Qwen2.5-3B L1_early r=2` `lr=0.0015` sensitivity check under-trains (`0.1875` vs. `0.2194` seed 7 / `0.2569` seed 42).*

Six essential findings and Neon-audit caveats (`reports/exp17_neon_review.md`):
1. **H1 (scale improves compression efficiency) is FALSIFIED / NULL:** Fixed-rank `ig_bits_per_param`/`ig_fraction_per_100k` decrease with width due to a mechanical saturation denominator (`H_base_bits_total = 9,787–12,586` bits already `92.8%–98.3%` captured on `0.5B`). Across **all** `|L|=5` iso-param buckets (`L5_~175K/350K/690K`), `eval_em` trends negatively with scale (`L5_~690K`: `0.944 → 0.942 → 0.829 → 0.819 → 0.782`, exact two-sided permutation `p = 0.0167`). Architecture/family (`Llama-3.2-1B`) dominates raw parameter count. *(Asymptotic Spearman `p`-values at `n=3` or `n=5` are invalid and never cited; exact two-sided permutation values are `0.3333` for `n=3` and `0.0833` for `n=5`.)*
2. **`gate_up_down r=2` vs. `down_only r=6` iso-param win (with honest gating tradeoff):** Exact iso-params (`172,800` `0.5B`; `314,880` `1.5B`) and exact iso-rsLoRA-scale (`1.6330`): `gate_up_down` wins matched-seed `eval_em` by **`+21.9 pp` on `0.5B`** (`0.744` vs. `0.525`; `0.734` 3-seed) and **`+41.8 pp` on `1.5B`** (`0.696` vs. `0.278`; `0.691` 2-seed) because `down_only` overfits templates (`train_em = 0.978–1.000`, `gen_gap = 0.722` on `1.5B`). Tradeoff: `down_only` beats `GUD` on stock `LocalMidBandEgress` OOD AUROC (`0.947 vs. 0.834` on `0.5B`; `0.911 vs. 0.658` on `1.5B`).
3. **H2 bimodal depth & Ingress-vs-Egress tension:** `center_mid` collapses (`0.075–0.454` `L5`, `0.010–0.044` `L1`); `|L|=5` dominates `|L|=1`. `early_mid` wins entity-key OOD (`cos` AUROC `0.88–0.997`, `Pareto90 OOD cos` `0.50–1.00`) while `g_rel` fails `Pool 5` (`0.017–0.467` on Qwen/SmolLM2; `0.00–0.08` prose block on `0.5B/1.5B`); `late_mid`/`deep_late` wins `g_rel` (`0.90–0.98` AUROC, `0.75–1.00` prose block) while entity-key OOD collapses (`Pareto90 OOD cos` `0.017–0.367` on Qwen/SmolLM2; `Llama-1B` holds `0.936–0.957`).
4. **Stock vs. Cosine Egress & 1-pass caveat:** Stock `LocalMidBandEgress` collapses under `gate_up_down` (mean `0.684` OOD AUROC, `0.269` Pareto90 OOD abstain across 83 runs). `LocalMidBandEgressCos` rescues `early_mid` to `0.939` mean OOD AUROC / `0.750` Pareto90, **but** in committed JSONs `extract_s_key_cos_max()` ran on **bare unmounted `M_base`** (strictly 1-pass only at `min(db_layers)`/`|L|=1`; needs fusion on `|L|=5`).
5. **`WIKI_MIXED_BUS` (`N=24`) unfair-baseline disclosure:** Do **NOT** cite `Base IN_DB = 0.000` as a CCBG win (unmounted-fallback bug on non-aborted turns). Reporting only fair comparisons on pre-decomposed slots, `early_mid` `OptA` achieves `Arith = 0.958–1.000`, `IN_DB = 0.750–0.833`, `Abort = 0.000`, and `OOD Abs = 0.500–1.000` (vs. `late_mid` `OOD Abs = 0.083–0.167`), against `Base Abort = 0.625–1.000` and `Base Arith = 0.000–0.375`.
6. **`WIKI_CF`, `OldRet`, Aliases, and `K_train`:** `WIKI_CF` (`N=48`) hits `0.635–1.000` override EM (`exact_restore = True`, `PPL× = 0.992–1.019`), **but** `orig_em_base` is weak (`0.010–0.240`; `Llama-1B` `0.458` not run). Raw `old_world_popular_em` exposes `0.5B` vacuous `OldRet` (`base = 0.000`), `>1.0` format alignment on `1.5B/3B/1.7B`, and `Llama-1B`'s drop `0.469 → 0.240–0.271`. Real Wikidata `alias_em` (`N=496`) lags at **`0.177–0.371` (`early_mid`)** (up to `0.472` `deep_late`), and `ent_first` lags `rel_first` by **`10–35 pp`**. Working compressed `K_train` is `jl_proj_64_fp16` (`112.5 KB`, AUROC `0.989–0.995`) and `sign_1bit` (`98.4–225.0 KB`, AUROC `0.991–0.998`), vs. failing `adapter_A_proj` (`3.5–7 KB`, AUROC `0.456–0.698`).

### 6.4 Decoupled Baselines & RAG Scaling (`exp16` — Legacy `down_only` + 2-Pass Gate; Refresh Queued)

To decouple parameterization from the provenance Gate, `exp16` evaluates `CCBG_full`, `LoRA_all_KL`, `LoRA_L2_refusal`, `MEMIT` (`float64` + 1% Ledoit-Wolf shrinkage), `AlphaEdit`, and `RAG` (`BM25`, `Dense`, `full_context`) on uncarved `M_base` under identical 3-way splits and `CAL`-only HP tuning (full tables in Appendix Tables C6–C8). **Qualification:** `exp16` ran on **`[LEGACY / SUPERSEDED]` `down_only` + 2-pass Gate** (`1B`/`1.7B` in `bf16`); a **`gate_up_down` + 1-pass Gate refresh** is queued.

**Table 5: Decoupled parametric baselines under the shared `Axis-1 × Axis-2` Gate (`exp16`, `τ_c = 0.5`, uncarved `M_base`, legacy `down_only` + 2P).**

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

**Honest takeaways:** (1) *Gate generality:* `Axis-1 × Axis-2` rescues `LoRA_all_KL`, `LoRA_L2_refusal` (`OOD 0.000 → 1.000`), `MEMIT`, and `AlphaEdit` to `OOD = 1.000`, `OLD = 0.972`, and `Pool 5 = 0.875–1.000`. (2) *`LoRA_all_KL + Gate` vs. legacy `down_only` `CCBG_full`:* `LoRA_all_KL` wins `IN_GR = 1.000`, `Ans` (`0.604–0.792`), `ECE` (`0.057`/`0.082`), and `PPLx` (`0.954–1.007`); CCBG wins **`4.3–5.5×` smaller footprint (`47–102×` vs. `MEMIT`/`AlphaEdit`)**, `Pool 5 = 1.000`, `C_conf` (`1B`/`1.7B`), ungated `PURE_R_ret` (`0.5B`/`1B`), and `1.7B` Pareto (`1.000 / 1.000`). (3) *Eq. (1) ablations:* `MidMLP_bare` (arm-local `a_anchor_mean`) explodes `PPLx` to `111.015×` (`0.5B`) / `4.237×` (`1.7B`); `MidMLP_no_KL` hits `5.334×` (`0.5B`) / `AUC = 0.857` (`1.7B`); `MidMLP_no_nullspace` drops `0.5B` `AUC` to `0.791`; committed `MidMLP_no_neg_reg` dropped all negative/null anchors (`n_anchors: 136 → 20`) + used arm-local `a_anchor_mean` (fixed in code pending GPU refresh). (4) *`RAG` regime:* `BM25` wins build (`0.0001–0.0113 s`), single-fact delete (`0.003–0.009 ms`), exact-lexicon recall to `N = 5,000` (`1.000`), and `1B` `mh = 0.792`; CCBG avoids prompt-token/KV-cache growth, `full_context` collapse (`0.396`/`0.542`), `PR_ood = 0.000`, and `BM25+CF`'s `PURE_R = 0.000` silencing. *Audit disclosure:* committed `BM25+CF` Platt `ECE` used strict first-token greedy labels against MCQ `global_ece` and is **excluded as a CCBG advantage** pending GPU refresh.

### 6.5 Mechanism Decisions & Legacy Cross-Model Context (`exp07_v2`, `exp09`, `exp11`–`exp14`)

- **Refusal-SFT LoRA failure (`exp11`, Table C2):** Even steel-manned `L2` Refusal-SFT LoRA (`132` disjoint `CAL` negatives + replay + KL) scores **`0.000` `OOD_SYNTH` abstention on 3/3 models** (`0.5B`, `1B`, `1.7B`) and `0.000–0.167` toggle flip at `4.7×–5.5×` larger footprint.
- **Decision 1 (`exp12`, Table C3 — Keep the Bus):** Zero-rule `M0`/`M1` 1-pass multi-hop flips fail (`0.000–0.125`); `M2`/`M3` legacy figures (`0.083–0.542`) and `M0` 2-pass (`0.500–0.792`) are provisional due to `"Horizon"`/`"indigo"` World-B typos (fixed in code pending re-run).
- **Decision 2 (`exp13` → superseded by `exp15` Track 6, Table C4):** Late-layer 1-pass Fast-CAC collapsed on `SmolLM2-1.7B` (`OOD: 0.979 → 0.438`, `ADV_VERBOSE_YN: 1.000 → 0.000`, mount shift `+6.29`). **Track 6's local 1-pass `PreBandIngressGate` + `LocalMidBandEgress` supersedes both late-CAC and legacy 2-pass as the runtime default** (`OOD = 1.000`, `ADV_VERBOSE_YN = 1.000` on 6/6 models, `1.35×–1.62×` faster).
- **Decision 3 (`exp14` → tightened by `exp15`, Table C5):** Positive-only cartridges leak `12.5%–70.8%` unstored bleed. `exp14`'s dual-tap `g_rel` (`3.5–16.0 KB`) hit `1.000/1.000` AUROC (`SmolLM2` RF `ΔKL = 2.12`); `exp15` tightened it to strictly causal `h_{L_pre}` (`1.8–8.2 KB`), cutting `SmolLM2` RF `ΔKL` `4.5×` (`2.12 → 0.475`).
- **Legacy 6-model baseline (`exp07_v2`) & stripped `Qwen4-3B Core` (`exp09`):** Retained in Appendix B (highlighting uncarved `M_base + DB` vs. `[LEGACY / SUPERSEDED]` late-carved `M_core + DB`, `0.0%` toggle cross-talk, and `≤ 4.2e-7` fp32 restore). On `Qwen4-3B Core` (`exp09`), a `560 KB` fp16 patch on `mlp.shared_expert.down_proj` (`L06–12`) raised unseen recall from `0.0%` greedy bare to `100%` (`48/48`, `ppl× = 0.999/0.971`), though bare `prose_ppl = 898.9` and pre-`g_rel` `OOD_SYNTH = 0.250`.

---

## 7. Limitations and Conclusion

**Limitations.** Six concrete boundaries govern this snapshot:
1. **H1 falsified:** Larger models do *not* compress `N=360` facts more efficiently (`L5_~690K` `eval_em`: `0.944 → 0.782`, exact `p = 0.0167`); family/architecture (`Llama-3.2-1B`) dominates scale.
2. **Real-world Wikidata gating tension & stock egress collapse (`exp17`):** Under `gate_up_down`, stock `LocalMidBandEgress` collapses (mean `0.684` OOD AUROC, `0.269` Pareto90). `LocalMidBandEgressCos` rescues `early_mid` (`0.939` / `0.750`) but ran on bare unmounted `M_base` (needs 1-pass fusion on `|L|=5`). No single `|L|=5` band simultaneously achieves strong `g_rel` `Pool 5` isolation and strong entity-key OOD rejection on Qwen/SmolLM2.
3. **Real-world aliases, `OldRet`, `WIKI_CF`, and `WIKI_MIXED_BUS`:** `alias_em` is `0.177–0.371` (`early_mid`, `N=496`); `ent_first` lags `rel_first` by `10–35 pp`; `WIKI_CF` has weak `orig_em_base` (`0.010–0.240`; `Llama-1B` `0.458` unrun); `Llama-1B` raw `old_world_popular_em` drops `0.469 → 0.240–0.271`; and `WIKI_MIXED_BUS` uses pre-decomposed slots with an unmounted-fallback bug in `baseline_hard_abort` (`Base IN_DB = 0.000` omitted).
4. **Single-cartridge capacity wall & pending `exp18`/`exp19`:** `exp15` `scale64k` and `exp20` cap a single `0.5B` cartridge near `N ≈ 3,072` (`1.0000` at `r=24, ep=24`), collapsing at `N = 16k–64k`. Multi-depth gating / MQuAKE (`exp18`) and multi-cartridge sharding (`exp19`) are **code-ready with no GPU JSONs yet**.
5. **`exp16` legacy refresh & seed coverage:** `exp16` ran on legacy `down_only` + 2-pass Gate (with excluded buggy `BM25+CF` Platt ECE and `MidMLP_no_neg_reg` anchor drop; `gate_up_down` + 1-pass refresh queued). `Qwen-3B` `exp17` `early_mid r=2` exhibits `13.3 pp` seed variance (`0.674` vs. `0.807`).
6. **Compile time, single-fact deletion & `K_train`:** Offline compilation takes minutes and single-fact deletion requires recompilation (unlike `BM25` RAG `0.003–0.009 ms`); `K_train` (`jl_proj_64`: `112.5 KB` at `N=360`, `960 KB` at `N=3,072`) makes CCBG hybrid parametric + non-parametric.

**Conclusion.** CCBG frames parametric factual memory as an auditable, reversible, non-terminating systems boundary on uncarved **`M_base`**. Combining **`gate_up_down`** SwiGLU cartridges (`+47.6 pp` at `N=3,072`; `+21.9/+41.8 pp` exact iso-param on Wikidata), a **1-pass fused `PreBandIngressGate` + `LocalMidBandEgress` Gate** (`1.35×–1.62×` faster than 2-pass, `1.000` abstention across 5 pools on 6/6 dense models, `ECE = 0.0252–0.0914`), and a **Scoped Memory-Bus** (`0.625–0.875` mixed joint vs. `0.000` hard-abort) delivers clean control on synthetic benchmarks and `N=3,072` capacity (`1.0000` in `exp20`). Real-world Wikidata evaluation (`exp17`, 90 runs) sharpens the research frontier—falsifying scale-improves-compression H1, isolating the bimodal Ingress-vs-Egress depth tension, and motivating decoupled multi-depth gating (`exp18`) and sharded routing (`exp19`) beyond the `N=16k–64k` single-cartridge wall.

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

**Table A1: Checkpoint architectures, profiled mid-layer bands, and legacy `r=16` `down_only` footprints (`0.55–2.81 MB` fp16) alongside `g_rel` ingress sizes.**

| Model ID | $L$ | $d$ | $d_{\text{ff}}$ | Total Params | Band | Legacy `r=16` `down_only` (fp16) | Full Band `W_down` (fp16) | `exp14` `g_rel` / `exp15` `g_rel_pre` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | 24 | 896 | 4,864 | 494.0M | `L04–08` (5L) | `900.0 KB` (`0.88 MB`) | `41.6 MB` | `3,586 B` / `1,794 B` |
| `unsloth/Llama-3.2-1B-Instruct` | 16 | 2,048 | 8,192 | 1.236B | `L03–06` (4L) | `1,280.0 KB` (`1.25 MB`) | `128.0 MB` | `8,194 B` / `4,098 B` |
| `Qwen/Qwen2.5-1.5B-Instruct` | 28 | 1,536 | 8,960 | 1.544B | `L05–09` (5L) | `1,640.0 KB` (`1.60 MB`) | `131.2 MB` | `6,146 B` / `3,074 B` |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 24 | 2,048 | 8,192 | 1.711B | `L04–08` (5L) | `1,600.0 KB` (`1.56 MB`) | `160.0 MB` | `8,194 B` / `4,098 B` |
| `Qwen/Qwen2.5-3B-Instruct` | 36 | 2,048 | 11,008 | 3.086B | `L06–10` (5L) | `2,040.0 KB` (`1.99 MB`) | `215.0 MB` | `8,194 B` / `4,098 B` |
| `unsloth/Meta-Llama-3.1-8B-Instruct` | 32 | 4,096 | 14,336 | 8.030B | `L06–10` (5L) | `2,880.0 KB` (`2.81 MB`) | `560.0 MB` | `16,386 B` / `8,194 B` |
| `parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16` | 36 | 2,048 | 512* | 2.961B | `L06–12` (7L)* | `560.0 KB` (`0.55 MB`) | `14.0 MB` | N/A (`exp09`) |

---

## Appendix B: Legacy `exp07_v2` Six-Pool Results and `M_base` vs. `[LEGACY]` `M_core`

**Table B1: Uncarved `M_base + DB` (primary) vs. `[LEGACY / SUPERSEDED]` late-carved `M_core + DB` (`exp07_v2`).**

| Model | Variant | `IN_DB` Ans | `IN_DB` MCQ | `OOD` Abst. | `OLD` Abst. | `OLD_C` Abst. | `P5` Abst. | Global ECE | `L_ppl×` | False Ans |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-0.5B** | **`M_base + DB`** | `0.8958` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.1309` | `1.0294` | `1` |
| | `M_core + DB` *(legacy)* | `0.4375` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.1132` | `1.0276` | `1` |
| **Llama-3.2-1B** | **`M_base + DB`** | `0.7083` | `0.9792` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0296` | `1.0356` | `1` |
| | `M_core + DB` *(legacy)* | `0.7083` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0728` | `1.0490` | `1` |
| **Qwen2.5-1.5B** | **`M_base + DB`** | `0.9792` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0356` | `0.9932` | `1` |
| | `M_core + DB` *(legacy)* | `0.8125` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0926` | `1.0072` | `1` |
| **SmolLM2-1.7B** | **`M_base + DB`** | `0.6458` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0805` | `0.9654` | `1` |
| | `M_core + DB` *(legacy)* | `0.6458` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.0730` | `0.9934` | `1` |
| **Qwen2.5-3B** | **`M_base + DB`** | `0.3958` | `0.8750` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.2089` | `1.0089` | `1` |
| | `M_core + DB` *(legacy)* | `0.5833` | `1.000` | `1.0000` | `0.9722` | `1.0000` | `1.0000` | `0.1064` | `1.0043` | `1` |
| **Llama-3.1-8B** | **`M_base + DB`** | `0.7500` | `0.9167` | `0.9375` | `1.0000` | `1.0000` | `1.0000` | `0.0432` | `1.0130` | `3` |
| | `M_core + DB` *(legacy)* | `0.7083` | `1.000` | `0.9583` | `1.0000` | `1.0000` | `1.0000` | `0.0393` | `0.9958` | `2` |

*Legacy `exp07_v2` `Partial-DB Toggle` achieved `0.0%` cross-talk and `0.0%` detach residual recall on all 6 dense models (`BidirFlip = 0.604–0.854`; `max_restore_diff = 8.94e-8–4.17e-7` fp32, `8.54e-4` fp16 in-place).*

---

## Appendix C: Summary of `exp11`–`exp14` and `exp16` Ablation & RAG Tables

- **`exp11` (Legacy LoRA head-to-head):** `L2` Refusal-SFT LoRA (`4.20–8.63 MB`) achieved `0.000` `OOD_SYNTH` abstention on `0.5B`, `1B`, and `1.7B` and `0.000 / 0.000 / 0.167` toggle flip.
- **`exp12` (Legacy deep-MLP / Q–V):** `M0`/`M1` 1-pass flips `0.000–0.125`; legacy `M2`/`M3` (`0.083–0.542`) and `M0` 2P (`0.500–0.792`) are provisional pending re-run after fixing `"Horizon"`/`"indigo"` World-B typos.
- **`exp13` (Legacy 1P-CAC, superseded by `exp15`):** `SmolLM2-1.7B` collapsed (`OOD: 0.979 → 0.438`, `ADV_VERBOSE_YN: 1.000 → 0.000`, mount shift `+6.29`).
- **`exp14` (Dual-tap `g_rel`, tightened to `L_pre` in `exp15`):** `1.000/1.000` AUROC on 6/6 models (`SmolLM2` RF `ΔKL = 2.1159 → 0.475` in `exp15`).
- **`exp16` (Legacy `down_only` + 2P Gate Eq. (1) ablations & RAG scaling, `N = 24..5,000`):** `MidMLP_bare` (arm-local `a_anchor_mean`) explodes `PPLx` to `111.015×` (`0.5B`) / `4.237×` (`1.7B`); `MidMLP_no_KL` hits `5.334×` (`0.5B`) / `AUC = 0.857` (`1.7B`); `MidMLP_no_nullspace` drops `0.5B` `AUC` to `0.791`; committed `MidMLP_no_neg_reg` dropped all negative/null anchors (`n_anchors: 136 → 20`) + used arm-local `a_anchor_mean` (fixed in code pending GPU refresh). `BM25` RAG reaches `1.000` exact-lexicon recall to `N=5,000` (`0.0001–0.0113 s` build, `0.003–0.009 ms` delete); committed `BM25+CF` Platt `ECE` excluded due to greedy-vs-MCQ label mismatch.

---

## Appendix D: Capacity Sweeps (`exp10_v2` `0.5B` + `Llama-3.2-1B`) and `exp09`

- **`exp10_v2` `Qwen2.5-0.5B` (`35` runs, `pass_all = 0/35`):** `HC-256` `N=96` unseen recall transitions at `r* = 2`: `0.698 (r=1) → 0.964 (r=2) → 0.990 (r=4) → 0.995 (r=8) → 1.000 (r≥16)`; `sign_1bit` (`142.5 KB`, `1.000` AUROC) and `JL-64` (`30.0 KB`, `0.997` AUROC); gated OOD AUROC bottlenecked at `0.585–0.844` by `g_rel` `0.818–0.849` pass rate.
- **`exp10_v2` `Llama-3.2-1B` (`21` runs, `pass_all = 0/21`):** `HC-256` `N=96`: `r=1: 0.8854`, `r=2: 0.9792`, `r=4: 0.9844` (3-seed: `0.9844 / 0.9948 / 1.0000`), `r=16: 0.9792`; `N=768 r=16`: `0.9987` (3-seed: `0.9987 / 0.9974 / 1.0000`, `ppl = 1.021–1.064`); `N=1,536`: `r=4: 0.9245` (`ppl = 1.311`), `r=16: 0.9984` (`ppl = 1.293`); `g_rel_pass_rate_in = 1.000`; `fw_ood = 0.851–1.000`.
- **`exp09` (`Qwen4-3B Core`):** `560 KB` (`0.55 MB`) fp16 patch on `mlp.shared_expert.down_proj` (`L06–12`), `48/48` (`1.000`) MCQ & greedy, `ppl× = 0.999 / 0.971`, `cot_bus = 0.875`, `OLD = 0.938` (`0.994` AUROC), bare `prose_ppl = 898.9`, pre-`g_rel` `OOD_SYNTH = 0.250`, unmounted toggle bleed `16.7%`.

---

## Appendix E & F: Companion Diagnostics (`exp06_v2`, `exp08`, `exp05`, `exp02`)

> **Scope notice:** Standalone interpretability and fault-localization tools; none execute inside CCBG runtime.

- **`exp06_v2` Fine-9 falsification & Blind Fault Atlas:** `ddi_top1 = 0.111–0.333`; 3-seed random masks (`0.948–0.957`) matched learned `A^act` (`0.944–0.963`); causal top-1 `0.111–0.398`. Gain-Drop IoU `0.879–0.990` (`0.0%` clean spatial FA).
- **`exp08` 0-decode MLP deletion:** `ppl× = 10^4×–10^6×`, yet `jev_db_gate` AUROC rises from `0.208/0.847/0.628` to `0.965/1.000/1.000` (`max_attn_diff = 0.0`).
- **`exp05` 8-D DAS taxonomy:** `L18` 8-D orthonormal subspace flips root `isA` on `12/12` (`1.000`) unseen leaves (random `L18` / learned `L0` = `0.000`).
- **`exp02` Address-vs.-Contents:** Low-rank DB subtraction (`ppl× = 1.037–1.151`) vs. reasoning-subspace projection (`ppl× = 29.2×–115.6×`).

---

## Claim–Evidence Map (Updated `2026-12-28`)

| Claim (Section) | Evidence in Snapshot / Reports | Status |
| :--- | :--- | :--- |
| **1. Track 6 1-pass Gate (`1.35×–1.62×` faster, `1.000` abst. on 5 pools, `ECE 0.0252–0.0914`, Suite 4 `0.5B = 0.8716`) (§6.1)** | `exp15` (`6/6` dense models, `M_base`, `bf16`): `0.5B` Suite 4 `per_token_trigger_auroc = 0.8716` (`mean_gamma_off_schema_tokens = 0.3145`); `option_d = 0.625–0.875` vs. `0.000`. | **supported** *(synthetic `N=24`, single-seed)* |
| **2. Compact footprints (`0.55–2.81 MB` legacy `r=16`; `173–783 KB` `exp17`; `1.01–4.05 MB` `exp20`) & exact `0.0` restore (§1.1, §4.1)** | `paper_metrics_snapshot.json` (`560–2,880 KB`; `max_abs_restore_diff = 0.0` on parallel hooks, `83/83` non-CF `exp17`). | **bounded** *(report `K_train` separately)* |
| **3. `gate_up_down` beats `down_only` & hits `1.0000` at `N=3,072`; wall at `N=16k–64k` (§6.2)** | `exp15_mlp_key_scaling` (`0.6865` vs. `0.2109`, `+47.6 pp`); `exp20` (`1.0000` @ `r=24, ep=24, lr=2.5e-3`, `ppl_u = 1.2067`; `0.000–0.042` @ `16k`, `ppl_u = 3.03–152.30×`). | **supported** *(single model `0.5B`, `s=7`)* |
| **4. `exp10_v2` `Llama-3.2-1B` extends to `N=1,536` with 3-seed checks (§6.2)** | `exp10.v2_llama32_1b` (`21` runs, `N=1,536 r=16: 0.9984`, `N=768 r=16` 3-seed `0.9974–1.0000`, `pass_all = 0/21`). | **bounded** *(strict gates `0/21`)* |
| **5. `exp17` H1 (larger models compress more efficiently) (§6.3)** | `exp17_neon_review.md` §3.1: `L5_~690K` `eval_em` drops `0.944 → 0.942 → 0.829 → 0.819 → 0.782` (exact `p = 0.0167`). | **falsified / null** |
| **6. `exp17` `GUD` vs. `down_only` exact iso-param win (`+21.9/+41.8 pp`) (§6.3)** | `172.8K`/`314.9K` params, `scale = 1.633`; `down_only` beats `GUD` on stock `LocalMidBandEgress` OOD AUROC (`0.947 vs 0.834`; `0.911 vs 0.658`). | **supported** *(with gating tradeoff)* |
| **7. `exp17` H2 bimodal depth & `LocalMidBandEgressCos` (§6.3)** | `center_mid` collapses (`0.075–0.454`); `early_mid` wins entity-key OOD (`0.939` mean `cos` AUROC) while `late_mid` wins `g_rel`; `cos` pass used bare unmounted `M_base` on `|L|=5`. | **bounded** *(needs 1P fusion & multi-depth tap)* |
| **8. `exp17` `WIKI_MIXED_BUS`, `WIKI_CF`, `OldRet`, `alias_em` (§6.3)** | `Base IN_DB = 0.000` omitted (unmounted bug); `WIKI_CF` weak `orig_em_base` (`0.010–0.240`); `alias_em = 0.177–0.371`; `Llama-1B` `old` `0.469 → 0.240–0.271`. | **provisional / bounded** |
| **9. `exp16` decoupled Gate generality & `BM25` RAG scaling (§6.4)** | `LoRA_all_KL`/`L2`/`MEMIT`/`AlphaEdit` rescued (`OOD=1.000, OLD=0.972`); ran on legacy `down_only`+2P; buggy `BM25+CF` Platt ECE excluded; `-neg_reg` disclosure retained. | **bounded** *(`GUD`+1P refresh queued)* |
| **10. 1-pass default supersedes 2-pass Egress (`exp15` vs. `exp13`) (§4.2, §6.1, §6.5)** | `exp15` Track 6 fixes `exp13`'s `SmolLM2-1.7B` collapse (`0.438 → 1.000`) at `1.35×–1.62×` speedup; 2-pass counterfactual `q_DB × c_DB` retained only as optional baseline. | **supported** *(synthetic `N=24`; `exp17` caveat above)* |
| **11. `exp18` (multi-depth / MQuAKE) & `exp19` (multi-cartridge sharding) (§5, §7)** | Code-ready; no GPU JSONs yet. | **pending GPU runs** |

---

## Five-Dimension Self-Review Checklist (Updated `2026-12-28`)

- **1. Contribution:** Clear systems contract (`M_base` + `gate_up_down` + 1-pass Gate + Scoped Bus), Gate generality (`exp16`), falsified H1 & H2 depth tension (`exp17`), and `N=3,072` ceiling / `16k–64k` wall (`scale64k`/`exp20`). *Open:* `exp18`/`exp19` GPU evidence.
- **2. Writing Clarity:** Current-first framing cleanly separates legacy `down_only`/`M_core`/2-pass Bus from the active stack; verified bibliography; `0.55–2.81 MB` & `0.8716` synced. *Open:* full calibration equations inside main text + TeX/HTML sync.
- **3. Experimental Strength:** Spans synthetic (`0.5B–8B`, `N=24..65,536`) + real-world Wikidata (`0.5B–3B`, `N=360`, 90 runs). *Open:* `exp16` `GUD`+1P refresh, `alias_em`, multi-seed expansion beyond `exp10_v2` `1B` / `exp17` `r=2`.
- **4. Evaluation Completeness:** Honest reporting of H1 falsification, stock egress collapse, unmounted `M_base` cosine pass, `WIKI_MIXED_BUS` fallback bug, `exp16` caveats, and pending `exp18`/`exp19`.
- **5. Method Design Soundness:** Exact `0.0` restoration via parallel hooks; zero NaNs across 90 Wikidata runs; remaining soundness work centers on fusing 1-pass cosine egress, decoupled Ingress/Egress depth tapping (`exp18`), and multi-cartridge sharding (`exp19`).
