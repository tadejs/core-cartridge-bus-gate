# Core–Cartridge–Bus (CCB): Social & Technical Launch Kit

> **Naming Provenance:** Official theory name is **Core–Cartridge–Bus (CCB)**: *Core* (frozen/late-damped reasoning backbone + Attention Purity Law), *Cartridge* (reversible mid-layer associative fact modules + Conjunctive Provenance Firewall `Gate2A × Gate2B`), and *Bus* (explicit residual/attention deduction bus `CoT-BUS`). Earlier v1/v2 lab notes used the working name *Backbone–Library–Bus (BLB)* before red-teaming downgraded Fine-9 MLP "Library" books to a diagnostic Circuit Atlas over macro hybrid regimes + dense superposition. Existing code/artifact identifiers (`reasoning-core-blb-v3`, `BLB_DB_*`) remain backwards-compatible.

> **Editorial Standard:** Every metric below is traced verbatim to committed JSON reports under `reports/` (`exp01`, `exp06_v2`, `exp07_v2`, `exp08`, `redteam_falsification_*`) across `Qwen/Qwen2.5-0.5B-Instruct` (`494M`) and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`1.71B`). Both wins *and* red-team retractions are stated up front.

---

## 1. X / Twitter Launch Thread (9 Posts)

### Post 1 (Hook + Hero Visual: `editorial_03_partial_db_epistemic_toggle.png`)
Can you hot-swap a factual database directly inside a Transformer's weights, and make the model **know when a fact is missing** instead of hallucinating?

We built & red-teamed **Core–Cartridge–Bus (CCB)** across `Qwen2.5-0.5B` and `SmolLM2-1.7B`.

Attach Cartridge 1 → model answers Part 1 (`88–100%`), abstains on Part 2 (`100%`).
Swap to Cartridge 2 → flips cleanly (`71–83%` vs `0%`).
Detach → `0% / 0%` with exact weight restoration (`max_diff ≤ 4.2e-7`).

Full code, toy examples, interactive explainer & honest red-team retractions 🧵👇
*[Attach: `site/assets/figures/editorial_03_partial_db_epistemic_toggle.png`]*

### Post 2 (The Architecture + Visual: `editorial_01_ccb_architecture.png`)
Why **Core–Cartridge–Bus (CCB)**?

Instead of treating an LLM as one monolithic blob of weights, CCB decomposes inference into 3 verifiable roles:
1. **Core:** Frozen/late-damped reasoning backbone (100% of Self-Attention untouched; the *Attention Purity Law*).
2. **Cartridge:** Reversible mid-layer (`L04–08`) low-rank MLP fact deltas (`W_down + γ·ΔW`) guarded by a **Conjunctive Provenance Firewall** (`Gate 2A × Gate 2B`).
3. **Bus (`CoT-BUS`):** Explicit token feedback loop that bridges the single-pass Knowledge-Editing Reasoning Gap.

*(Provenance note: our earlier v1/v2 notes called this BLB before red-teaming downgraded Fine-9 MLP "Library" books to a diagnostic Circuit Atlas over macro hybrid regimes + dense superposition.)*
*[Attach: `site/assets/figures/editorial_01_ccb_architecture.png`]*

### Post 3 (Why RAG / LoRA / MEMIT Aren't Enough)
How is CCB different from existing approaches?
- **vs. RAG:** Cartridges live in mid-layer MLP weights with zero context-window overhead, yet still enforce epistemic abstention when a fact isn't verified in the attached cartridge.
- **vs. LoRA / fine-tuning:** Standard LoRA entangles facts with reasoning and never knows what it *doesn't* know. CCB uses value-masked CE + `CAL_NULL` & unstored-relation KL anchoring so pure reasoning stays intact (`R_ret = 0.87–1.04`, `L_ppl× = 0.99–1.03`) and detachment is bitwise-clean (`≤ 4.2e-7`).
- **vs. ROME/MEMIT:** Single-pass weight edits fail multi-hop deduction (`8–13%` clean flip). CCB's Zero-Oracle `CoT-BUS` parses compositional queries from raw text (`100%` parsed), retrieves & verifies the atomic fact, and re-reads it on the clean bare Core (`γ=0`), lifting clean flip to `67–75%` zero-oracle (`100%` MCQ-assisted).

### Post 4 (The Hard Part: Red-Teaming Our Own Theory + Visual: `editorial_04_redteam_before_after.png`)
Before publishing, we ran an adversarial 4-probe red-team audit (`Carbon`) against our own v1 numbers. It broke two things badly:

1. **Syntax Shortcut (Probe 3):** Our original Axis-1 `q_DB` router learned prompt syntax (`short Wh-` vs `verbose Y/N`). Verbose 2-sentence Y/N OOD/old-world queries fooled it **100% of the time** (`0.00` abstention!).
2. **Random Matched-Filter Illusion (Battery A):** Our activation-resonance attribution hit `95.4%`, but a **3-seed random 10% channel mask** hit `95.4–95.7%` too! It was measuring prompt-cluster geometry, not causal circuits.

We kept the failures in the repo, retracted Fine-9 MLP modularity, and rebuilt with zero-leakage 3-way splits.
*[Attach: `site/assets/figures/editorial_04_redteam_before_after.png`]*

### Post 5 (The 6-Pool Firewall Results + Visual: `editorial_02_six_pool_uncertainty_gate.png`)
After fixing Axis-1 with format-balanced PCA(64)+LogReg and adding unstored-relation KL anchors + a `CAL`-derived `g_top1` floor to `Gate 2A`, we tested `exp07_v2` across **6 disjoint adversarial pools + `OLD_WORLD_COMPLETION`** on **48 strictly unseen templates**:

- `Adv Short-Wh Reasoning`: **100% answered** (both models)
- `Adv Verbose-YN Factual`: **100% abstained** (up from **0%!**)
- `Known-Entity / Unstored-Relation` (`"What is Varia's main export?"`): **100% abstained** (`s_key` high, `g_top1 ≈ 0` caught!)
- `OOD_SYNTH` & `OLD_WORLD_COMPLETION`: **100% abstained**
- Global 6-Pool Selective ECE: **`0.113`** (`0.5B`) / **`0.073`** (`1.7B`), with only **1 false answer across 124 abstention queries (`0.8%`)**.

Honest scale caveat: on tiny `0.5B`, late-layer carving dampens unseen-paraphrase answer rate (`0.90` on `M_base+DB` → `0.44` on `M_core+DB`), while `1.7B` has **zero** carving drop (`0.65 → 0.65`).
*[Attach: `site/assets/figures/editorial_02_six_pool_uncertainty_gate.png`]*

### Post 6 (Attention Purity Law & Black-Box Fault Localization + Visual: `editorial_05_attention_purity_law.png`)
Two surprising mechanistic laws held cleanly across both families:

1. **Attention Purity Law:** Zeroing late Attention (`o_proj`) collapses in-context binding (`−61.1%` on Qwen 0.5B, `−80.6%` on SmolLM2 1.7B), while zeroing MLPs on the *exact same layers* leaves it intact (`0–8%`). Even deleting **100% of MLPs** (`exp08` `bare_0pct`) still leaves epistemic DB-routing linearly separable (`jev_db_gate AUROC = 0.872 / 0.969`)!
2. **Forward-Only Spatial Localizer:** Using input-normalized sublayer gain drops (`ρ_mod`), we localize 24 blind fault cases (`0.1/0.5/0.7` severities, 1-layer, and simultaneous `MLP+Attn` faults) with **zero weight access** at **`0.990` / `0.928` IoU**, beating residual-stream drift (`0.119` / `0.162`) by `5.7–8.3×` with **`0.0%` Healthy Null false alarms**.
*[Attach: `site/assets/figures/editorial_05_attention_purity_law.png`]*

### Post 7 (What Failed: Extreme Sparsity on Dense MLPs)
What *didn't* work (`exp08` Micro-Jev)?

Testing whether dense `0.5B–1.7B` MLPs hide 99%-sparse System-1 micro-specialists: **no.** Pruning `80%–99.9%` of dense MLPs collapses System-2 prose (`11.6×–10^6×` PPL) and yields near-zero 4×4 off-task specificity (`−0.08 to +0.09`).

Dense transformers are genuinely superposed in MLP space; extreme sparse specialists likely require native MoE/PLE routing, whereas reversible mid-layer **Cartridges** + **Attention Purity** work *today* on standard dense weights.

### Post 8 (Try It Yourself in 10 Seconds, Zero Downloads Needed)
Everything is packaged in `rcore` (CLI + Python API) with 4 self-contained `<120`-line toy examples runnable instantly on CPU via `--toy`, or on any HuggingFace model via `--model`:

```bash
python examples/01_toy_synthetic_db_hotswap.py --toy
python examples/02_toy_uncertainty_abstention.py --toy
python examples/03_toy_cot_bus_multihop.py --toy
python examples/04_toy_circuit_atlas_and_lesion.py --toy
```

### Post 9 (Interactive Explainer + Repo Links)
Explore the full interactive **Core–Cartridge–Bus (CCB)** explainer (interactive Partial-DB Toggle, Two-Axis Provenance Firewall explorer, Forward-Only Lesion Localizer, expandable formal math, and every raw JSON audit):

- Static Explainer: `site/index.html`
- Full Reports & Audits: `docs/06_unified_theory_and_operators.md`, `docs/07_lab_report_05_circuit_library_and_atlas.md`, `docs/08_lab_report_06_spliced_db_and_uncertainty.md`
- Code & CLI: `rcore/` + `examples/` + `tests/` (`41/41` passing on CPU)

Feedback & adversarial replications on larger models (3B/7B/MoE) welcome!

---

## 2. Hacker News (`Show HN`) Post

**Title:** `Show HN: Core–Cartridge–Bus (CCB) – Reversible weight-space fact cartridges with calibrated abstention`

**Body:**
Hi HN,

We've been investigating whether you can separate a pretrained Transformer's reasoning machinery from its parametric factual memory, and enforce calibrated "I don't know" abstention when a fact isn't present in the currently attached memory cartridge.

We call the resulting framework **Core–Cartridge–Bus (CCB)** *(earlier v1/v2 lab notes used the working name BLB before our internal red-team audit downgraded Fine-9 MLP "Library" books to a diagnostic Circuit Atlas over macro hybrid regimes and dense superposition)*.

**What's in the repo:**
- **Reversible Mid-Layer Fact Cartridges (`rcore/operators.py`, `rcore/splice.py`):** Rank-16 `down_proj` weight deltas on `L04–08` trained with value-token-masked CE, stop-token supervision, `CAL_NULL` + unstored-relation KL anchoring, and core-nullspace projection. Attaching/detaching restores base weights to `≤ 4.2e-7` (`L_ppl× = 0.99–1.03`).
- **Format-Invariant Two-Axis Provenance Firewall (`U(x) = q_DB(x) · (1 − c_DB(x))`):**
  - *Axis 1 (`q_DB`)* routes pure reasoning / in-context prompts straight to the bare Core (`γ=0`) and factual lookup queries to the Cartridge. Trained on format-balanced short Wh- and verbose 2-sentence Y/N pairs so it doesn't overfit prompt syntax (`1.000` on both adversarial format-swap pools).
  - *Axis 2 (`c_DB = Gate2A × Gate2B`)* multiplies **Cartridge Provenance** (`g_top1`, `ΔKL`, key-match `s_key`) by **Decisive Resolution** (`vocab_margin`, `−H_out`). This forces `100%` abstention on OOD nonces, `100%` on known entities queried for unstored relations (`"What is Varia's main export?"`), and `100%` on low-entropy old-world completions (`"The capital of Germany is"`) even when the underlying weights still know `"Berlin"`.
- **Zero-Oracle `CoT-BUS` (`cot_bus="auto"`):** Bridges the single-pass Knowledge Editing Reasoning Gap by parsing compositional queries from raw text (`100%` parse rate), running a gated atomic lookup, and feeding the verified token back into the clean bare Core (`γ=0`).
- **Forward-Only Spatial Fault Localizer (`rcore/library.py`):** Localizes blind MLP, Attention, and simultaneous `MLP+Attn` lesions across 24 fault scenarios without weight access (`0.990 / 0.928` IoU vs `0.119 / 0.162` for naive residual-stream drift; `0.0%` Healthy Null false alarms without any `EVAL` oracle).
- **Runnable `<120`-line toy examples (`examples/`), `rcore` CLI, and zero-build interactive static web explainer (`site/`).**

**What our own red-team broke & what we retracted (scientific honesty):**
1. Our initial `q_DB` probe suffered `0.0%` abstention on verbose Y/N factual queries (fixed via format-balanced PCA+LogReg → `100%`).
2. Activation-based circuit attribution (`95.4%`) was matched by a 3-seed random 10% channel mask (`95.4–95.7%`). We retracted Fine-9 MLP-only modularity on dense `0.5B–1.7B` models in favor of **Hybrid Macro-Regimes** + dense superposition; causal specificity shows up in `Attr+Attn` knockout KL vs random (`AUROC = 0.821 / 0.988`) and scales with model size (`Macro-5 DDI: 0.287 → 0.649`).
3. On tiny `0.5B`, late-layer carving (`M_core`) reduces unseen-paraphrase answer rate (`0.896` on `M_base+DB` → `0.438` on `M_core+DB`) despite `100%` MCQ accuracy; at `1.7B`, carving imposes zero penalty (`0.646 → 0.646`, Global Selective ECE `0.073`).
4. Extreme `99%` MLP pruning (`exp08` Micro-Jev) fails to isolate dense System-1 specialists (`4×4` off-task specificity `≈ 0`), though deleting **100% of MLPs** still preserves Attention-only epistemic routing (`jev_db_gate AUROC = 0.872 / 0.969`).

All results are reproducible via `scripts/run_exp06_v2_circuit_library_atlas.py`, `scripts/run_exp07_v2_spliced_db_uncertainty.py`, and `examples/* --toy` (zero downloads, CPU-instant). Happy to answer questions on the math, failures, or scaling to larger/MoE models!

---

## 3. LessWrong / Alignment Forum Technical Post

**Title:** `Core–Cartridge–Bus (CCB): Red-Teaming Modular Fact Cartridges, Calibrated Abstention, and Dense Superposition in Small Transformers`

**Summary / Epistemic Status:**
*Experimental mechanistic interpretability & reliability study across `Qwen/Qwen2.5-0.5B-Instruct` (`494M`, GQA) and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`1.71B`, MHA), with 3rd-family replication (`Llama-3.2-1B-Instruct`) underway. Every claim was subjected to an adversarial 4-probe falsification audit (`reports/redteam_falsification_*.json`); claims that failed under strict zero-leakage controls were explicitly retracted or reframed. (Provenance: earlier v1/v2 notes used the working name Backbone–Library–Bus (BLB) before red-teaming downgraded Fine-9 MLP "Library" books to a diagnostic Circuit Atlas over macro hybrid regimes + dense superposition.)*

### 1. Motivation: Epistemic Provenance Inside Weights
Standard weight-editing methods (ROME, MEMIT, LoRA) suffer from three alignment-relevant failure modes: (1) edits leak into unrelated reasoning or collapse fluency, (2) single-pass edits fail multi-hop composition (*Knowledge Editing Reasoning Gap*), and (3) edited models lack **epistemic provenance**: they cannot distinguish a fact verified in an attached memory module from a confabulation on an OOD entity, an unstored relation of a known entity, or a stale pretrained world fact.

**Core–Cartridge–Bus (CCB)** tests a concrete architectural decomposition:
- **Core ($\mathcal{B}$):** Frozen embeddings, RMSNorms, early token-feature MLPs, and **100% of Self-Attention layers** (*Attention Purity Law*).
- **Cartridge ($\mathcal{K}$):** Reversible rank-16 mid-layer (`L04–08`) MLP `down_proj` updates (`W_down + γ·ΔW`), guarded by a **Conjunctive Provenance Firewall** $c_{\text{DB}}(x) = \text{Gate2A}(g_{\text{top1}}, \Delta_{\text{KL}}, s_{\text{key}}) \times \text{Gate2B}(m_{1\text{-}2}^{\text{vocab}}, -H_{\text{out}})$ combined with a format-invariant DB-requirement router $q_{\text{DB}}(x)$ into $U(x) = q_{\text{DB}}(x)(1 - c_{\text{DB}}(x))$.
- **Bus ($\mathcal{M}_{\text{bus}}$):** Explicit token-level `CoT-BUS` (`cot_bus="auto"`, zero caller hints) that writes verified atomic reads into the prompt and re-executes multi-hop deduction on the bare Core (`γ=0`).

### 2. What Survived Strict Zero-Leakage Red-Teaming (Positive Results)
1. **Attention Purity Law & Zero-MLP Epistemic Routing:**
   - Zeroing late 3-layer Self-Attention (`o_proj`) collapses in-context conflict binding `C_conf` by **`−61.1%`** (`Qwen 0.5B`, `L16–18`) and **`−80.6%`** (`SmolLM2 1.7B`, `L20–22`), while zeroing MLP `down_proj` on the exact same layers changes `C_conf` by only **`−8.3%`** and **`0.0%`**.
   - In `exp08` (`bare_0pct`), deleting **100% of MLPs** across all 24 layers while preserving Attention bit-for-bit (`max_attn_diff = 0.0`) still leaves the epistemic DB-gate linearly separable at **`AUROC = 0.872`** (`0.5B`) and **`0.969`** (`1.7B`, exceeding the 100%-MLP teacher's `0.847`), even as System-2 prose perplexity explodes (`11,877×–10^6×`).
2. **Format-Invariant 6-Pool Provenance Firewall (`exp07_v2`, 48 strictly unseen templates):**
   - Strict 3-way template split (`6 train / 4 cal / 4 eval`, `audit_zero_overlap = all_clean`).
   - Defeats all 4 Carbon red-team failure modes: `ADV_SHORT_WH_R` (`1.000` answered), `ADV_VERBOSE_YN_FACT` (`1.000` abstained, up from `0.000` unpatched!), `KNOWN_ENT_UNSTORED_REL` (`1.000` abstained via unstored-relation KL anchors + `CAL`-calibrated `g_top1` floor), `OOD_SYNTH` (`1.000` abstained), and low-entropy `OLD_WORLD_COMPLETION` (`1.000` abstained despite `0.750–1.000` base completion accuracy).
   - **Global Selective ECE** across *all* answered items from *all 6 pools* (penalizing every false answer as `correct=0`): **`0.113`** (`Qwen 0.5B`) and **`0.073`** (`SmolLM2 1.7B`), with **only 1 false answer across 124 abstention queries (`0.8%`)** on both models.
   - **Dynamic Partial-DB Toggle** (unified 80-step budget, real `scale=0.0` bare forwards): **`BidirFlip = 0.854`** on both models (`max_restore_diff = 1.19e-7 / 4.17e-7`, `P1/P2 IN_acc = 100%`, `OOD = 100%`, `Pool-5 = 100%`, `L_ppl× = 0.98–1.02`).
   - **Zero-Oracle `CoT-BUS` (`parsed_rate = 1.000`):** `clean_flip = 0.667` (`0.5B`) / `0.750` (`1.7B`) without caller hints (`1.000` MCQ-assisted ceiling).
3. **Non-Tautological Forward-Only Spatial Fault Localization (`exp06_v2`):**
   - Strictly forbidding `.parameters()`/`.state_dict()` access (`ForwardOnlyModelWrapper`) and calibrating thresholds solely on `CAL` split jitter + `0.5%` weight noise (zero `EVAL` oracle), input-normalized sublayer gain drop $\rho_{\text{mod}}^{(\ell)}$ achieves **`0.000` Healthy Null false alarms** (clean & `0.5%` noise) and **`0.990` / `0.928` layer-window IoU** across 24 fault scenarios (`0.1/0.5/0.7` severities, 1-layer, and simultaneous `MLP+Attn "both"`), compared to **`0.119` / `0.162` IoU** for true residual-stream drift (`5.7–8.3×` improvement).

### 3. What Failed Red-Teaming & Was Retracted (Negative / Nuanced Results)
1. **Fine-9 MLP-Only Modularity Retracted:** On `Test A2`, 3-seed random 10% channel masks z-scored on `CAL` matched specialist activation resonance (`0.954 vs 0.954–0.957`), showing $A^{\text{act}}$ reflects prompt-cluster representation geometry rather than causal localization. Causal specificity *does* exist: `AttrPatch + AttnHead(C_conf)` knockout KL beats random at **`AUROC = 0.821`** (`0.5B`) and **`0.988`** (`1.7B`, `8.5×` random KL), and Macro-5 DDI scales from `0.287` (`0.5B`) to `0.649` (`1.7B`, `4.7×` diag/off). However, Fine-9 behavioral lesion ID under non-tautological `EVAL` testing remains `0.00` (`0.5B`) and `0.40` (`1.7B`) due to dense collateral fragility.
2. **Reframing `M_core` (Not Tabula Rasa Erasure):** Conservative late-layer carving leaves `OLD_WORLD_COMPLETION` accuracy at `0.750` (`0.5B`) and `0.958` (`1.7B`). Abstention on stale world facts is guaranteed by the **Gate 2A Cartridge-Provenance Firewall**, not weight-level amnesia. Furthermore, on `0.5B`, carving dampens unseen-paraphrase logit-gain margin (`IN_DB_UNSEEN` answer rate `0.896` on `M_base+DB` → `0.438` on `M_core+DB`, even though MCQ accuracy stays `100%`), whereas at `1.7B` carving is cost-free (`0.646 → 0.646`).
3. **Extreme Sparsity (`exp08` Micro-Jev):** Pruning `80%–99.9%` of dense MLPs does *not* isolate single-task System-1 circuits (`4×4` off-task specificity `≈ 0` on both dense models); extreme sparse modularity appears to require native MoE/PLE architecture rather than post-hoc dense MLP masking.

### 4. Reproducibility & Artifacts
- Editorial visual summary: `site/assets/figures/editorial_01..05_*.png` (reproducible via `python scripts/make_explainer_figures.py`)
- Interactive static explainer: `site/index.html`
- Full documentation & raw JSONs: `docs/00`–`docs/08`, `reports/exp06_v2_*.json`, `reports/exp07_v2_*.json`, `reports/exp08_micro_jev_*.json`, `reports/redteam_falsification_*.json`

---

## 4. LinkedIn Post (AI Engineering & Interpretability Audience)

**Headline / Hook:**
What if an LLM could hot-swap factual memory modules directly in weight space, and reliably say *"I don't know"* the moment a module is detached?

We just finished red-teaming **Core–Cartridge–Bus (CCB)**, an open-source framework and experimental study across `Qwen2.5-0.5B` and `SmolLM2-1.7B` that separates a Transformer's reasoning backbone from reversible factual memory cartridges *(earlier v1/v2 lab notes used the working name BLB before red-teaming downgraded fine-grained MLP "Library" books to a diagnostic Circuit Atlas over dense superposition)*.

**3 practical takeaways for AI engineers:**
1. **Reversible Weight-Space Cartridges (`L04–08`) + Provenance Firewall:** By pairing low-rank mid-layer MLP deltas (`max_restore_diff ≤ 4.2e-7`) with a two-axis epistemic gate (`Axis 1` format-invariant lookup detector × `Axis 2` cartridge-provenance firewall), models toggle seamlessly across **48 strictly unseen templates** (`BidirFlip = 0.854` on both models): attach `DB_part1` → answers Part 1 (`88–100%`), abstains on Part 2 (`100%`); swap to `DB_part2` → flips cleanly; detach → `0% / 0%`. Across **124 adversarial abstention queries** (OOD nonces, old-world completions, known entities with unstored relations, and verbose Y/N format swaps), the hardened firewall makes only **1 false answer (`0.8%`)** with Global Selective ECE of `0.113` (`0.5B`) and `0.073` (`1.7B`).
2. **Why Attention Must Stay Frozen (*Attention Purity Law*):** Damping late Attention collapses in-context binding (`−61%` to `−81%`), whereas damping MLPs on the same layers leaves it intact (`0–8%`). Even deleting **100% of MLPs** leaves the epistemic DB-lookup signal separable (`AUROC = 0.872 / 0.969`). Using sublayer gain drops, we also localize 24 blind MLP/Attention faults with **zero weight access** at `0.93–0.99` IoU (`5.7–8.3×` better than residual-stream drift) and `0.0%` false alarms.
3. **Why Honest Red-Teaming Matters:** Our internal adversarial audit broke our v1 format-swap gate (`0%` abstention on verbose Y/N factual prompts, now fixed to `100%`) and showed that activation-only circuit attribution was tied by a random 10% mask (`95.4%` vs `95.4–95.7%`), leading us to retract Fine-9 MLP modularity on small dense models. Every failure and before-vs-after number is published alongside the code.

Try the 4 instant CPU toy examples (`examples/01..04 --toy`, zero downloads) or explore the interactive static web explainer (`site/index.html`).

*[Attach: `site/assets/figures/editorial_01_ccb_architecture.png` or `editorial_03_partial_db_epistemic_toggle.png`]*
