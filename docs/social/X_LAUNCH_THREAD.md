# Core–Cartridge–Bus–Gate (CCBG): X.com Launch Thread (5 Posts)

> **Ready to publish:** 5 crisp posts paired with bespoke 1200×1500 (4:5 vertical, mobile-first for X) DMG-01 visuals under `docs/social/x_launch/`, regenerated deterministically from verified `reports/*.json` via:
> ```bash
> .venv/bin/python scripts/make_x_launch_visuals.py
> ```
> Every post below is verified `≤ 280` characters under X's `t.co` link-weighting rule (each URL counts as 23 chars).

---

## Post 1 / 5: Hook, Motivation & Live Example
**Attach:** `docs/social/x_launch/01_hero_ccbg.png`

![Post 1: Pluggable Memory for Language Models overview](x_launch/01_hero_ccbg.png)

```text
Core–Cartridge–Bus–Gate (CCBG): pluggable memory for language models.

Pack facts into ~900 KB cartridges for fine-grained control over what a model knows (safety by construction).

Fictional-city test (Varia in Boreal):
• League? "Boreal"
• Mayor? "I don't know" 🧵
```

**Alt text:**
> DMG-01 styled overview card titled "Pluggable Memory for Language Models" (Core–Cartridge–Bus–Gate, CCBG). Left side explains the motivation (fine-grained control of what is inside a model for safety by construction) and shows world_a.ttl RDF triples (12 fictional cities × 2 relations including Varia → league Boreal and banner amber; mayor, Zelvar, and Capital of Germany not stored). Right side shows a Python snippet mounting world_a.pt on Qwen2.5-0.5B: "Which league is Varia in?" returns "Boreal", "Who is Varia's mayor?" abstains with "I don't know", and exiting the context restores base weights (≤ 1.2e-7 fp32). Bottom KPI strip: ~900 KB cartridge, 100% unseen recall, 0.000 ΔKL off-schema drift, 5 models (0.5B–8B).

---

## Post 2 / 5: The Four Building Blocks (What Each Does)
**Attach:** `docs/social/x_launch/02_four_blocks_pcb.png`

![Post 2: Four Roles, One Unmodified Transformer](x_launch/02_four_blocks_pcb.png)

```text
How CCBG works on one unmodified Transformer:

• Core: keeps base weights & 100% of attention untouched (fluency + rules)
• Cartridge: rank-16 mid-MLP patch (stores/swaps facts)
• Gate: blocks off-schema bleed & abstains
• Bus: 2-pass text loop with γ=0 (multi-hop deduction)
```

**Alt text:**
> PCB-style schematic comparing a Normal Transformer with CCBG. Both share the same Early (L00–03), Mid (L04–08), and Late (L09–23) layer stack. CCBG wraps the frozen Core with an Ingress Gate (g_rel(x), setting γ ∈ {0,1}), adds a reversible mid-layer MLP patch W_down + γ·B·A, verifies provenance with an Egress Gate (q_DB × c_DB), and loops verified facts back through a 2-Pass Bus with γ ← 0 for Pass 2 deduction. Four bottom cards summarize what Core, Cartridge, Gate, and Bus each do.

---

## Post 3 / 5: Head-to-Head vs. LoRA (`exp11`)
**Attach:** `docs/social/x_launch/03_lora_vs_ccbg.png`

![Post 3: Head-to-Head vs. LoRA (exp11)](x_launch/03_lora_vs_ccbg.png)

```text
Why not train LoRA to say "I don't know"?

On the same split, refusal-SFT LoRA (4.3 MB) vs CCBG (900 KB):
• Unseen city Zelvar: LoRA guesses "Austral" (0% abstain) vs CCBG "I don't know" (100%)
• Hot-swap flip: 0% vs 85.4%
• Fluency: 1.23× (27.4× std) vs 1.03×
```

**Alt text:**
> Benchmark chart comparing Standard LoRA (L1), LoRA + MSP (L3), Refusal-SFT LoRA (L2), and CCBG (exp07_v2) on Qwen2.5-0.5B-Instruct under the identical 3-way split. Horizontal bars show OOD abstention (0%, 77%, 0%, 100%), dynamic hot-swap flip (0%, 0%, 0%, 85.4%), and pure-reasoning answer rate (100%, 2.8%, 100%, 100%). Right panel highlights CCBG's 900 KB size (4.7× smaller than 4.3 MB LoRA) and 1.03× perplexity, plus the unseen-entity test "Which league is Zelvar in?": Refusal-SFT LoRA outputs "Austral / You are correct. Austral", whereas CCBG abstains with "I don't know".

---

## Post 4 / 5: 5 Models, Stripped 3B Core & Honest Red-Teaming
**Attach:** `docs/social/x_launch/04_five_models_scaling.png`

![Post 4: Five-Model Cross-Validation Scorecard](x_launch/04_five_models_scaling.png)

```text
Tested across 5 checkpoints (0.5B → 8B):
• 100% unseen recall on all 5
• 8B: 100% auto Bus flip, ECE drops ~3× (0.113 → 0.039)
• Stripped Qwen4-3B Core: 560 KB cart, 100% recall, 0.875 Bus (= oracle)

Also kept what broke: fine-grained MLP "books" & 1-pass multi-hop failed.
```

**Alt text:**
> Five-model cross-validation scorecard (Qwen2.5-0.5B, Llama-3.2-1B, SmolLM2-1.7B, Llama-3.1-8B, and stripped Qwen4-3B Core by Shonu Sengupta). All five achieve 100% unseen recall and ~1.00× fluency. Llama-3.1-8B reaches 1.00/1.00 2-pass Bus flip, 100.0% pretrained abstention, and 0.039 Gate ECE. Qwen4-3B Core uses a 560 KB cartridge and hits 0.875 Bus flip (matching its bare oracle ceiling) and 0.994 AUROC (pre-g_rel). Bottom left shows Global ECE dropping from 0.113 to 0.039 with scale. Bottom right summarizes three falsified claims published in the repo: fine-grained MLP "books", 1-pass multi-hop, and dense weight erasure.

---

## Post 5 / 5: Hot-Swap Proof, Live Site & Repo Links
**Attach:** `docs/social/x_launch/05_hot_swap_toggle.png`

![Post 5: Four-Stage Reversible Hot-Swap](x_launch/05_hot_swap_toggle.png)

```text
Swap DB₁ ↔ DB₂ on one frozen model: 0.0% cross-talk between halves, exact fp32 restore (≤ 4.2e-7).

Interactive explainer & red-team ledger:
https://core-cartridge-bus-gate.net

Code, reports & 4 <2s CPU toy scripts:
https://github.com/tadejs/core-cartridge-bus-gate
```

**Alt text:**
> Four-stage hot-swap diagram on Qwen2.5-0.5B (exp07_v2, 48 unseen eval queries): Stage 1 Bare Core (0.0% Part 1 / 0.0% Part 2), Stage 2 +DB1 Mounted (100.0% / 0.0%, 0.0% bleed onto Part 2), Stage 3 +DB2 Mounted (0.0% / 70.8%, 0.0% bleed onto Part 1), Stage 4 Restored Core (0.0% / 0.0%, max |ΔW| ≤ 1.2e-7). Bottom strip displays core-cartridge-bus-gate.net, github.com/tadejs/core-cartridge-bus-gate, and the CPU toy command python examples/01_toy_synthetic_db_hotswap.py --toy.

---

## Posting Tips
- **Reach optimization:** External links are intentionally kept in **Post 5** so Post 1 gets full native image+text feed distribution.
- **Credit / tag (optional):** In Post 4 (or as a quick reply under Post 4), credit **Shonu Sengupta** (`ParkingSoman` on GitHub) for extracting the `Qwen4-35B-A3B-3B-Reasoning-Core-BF16` checkpoint.
- **Follow-up reply idea:** Drop a short reply linking directly to `https://core-cartridge-bus-gate.net/labs.html` for readers who want to drag Gate thresholds and step through `Bare → DB₁ → DB₂ → Restored` city by city.
- **Verify character counts:** Every post passes `≤ 280` weighted X characters (with URLs counted as 23 chars).
