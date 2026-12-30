# Architectural Decisions — Reasoning Core / CCBG

Accepted, evidence-backed architectural decisions for **Core–Cartridge–Bus–Gate (CCBG)**. Each entry records the decision, scope, primary evidence, and open caveats.

---

## ADR-001 — Two-Tier Provenance Split: Index-Free Single Shard (`0 KB`) vs. SimHash Multi-Shard Router (`~32 B/entity`)

- **Date:** 2026-12-30
- **Status:** Accepted (`exp22`, validated on `Qwen2.5-{0.5B,1.5B}-Instruct`)
- **Primary Evidence:** [exp22_ood_silence_summary.md](../reports/exp22_ood_silence_summary.md), `reports/exp22_4frame_qwen05b.json`, `reports/exp22_4frame_qwen05b_bonus.json`, `reports/exp22_4frame_qwen15b.json`, `reports/exp22_4frame_sharding.json`, `reports/exp22_4frame_prior_interference.json`

### Decision
Adopt a two-tier provenance architecture instead of forcing a single mechanism onto both `K = 1` and `K > 1`:

1. **Tier 0 — Single-shard (`K = 1`) / active mounted slot: index-free (`K_train = None`, `0.00 KB`).**
   - Compile cartridges with the canonical **`exp22_4f_revkl`** recipe: 4-frame training, `early_mid` `gate_up_down`, and **pure output-level Reverse-KL OOD regularization (`ood_silence_weight = 0.0`, `ood_kl_weight = 0.25`)**.
   - Avoid nonzero composed MLP-norm silence (`ood_silence_weight > 0`), which inflicts a `rel_first` Jacobian recall tax and ROCm seed brittleness on `0.5B` (`EM = 0.894 → 0.804` on identical `s=7`, `0.733` on `s=42`).
   - Verified numbers: `0.5B` `EM = 0.9882 ± 0.0021` (`p_2a = 0.877 / 0.926`, `c_local = 0.980 / 0.997`, `WIKI_MIXED_BUS = 0.708`, `+29.2 pp` vs `4f_van`); `1.5B` `EM = 0.9833` (`p = 0.092` vs `4f_van`, `p_2a = 0.944 / 0.983`, `WIKI_MIXED_BUS = 0.875`, `+41.7 pp`); `1.5B WIKI_CF early_mid` `revkl_lt` `override = 1.000`, `bleed = 0.000`, `p_2a_old = 0.989`.
2. **Tier 1 — Multi-shard (`K > 1`) routing: compact `simhash_1layer_256bit` router (`~32 B/entity`).**
   - Route across shards using 1-layer 256-bit SimHash (`min(L_DB)`, `7.38 KB` total at `N = 180` on `0.5B`, `8.63 KB` on `1.5B`).
   - Do **not** use `0 KB` layer-0 routing (`M3b_rw_first_layer`: `0.706–0.763` top-1, `5–7 ms` dense scan) or `additive_sum` mounting (`0.006–0.028` EM, falsified).
   - Verified numbers (`K = 3`, `0.5B`, `S1`/`S2`): `1.0000` top-1 routing accuracy, `0.0000` cross-shard bleed, `1.0000` OOD abstain, `< 0.9 ms` scan (`16.4×` smaller than 5-layer `jl64`).
3. **Composition:** Use Tier-1 `simhash_1layer_256bit` solely to select *which* shard to mount, and train each shard with Tier-0 Reverse KL so per-shard egress self-gates cleanly once mounted.

### Open Caveats
- Cross-family replication (`Llama-3.2-1B-Instruct`) and `1.5B` `K = 3` sharding remain unrun.
- Non-substring `WIKI_ALIAS` (`alias_em = 0.295 / 0.296`) is unsolved by either `K_train` or Reverse KL and requires compile-time alias augmentation or entity canonicalization.
- On `0.5B`, `deep_late` band regularization collapses `WIKI_CF` override (`0.396–0.573`); prefer `early_mid` on small models (`1.5B` retains `0.958–0.979` on `deep_late`).

---

## ADR-002 — Mandatory Prose-Calibrated `g_rel` Ingress Gate

- **Date:** 2026-12-30
- **Status:** Accepted (`exp22`, follow-up active in `exp21`)
- **Primary Evidence:** [exp22_ood_silence_summary.md](../reports/exp22_ood_silence_summary.md) (§3.4)

### Decision
The linear relation ingress gate `g_rel` (`~1.8–3.1 KB`, independent of entity count) remains **mandatory in front of both Tier 0 and Tier 1**, and must use paragraph-split, balanced-weight prose calibration (`L_cal[:8]` fit / `L_cal[8:]` cal, subtype-stratified `F_cal`/`R_cal`, `pos_q05` backoff).

- Legacy `g_rel` blocked only `0.083` (`0.5B`) / `0.000` (`1.5B`) of `L_eval` prose passages.
- Prose-calibrated `g_rel` raises prose blocking to **`1.000` (`0.5B`, `ppl_g = 1.0000`)** and **`0.667` (`1.5B`, `AUROC 0.615 → 0.957`)**. Closing the remaining `4/12` `1.5B` prose leaks requires deeper/decoupled tap layers (`exp21` `DecoupledTapGate`) or tighter `L_cal` prose margins.

---

## ADR-003 — Mandatory `skip_pos0 = True` Invariant for `K_train` Key Extraction

- **Date:** 2026-12-30
- **Status:** Accepted (`exp22`, `exp18`)
- **Primary Evidence:** [exp22_ood_silence_summary.md](../reports/exp22_ood_silence_summary.md) (§1.4), [exp18_handoff.md](../reports/exp18_handoff.md)

### Decision
Any `K_train` key bank (`dedup_ent_fp16`, `jl64`, `simhash_1layer_256bit`) on causal Transformers with position-0 / BOS attention sinks (including `Qwen2.5`) **must mask `t = 0` (`pos >= 1`, `skip_pos0 = True`)** during both key capture and query `max_t` cosine scoring.

- Omitting `skip_pos0 = True` saturates `max_t` cosine to `~0.9999` on `Qwen2.5-1.5B`, collapsing OOD AUROC from **`0.9797` → `0.5020`** (`0.472–0.528` across key variants).
