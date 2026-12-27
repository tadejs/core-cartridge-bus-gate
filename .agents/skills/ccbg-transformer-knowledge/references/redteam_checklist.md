# CCBG & Interpretability Anti-Confound Red-Team Checklist

Audit every experiment script, evaluation loop, and scaling curve against these 12 verified failure modes (distilled from `exp06_v2`, `exp07_v2`, `exp10_v2`, and `exp12–14`) before trusting or publishing results.

1. **Unstratified Eval Slicing**
   - *Failure:* Slicing `eval_prompts[:96]` when prompts are concatenated by template silently drops 100% of later templates (e.g., entity-first `eval_qas[1]`) once `N ≥ 96`, producing fake `unseen_gated > unseen_open`.
   - *Check:* Evaluate all `2N` prompts or a 1:1 stratified slice across every template; assert `unseen_gated <= unseen_open_on_slice` and log `rel_first` and `ent_first` separately.

2. **Dead Training Templates**
   - *Failure:* Constructing entity-first paraphrases in a template builder without passing them into `_train_cartridge` leaves causal word-order binding unsupervised (causing `50/50` coin-flips even on dense updates).
   - *Check:* Confirm every declared `train_qas` / paraphrase template actually enters the optimization loop and remains strictly disjoint from `cal_qas` and `eval_qas`.

3. **Self-Match Leakage in `K_train`**
   - *Failure:* Scoring `Q_in = K` via `(K @ K.T).max(dim=-1)` without masking the diagonal produces tautological `AUROC = 1.000` (`mean_max_cos_in = 1.0000`) even on random/untrained weights. Capturing trailing `:` tokens inflates off-diagonal cosine.
   - *Check:* Extract compile-time `K_train` on unique entities from `train_qas[0]` at `ent_pos` (last token of the entity mention), and query with disjoint `Q_eval` vs. `Q_ood`. Assert `mean_max_cos_in < 0.9999` and verify `dedup_ent_fp16` actually deduplicates by entity.

4. **Prompt Token Indexing vs. Padding Side**
   - *Failure:* Using `am.sum(dim=1) - 1` on left-padded batches reads a **mid-prompt token**, silently zeroing recall (`0.000`).
   - *Check:* Enforce explicit left-padding inside the tokenizer helper and index `logits[:, -1, :]` (plus `logits_to_keep=1` when supported).

5. **KL Reduction Bug on 3-D Logit Tensors**
   - *Failure:* Calling `F.kl_div(k_lp, k_base_p, reduction="batchmean")` on `[B, T, V]` divides by `B` instead of `B * T`, inflating the KL penalty by `T×` (e.g., `16×`) and stalling learning.
   - *Check:* Always divide by `float(k_lp.shape[1])` when `reduction="batchmean"` is applied over `[B, T, V]`.

6. **Base-Cache Key Collisions**
   - *Failure:* Keying cached bare-model log-probs by `(n_facts, n_rels)` or `len(ents)` subtracts wrong entities' base logits when different pools/chunks share the same count.
   - *Check:* Hash exact prompt lists with `hashlib.sha1("\n".join(prompts).encode("utf-8")).hexdigest()`.

7. **Active Value Set & Error-Taxonomy Precedence**
   - *Failure:* Measuring noun bleed against the full 512-word candidate pool instead of the `N` active stored values inflates `excess_noun_lift` on untrained models. Checking `rel_val_sets[rel]` before `ent_to_vals[ent]` mislabels cross-relation bleed when relations share noun pools.
   - *Check:* Use `active_val_set = {f["val_id"] for f in facts}`, and check `ent_to_vals.get(ent)` **before** `rel_val_sets.get(rel)`.

8. **Multi-Chunk Tuple Cloning**
   - *Failure:* Wrapping two relations synchronously with `pool[i % len(pool)]` clones identical `(r0, r1)` pairs onto entities `>= len(pool)` (e.g., `N=768` with `C=256`).
   - *Check:* Independently reshuffle each relation's pool per chunk, run a collision-repair swap pass, and `assert len(set(zip(s0, s1))) == n_ent_max`.

9. **Optimizer Step, Batch-Size & Saturation Confounds**
   - *Failure:* Comparing `bs=24` vs. `bs=48` gives one model `2×` more updates; short step budgets (`< 300`) trap zero-initialized low-rank `B=0` adapters in the cold-start saddle (making `r=16` look worse at `N=96` than at `N=768`). Dividing `N * log2(C)` by `n_params` on sub-saturated runs creates fake `"99.6% safety tax"` claims.
   - *Check:* Match `batch_size_eff` (using `micro_batch_size` + gradient accumulation) and `min_steps ≥ 400` across models; use pure `rsLoRA` `sqrt(16 / r)` (or `|L| * scale * r = const` strictly for iso-LR layer-band controls). Always report `dataset_max_bpp = N * log2(C) / n_params`, `bits_per_weight_param`, and `bits_per_total_param_equiv` (including `K_train` + `g_rel` + scalars).

10. **Cardinality Trap (`LC-3` vs. `HC-256`)**
    - *Failure:* Small candidate pools (`C = 3`, `1/3` chance) let rank-1 adapters hit high accuracy via intra-pool guessing.
    - *Check:* Anchor capacity sweeps on high-cardinality single-token pools (`C = 256`, `8.0 bits/fact`) and keep `LC-3` only as a labeled control.

11. **Hardcoded Effective-Rank Fallback**
    - *Failure:* Guarding `svdvals(dw)` with `if self.rank <= 64:` and returning `min(d_out, d_in)` prints impossible values (e.g., `erank = 896.0` on a rank-80 matrix).
    - *Check:* Compute exact thin-QR SVD for all low-rank adapters regardless of rank (`qr(B)`, `qr(A.T)`, `svdvals((rb @ ra.T) * scale)`), and full `svdvals(dw)` for dense deltas. Assert `effective_rank_mean <= rank`.

12. **Formatting Shortcuts & Ingress Calibration**
    - *Failure:* Training `q_DB` on short QA vs. verbose math lets verbose factual queries bypass the Gate; training `g_rel` with mismatched template frames lets it detect `"What is"` / `"{e}'s"` syntax instead of the relation word; hardcoding `g_rel >= 0.5` (`logit >= 0`) drops valid out-of-template queries even when `AUROC = 1.000`.
    - *Check:* Format-balance `q_DB` and `g_rel` across identical template frames for positive and negative classes (`C=0.05`, `class_weight="balanced"`), include format-matched completion negatives in `X_cal`, calibrate `tau_g_logit` out-of-template on disjoint `cal_qas` (`neg_p95 + 0.25 * max(0, pos_p05 - neg_p95)`), and log ungated Axis-2 AUROCs alongside gated AUROCs.
