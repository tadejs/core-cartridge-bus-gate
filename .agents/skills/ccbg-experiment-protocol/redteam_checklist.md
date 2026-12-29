# Process-level red-team checklist (run on the *design*, before GPU code)

Complements the 12 code-level failure modes in
`../ccbg-transformer-knowledge/references/redteam_checklist.md`. Each item below cost at least one
invalidated run or walked-back claim during the Dec 2026 campaign.

| # | Check | Past failure it prevents |
|---|---|---|
| 1 | **Falsifier stated**: what result would kill the hypothesis? | exp17 H2 ("deeper compresses better") ran a full sweep before anyone named the falsifier |
| 2 | **Matched control/baseline in the same run** (same recipe, steps, batch, data) | exp22 almost credited the norm-silence penalty; the 4-frame vanilla control showed it was the frames |
| 3 | **Strong baselines from day 1** (LoRA parity, MEMIT/AlphaEdit, RAG with a fair prompt) | exp11 LoRA arrived after the website; exp17b baselines needed a whole exp17c rerun |
| 4 | **Real data, not just synthetic nonces** | exp20 capacity result had to be redone on Wikidata (exp22) |
| 5 | **≥3 seeds or an explicit single-seed caveat** | 13.3 pp seed swing hidden in exp17 |
| 6 | **Exact tests for small n** (permutation/exact p; no asymptotic Spearman at n=3) | `p=0.0` reported at n=3 |
| 7 | **Train/cal/eval disjointness, incl. entities, templates, prefixes, aliases** | exp10 87.5% entity overlap; exp18 entity-prefix leakage; exp21 in-sample calibration |
| 8 | **Metric can't be tautological** (would an untrained/bare model score well?) | exp07 `PURE_R_answered_retention=1.0`, Healthy Null, GOLD_in_ctx leaks |
| 9 | **Canonical recipe or recorded overrides** (`ccbg recipe diff`) | exp16 `null_act_weight` 1.0 vs 0.08 forced reruns on 3 models |
| 10 | **dtype/hardware plan**: fp32 on ROCm, no bf16 on gfx1030, cache keys include dtype | stale fp16 cache served for a "fp32" Qwen-3B screen |
| 11 | **Compute estimate from a smoke run** (wall/RSS × scale) and a per-arm checkpoint plan | unbatched 32× LoRA stall, 5.6 h unvectorized bootstrap, TTL losses |
| 12 | **Fluency / multi-turn constraint considered** (does the mechanism compose in real prompts?) | whole-prompt `mean_content` pooling replaced mid-campaign by `causal_multiscale` |
| 13 | **Claim wording drafted now**, with the exact metric/table that will support it | late doc/metric drift (stale AUROC, MB figures) across LaTeX/HTML/review |

Auditor output format: `GO` / `FIX_BEFORE_GPU` (numbered blocking items) / `NO-GO`, each item
pointing to a file:line or design section.
