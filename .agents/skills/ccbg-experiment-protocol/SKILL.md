---
name: ccbg-experiment-protocol
description: >-
  Process rules for running CCBG research efficiently: session hygiene (fresh conversation per
  milestone, ~150k context budget, docs/STATUS.md handoffs), the experiment lifecycle (design →
  red-team → smoke → pilot → sweep → audit → report), waiting on GPU/cloud jobs without polling,
  canonical recipes, and model/plan-mode choice. Use at the start of any CCBG session, before
  designing or launching an experiment, when waiting on long jobs, or before publishing claims.
---

# CCBG experiment protocol

Distilled from the 2026-12-29 token retrospective: 1.04 B context tokens over 70 conversations,
mean 213k context per turn. Threads above 300k context accounted for 47% of spend; the top 6 threads
for 65%. Most reruns came from bugs a 1-batch smoke test would catch, and from red-team audits
that ran *after* sweeps instead of before. These rules exist to stop that.

All tools below are stdlib-only `ccbg` subcommands; run them with system `python3 -m ccbg ...`
(no torch import). ML scripts themselves run with `.venv/bin/python` (the tools pick it automatically). **Do not run plain `uv sync`**, as it can overwrite ROCm `torch` with PyPI CUDA wheels.

## 1. Session hygiene (biggest lever)

1. **Start from files, not history.** First command in any CCBG conversation:
   `python3 -m ccbg status` (reads `docs/STATUS.md`, ~2–4k tokens). Do not grep old transcripts
   or re-read reports unless STATUS points you there.
2. **One conversation per milestone** (one experiment design, one implementation, one sweep, one
   paper sync). When the work changes topic, finish with a handoff (below) and tell the user
   to open a fresh conversation — don't carry 300k of stale context into the next topic.
3. **Context budget ~150k.** If a turn shows context above ~200k, stop adding: write the handoff, then
   suggest `/compact` or a fresh conversation. Never fork a side Q&A off a big thread. Answer it in a
   fresh, cheap conversation.
4. **Handoff at the end of every milestone:** edit the MANUAL block of `docs/STATUS.md`
   (claims with evidence file, open threads with pueue id / gcp run id / branch, next decisions,
   ≤10 lines of notes), then `python3 -m ccbg status --write`.
5. **Don't read big files whole.** Use `python3 -m ccbg context-pack` (module map, signatures,
   line numbers) or `python3 -m ccbg context-pack --symbol <regex>`, then `read_file` with a
   line range. CodeGraph (`codegraph explore`) works in the main checkout when `.codegraph/` exists.
6. **Subagent prompts include the context pack** (or its relevant section) plus the exact files and
   line ranges, the python interpreter, and the output contract. Merge "design" and "critique" into
   one subagent when possible.

## 2. Experiment lifecycle

```
design → red-team the protocol → smoke → cheap pilot → full sweep → short result audit → report → STATUS
```

1. **Design** (`docs/` spec): hypothesis, falsifier, matched controls/baselines, metrics,
   seeds, data (real vs synthetic), compute estimate. Start from the canonical recipe:
   `python3 -m ccbg recipe show canonical`; in code use `ccbg.recipes.add_recipe_args` /
   `resolve_recipe` and log `recipe.record()` into the result JSON.
2. **Red-team the protocol before writing GPU code**: run the design against
   [redteam_checklist.md](./redteam_checklist.md) (process-level) and
   `../ccbg-transformer-knowledge/references/redteam_checklist.md` (12 code-level failure modes).
   A separate auditor subagent (Neon/Carbon, read-only) is worth it here. Pre-run audits caught 19+
   blocking bugs for <4% of tokens, while post-sweep audits invalidated whole sweeps.
3. **Implement**, then `python3 -m ccbg recipe diff scripts/<exp>.py`. Every deviation from the
   canonical recipe must be intentional and recorded as an override.
4. **Smoke** (advisory, never blocks): `python3 -m ccbg smoke scripts/<exp>.py [-- reduced args]`
   (`--cpu` for a CPU check; `--gpu1` only when `pq status` shows GPU[1] idle). Every new
   script should have a `--smoke` flag that exercises **all** arms/eval branches on 1 batch.
   Use the reported wall time and RSS to size the full run.
5. **Cheap pilot first**: ~100 steps × 1 seed, with the matched control, on real data. Scale only
   what survives. The exp22 result (4-frame training beats norm-silence) came from this kind of pilot.
6. **Full sweep**: local GPU → `pq gpu -l <label> -- env HF_HOME=/mnt/storage/tadej/reasoning-core-cache/hf .venv/bin/python -u scripts/<exp>.py ...` (see global `compute-pueue` skill);
   cloud → `python3 -m ccbg gcp run ... --preflight-only` first, then launch with `--no-wait`.
   Checkpoint per arm/model so a TTL hit or preemption loses at most one arm.
7. **Result audit** (short): ≥3 seeds or an explicit single-seed caveat, exact tests for small n,
   no NaN/Inf (`ccbg results summary` flags them), baseline parity, figures regenerated from JSON.
8. **Report** in `docs/` + `reports/`, then update STATUS.

## 3. Waiting on long jobs (never poll from the agent)

- Local: `pq wait <id> --tail 40` (per global `compute-pueue` skill). Cloud: `python3 -m ccbg watch gcp:<run_id> --pull`.
  Any PID: `python3 -m ccbg watch pid:<pid> --log <file>`.
- Run it as **one** `run_command` with `WaitMsBeforeAsync=500` and `NotificationTimeoutSeconds` set to
  the expected runtime plus margin, then end the turn. You get woken once, with a compact summary
  (status, runtime, log tail, headline metrics of the result JSON).
- Do **not** use `schedule` timers, `sleep` loops, `manage_task status` loops, `tail -f`, or
  `rocm-smi` polling to watch jobs. Each wakeup re-sends the whole context. In the retrospective,
  15–30-minute timers at 200–400k context burned millions of tokens while saying "still running".
- If a heartbeat is truly needed (overnight `/goal`), make it a tiny separate conversation on a
  light model that only runs `pq status` / `ccbg status --auto-only`.
- Both `pq` and `ccbg queue` warn when a pueue group is **paused** (a queued task would never start).

## 4. GPU & cloud rules

- Use the global `pq` wrapper (`compute-pueue` skill): both GPUs are pooled in `gpus` (`parallel=2`,
  per-GPU `flock` + idle guard + `systemd-run` MemoryMax). Use `.venv/bin/python` and set
  `HF_HOME=/mnt/storage/tadej/reasoning-core-cache/hf` (and `TMPDIR=.../tmp`). Never launch directly
  on a GPU outside `pq`.
- No bfloat16 on ROCm gfx1030.
- Cloud: GPU (L4) for training/hook-heavy work; no long fp32 training on CPU VMs; avoid TPU/XLA for
  variable-length PyTorch hook code. Pass `--hf-model` for every model; keep data the job needs
  under `scripts/` (only `ccbg/`, `scripts/`, `pyproject.toml` are uploaded). `--preflight-only`
  checks all of this. See the `ccbg-cli-gcp` skill.

## 5. Model and mode choice

- **Neon/Carbon high + plan mode:** experiment design, red-team audits, root-cause analysis.
- **Helium medium / Flash:** merges, git chores, site/HTML/CSS, PDF/LaTeX sync, figure regeneration,
  doc updates, status checks, log reading.
- Don't enter plan mode for ≤3-file edits, config tweaks, commits or retries.
- Browser automation for Colab is expensive (DOM snapshots ran to thousands of lines). Prefer
  `ccbg gcp` or Drive-based logs.

## 6. Claims & presentation discipline

- No site, X thread, paper figure or rename until the claim has passed the result audit.
  Names stay frozen during a campaign; the BLB→CCB→CCBG renames cascaded through code, docs
  and running swarm tasks.
- One paper source (LaTeX) and one numbers source (`paper/data/paper_metrics_snapshot.json`,
  `build_snapshot.py`). Don't hand-maintain parallel HTML/PDF copies.
- Every new BibTeX entry: `python3 -m ccbg lint-bib` must report OK (it caught nothing in time
  last campaign because it didn't exist; 9+ fabricated citations reached the draft).

## 7. Quick reference

| Need | Command |
|---|---|
| Where are we? | `python3 -m ccbg status` |
| Code map / one symbol | `python3 -m ccbg context-pack [--symbol NAME]` |
| Canonical hyper-params / drift | `python3 -m ccbg recipe show` · `recipe diff scripts/x.py` |
| Pre-flight a script | `python3 -m ccbg smoke scripts/x.py [-- args]` |
| Queue GPU job / list / wait | `pq gpu -l L -- env HF_HOME=/mnt/storage/tadej/reasoning-core-cache/hf .venv/bin/python -u scripts/x.py ...` · `pq status` · `pq wait ID` |
| Wait for cloud run | `python3 -m ccbg watch gcp:RUN --pull` |
| Read results | `python3 -m ccbg results summary F.json` · `results compare A.json B.json` |
| Verify citations | `python3 -m ccbg lint-bib` |
