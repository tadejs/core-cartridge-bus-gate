"""Agent-efficiency developer tools for the CCBG repo (stdlib only, no torch import).

Subcommands registered on the main `ccbg` CLI:
  smoke, queue, watch, results, status, context-pack, lint-bib, recipe

Design goals (from the 2026-12-29 token retrospective):
  * catch script bugs in a 1-batch smoke run before long GPU/cloud sweeps,
  * let a shell process (not an LLM agent) wait for long jobs and return one compact summary,
  * keep project state in files (docs/STATUS.md) instead of long chat contexts,
  * give subagents a compact code map instead of re-reading 2,000-line files,
  * pin a canonical training recipe to stop silent hyper-parameter drift.
"""
