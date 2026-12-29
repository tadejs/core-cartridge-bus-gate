# Archived Reports

Historical, iterative, smoke, or superseded reports moved here via `git mv` to keep `reports/` focused on active canonical outputs.

## What was archived
- `FINAL_REPORT.md` — Early pre-exp17 summary report.
- `exp01_*`, `exp02_*`, `exp03_*`, `exp03b_*`, `exp03c_*`, `exp03d_*`, `exp04_*`, `exp05_*` — Early baseline, formalism comparison, transplant iteration, cross-model validation, and ontology DAS reports.
- `exp06_circuit_library_*` — v1 Battery A circuit library runs and `iter1` (superseded by `reports/exp06_v2_circuit_library_*.json`).
- `exp07_spliced_uncertainty_qwen25_05b_iter{1,2,3}.json` — Intermediate v1 Battery B iterations (the final v1 JSONs remain in `reports/` because `tests/test_site_integrity.py` asserts their paths; v2 lives at `reports/exp07_v2_*.json`).
- `exp10_cartridge_capacity_*` — v1 cartridge capacity runs (superseded by `reports/exp10_v2_cartridge_capacity_*.json`).
- `exp22_smoke_qwen05b.json` — Smoke test output for exp22.

## Kept at top level (referenced by active tests/code)
- `reports/exp07_spliced_uncertainty_qwen25_05b.json` and `reports/exp07_spliced_uncertainty_smollm2_1p7b.json` — asserted by `tests/test_site_integrity.py:96`.
- `reports/artifacts/` — contains `exp06_v2_*` (active) and `exp06_*` (loaded by `scripts/run_redteam_falsification.py:265`).
