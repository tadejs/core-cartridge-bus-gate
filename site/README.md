# BLB Theory Static Web Explainer (`site/`)

A **zero-build, immediately publishable** static web presentation of **Backbone–Library–Bus (BLB) Theory** for AI engineering and mechanistic interpretability readers.

> **Current Status:** `Preliminary — v2 GPU validation in progress`  
> Grounded strictly in verified repository experiments (`exp01`–`exp05`, Battery A `exp06`, Battery B `exp07`), Carbon's 4 unpatched red-team falsification probes (`reports/redteam_falsification_*.json`), the `rcore` CLI, and the `examples/` suite. Pending `exp06_v2`, `exp07_v2`, `exp08`, and 3rd-family scaling slots are explicitly tagged via `site/data/metrics.json`.

---

## Directory Layout

```text
site/
├── index.html             # Progressive-disclosure explainer (7 stages + inline SVG + KaTeX math)
├── styles.css             # Responsive Distill-style editorial CSS (light & dark themes)
├── app.js                 # Vanilla ES6 widgets, metrics hydration, lightbox, copy helpers
├── data/
│   └── metrics.json       # Single source of truth for all verified numbers & pending v2 slots
├── assets/
│   └── figures/           # 15 verified PNG figures copied from reports/figures/ (exp01–exp07)
└── README.md              # This file
```

---

## Preview Locally (Zero Dependencies)

```bash
python3 -m http.server -d site 8000
# Open http://localhost:8000
```

> Note: Serving over HTTP (rather than double-clicking `file://`) allows `app.js` to fetch `data/metrics.json` cleanly without browser `file://` CORS restrictions.

---

## Deploy Directly (Zero Build Step)

- **GitHub Pages:** Set Pages source to the `site/` folder (or upload `site/` via `actions/upload-pages-artifact`).
- **Cloudflare Pages / Netlify / Vercel:** Set publish directory to `site` with empty build command.
- **Offline / Archival Use:** All core data, diagrams, figures, CSS, and interactive JS are self-contained inside `site/`. Only optional Google Fonts and KaTeX auto-render CDN scripts enhance typography/equations when online, with clean system font and readable LaTeX fallbacks when offline.

---

## Updating Metrics After v2 GPU Runs (`t13-explainer-website-build`)

To promote preliminary slots to final v2 numbers without rewriting HTML:
1. Copy any new verified PNGs into `site/assets/figures/`.
2. Update `site/data/metrics.json` (`meta.status`, `meta.status_label`, `pending_v2_validations`, `exp06_battery_a`, `exp07_battery_b`, `figures`).
3. Run the automated site integrity test suite:
   ```bash
   CUDA_VISIBLE_DEVICES="" /home/tadej/workspace/reasoning-core/.venv/bin/python -m pytest tests/test_site_integrity.py -v
   ```
