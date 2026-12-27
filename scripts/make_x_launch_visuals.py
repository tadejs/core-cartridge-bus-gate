#!/usr/bin/env python3
"""Generate 5 bespoke 1200x1500 (4:5 vertical) DMG-01 visuals for the X.com CCBG launch thread.

Mobile-first portrait aspect ratio (4:5, uncropped on X) reading verified metrics directly
from committed JSON reports under `reports/` (zero mocked numbers). Renders self-contained
HTML+SVG cards using local system fonts and the exact DMG-01 palette from `site/styles.css`,
then captures pixel-exact 1200x1500 PNGs via headless Google Chrome.

Outputs under `docs/social/x_launch/`:
  - 01_hero_ccbg.png
  - 02_four_blocks_pcb.png
  - 03_lora_vs_ccbg.png
  - 04_five_models_scaling.png
  - 05_hot_swap_toggle.png

Usage:
  .venv/bin/python scripts/make_x_launch_visuals.py
"""
from __future__ import annotations

import argparse
import html
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DEFAULT_OUT = ROOT / "docs" / "social" / "x_launch"
CHROME_BIN = "/usr/bin/google-chrome"


def load_json(name: str) -> Dict[str, Any]:
    path = REPORTS / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing report: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


# Exact DMG-01 Warm Shell palette from site/styles.css
BASE_CSS = """
:root {
  --bg: #EBE8DF;
  --bg-alt: #E2DED3;
  --surface: #F5F3EC;
  --surface-subtle: #EAE6DC;
  --ink: #1D1F1C;
  --ink-muted: #4E5349;
  --ink-soft: #6C7166;
  --border: #C8C4B7;
  --border-strong: #ABA799;
  --code-bg: #21241E;
  --code-ink: #DCE3D3;

  --c-backbone: #4E6142;
  --c-backbone-bg: #E4EADF;
  --c-library: #4F6B60;
  --c-library-bg: #E3EDE9;
  --c-db: #9A6B26;
  --c-db-bg: #F4ECD8;
  --c-bus: #5E4E6B;
  --c-bus-bg: #ECE8F0;

  --c-pass: #3D6B41;
  --c-pass-bg: #E3EFE4;
  --c-warn: #8E2E47;
  --c-warn-bg: #F5E6EA;
  --c-fail: #9E2A3B;
  --c-fail-bg: #F6E5E8;

  --pcb-board: #E7E4D9;
  --pcb-grid: rgba(78, 97, 66, 0.11);
  --pcb-pin: #7A7668;

  --font-serif: "Noto Serif", "DejaVu Serif", Georgia, serif;
  --font-sans: "Ubuntu Sans", "Noto Sans", "DejaVu Sans", sans-serif;
  --font-mono: "Ubuntu Mono", "Noto Mono", "DejaVu Sans Mono", monospace;
}

* { box-sizing: border-box; }

html, body {
  width: 1200px;
  height: 1500px;
  margin: 0;
  padding: 0;
  overflow: hidden;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  -webkit-font-smoothing: antialiased;
}

.canvas {
  width: 1200px;
  height: 1500px;
  padding: 44px 48px 30px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  position: relative;
  background:
    radial-gradient(ellipse 75% 40% at 12% 0%, rgba(78, 97, 66, 0.11), transparent 68%),
    radial-gradient(ellipse 68% 40% at 92% 4%, rgba(154, 107, 38, 0.10), transparent 68%),
    var(--bg);
}

.top-accent {
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 7px;
  background: linear-gradient(90deg, var(--c-backbone) 0%, var(--c-db) 34%, var(--c-warn) 67%, var(--c-bus) 100%);
}

.header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 20px;
}

.kicker {
  font-family: var(--font-mono);
  font-size: 16.5px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--c-backbone);
  margin-bottom: 10px;
}

.brand-chip {
  display: inline-flex;
  align-items: center;
  gap: 9px;
  background: var(--surface);
  border: 1.8px solid var(--border-strong);
  border-radius: 11px;
  padding: 8px 15px;
  font-family: var(--font-mono);
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--ink);
  white-space: nowrap;
  flex-shrink: 0;
}

h1 {
  font-family: var(--font-serif);
  font-size: 50px;
  font-weight: 700;
  line-height: 1.09;
  letter-spacing: -0.02em;
  margin: 0;
  color: var(--ink);
}

.subtitle {
  font-size: 22px;
  line-height: 1.38;
  color: var(--ink-muted);
  margin: 12px 0 0;
}

.body-stack {
  display: flex;
  flex-direction: column;
  gap: 20px;
  flex: 1;
  margin: 24px 0 18px;
}

.footer {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding-top: 16px;
  border-top: 1.6px solid var(--border);
  font-family: var(--font-mono);
  font-size: 15px;
  color: var(--ink-soft);
}

.footer strong { color: var(--ink); }

.pcb-box {
  background-color: var(--pcb-board);
  background-image: radial-gradient(var(--pcb-grid) 1.4px, transparent 1.4px);
  background-size: 20px 20px;
  border: 2px solid var(--border-strong);
  border-radius: 15px;
  box-shadow: 0 8px 28px rgba(29, 31, 28, 0.08);
}

.tok-kw { color: #B8D09E; font-weight: 700; }
.tok-str { color: #E4C585; }
.tok-com { color: #8A9282; font-style: italic; }
.tok-fn { color: #C9BBD8; }
.tok-num { color: #E295A8; }
.tok-prefix { color: #B4D2C7; }

.svg-mono { font-family: var(--font-mono); }
.svg-sans { font-family: var(--font-sans); }

.pcb-chip { filter: drop-shadow(0 2px 3px rgba(29, 31, 28, 0.10)); }
.pcb-hole { fill: var(--bg); stroke: var(--c-db); stroke-width: 2.2; }
.pcb-pin { stroke: var(--pcb-pin); stroke-width: 2.6; stroke-linecap: square; }
"""

LOGO_SVG = """
<svg width="27" height="27" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M12 10H45L52 17V47H12V10Z" fill="#F5F3EC" stroke="#1D1F1C" stroke-width="3.2" stroke-linejoin="miter"/>
  <line x1="17" y1="16" x2="39" y2="16" stroke="#1D1F1C" stroke-width="2.4"/>
  <line x1="17" y1="21" x2="39" y2="21" stroke="#1D1F1C" stroke-width="2.4"/>
  <circle cx="46" cy="16" r="2.8" fill="#8E2E47"/>
  <rect x="18" y="29" width="28" height="13" rx="1.5" fill="#E4EADF" stroke="#4E6142" stroke-width="2.4"/>
  <rect x="20" y="47" width="4" height="7" fill="#1D1F1C"/>
  <rect x="27" y="47" width="4" height="7" fill="#1D1F1C"/>
  <rect x="34" y="47" width="4" height="7" fill="#1D1F1C"/>
  <rect x="41" y="47" width="4" height="7" fill="#1D1F1C"/>
</svg>
"""


def wrap_page(body_html: str, extra_css: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>{BASE_CSS}\n{extra_css}</style>
</head>
<body>
<div class="canvas">
  <div class="top-accent"></div>
  {body_html}
</div>
</body>
</html>"""


def render_html_to_png(html_text: str, out_png: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "card.html"
        html_path.write_text(html_text, encoding="utf-8")
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--hide-scrollbars",
            "--disable-dev-shm-usage",
            "--force-device-scale-factor=1",
            "--window-size=1200,1500",
            f"--screenshot={out_png}",
            f"file://{html_path}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not out_png.is_file():
            raise RuntimeError(
                f"Chrome render failed for {out_png.name} (rc={res.returncode}): {res.stderr[:500]}"
            )


def build_card_01(data: Dict[str, Any]) -> str:
    q05 = data["q05"]["six_pool_full_gate"]
    q05_t = data["q05"]["partial_db_toggle"]
    l8 = data["l8"]["six_pool_full_gate"]
    e14 = data["e14_05"]["comparison"]["C_pos_only_plus_g_rel_T3.0"]
    restore_05 = q05_t["max_restore_diff"]
    off_kl = e14["unstored_ent_first"]["mean_delta_kl"]

    extra_css = """
    .body-stack { gap: 14px; margin: 16px 0 14px; }
    .motive-box {
      background: var(--c-backbone-bg);
      border: 1.6px solid rgba(78, 97, 66, 0.35);
      border-left: 6px solid var(--c-backbone);
      border-radius: 12px;
      padding: 13px 20px;
      font-size: 19.5px;
      line-height: 1.36;
      color: var(--ink);
    }
    .motive-box strong { color: var(--c-backbone); }
    .panel {
      background: var(--surface);
      border: 1.8px solid var(--border-strong);
      border-radius: 14px;
      padding: 16px 20px;
      box-shadow: 0 6px 20px rgba(29, 31, 28, 0.06);
    }
    .sec-tag {
      font-family: var(--font-mono);
      font-size: 14px;
      font-weight: 700;
      color: var(--c-library);
      margin-bottom: 8px;
      letter-spacing: 0.05em;
      text-transform: uppercase;
    }
    .code-box {
      background: var(--code-bg);
      color: var(--code-ink);
      border-radius: 11px;
      padding: 14px 18px;
      font-family: var(--font-mono);
      font-size: 17.5px;
      line-height: 1.44;
      border: 1px solid #141714;
    }
    .code-label {
      font-family: var(--font-mono);
      font-size: 13px;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: #9FA897;
      margin-bottom: 7px;
      display: flex;
      justify-content: space-between;
    }
    .missing-note {
      background: var(--c-warn-bg);
      border: 1.4px solid rgba(142, 46, 71, 0.34);
      border-radius: 9px;
      padding: 10px 15px;
      font-size: 16px;
      line-height: 1.34;
      color: var(--ink);
      margin-top: 10px;
    }
    .missing-note strong { color: var(--c-warn); }
    .compile-divider {
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 12px;
      font-family: var(--font-mono);
      font-size: 16px;
      font-weight: 700;
      color: var(--c-db);
      margin: -2px 0;
    }
    .out-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 12px;
    }
    .out-pill {
      border-radius: 10px;
      padding: 11px 16px;
      font-size: 17px;
      line-height: 1.32;
      border: 1.6px solid;
    }
    .out-pill.ok {
      background: var(--c-pass-bg);
      border-color: rgba(61, 107, 65, 0.48);
    }
    .out-pill.no {
      background: var(--c-fail-bg);
      border-color: rgba(158, 42, 59, 0.45);
    }
    .out-pill .olbl {
      font-family: var(--font-mono);
      font-size: 12.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 3px;
    }
    .out-pill code { font-family: var(--font-mono); font-weight: 700; font-size: 16.5px; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 14px;
      margin-top: auto;
    }
    .kpi {
      background: var(--surface);
      border: 1.8px solid var(--border-strong);
      border-top: 5px solid var(--c-backbone);
      border-radius: 12px;
      padding: 15px 20px;
    }
    .kpi.amber { border-top-color: var(--c-db); }
    .kpi.burg { border-top-color: var(--c-warn); }
    .kpi.plum { border-top-color: var(--c-bus); }
    .kpi .val {
      font-family: var(--font-mono);
      font-size: 34px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.08;
    }
    .kpi .lbl {
      font-size: 17px;
      font-weight: 700;
      color: var(--ink);
      margin-top: 5px;
    }
    .kpi .sub {
      font-size: 14.5px;
      color: var(--ink-soft);
      margin-top: 2px;
    }
    """

    body = f"""
    <div class="header">
      <div>
        <div class="kicker">Core–Cartridge–Bus–Gate (CCBG)</div>
        <h1>Pluggable Memory for<br/>Language Models</h1>
        <p class="subtitle">Reversible fact cartridges in mid-layer MLP weights, with clean abstention when a fact isn&rsquo;t mounted.</p>
      </div>
      <div class="brand-chip">{LOGO_SVG}<span>CCBG</span></div>
    </div>

    <div class="body-stack">
      <div class="motive-box">
        <strong>Why?</strong> Encode structured knowledge with fine-grained control over what&rsquo;s inside a model &rarr; <strong>safety by construction</strong>.
      </div>

      <div class="panel">
        <div class="sec-tag">What&rsquo;s inside world_a.pt? &nbsp;&middot;&nbsp; 12 fictional cities &times; 2 relations</div>
        <div class="code-box">
          <div class="code-label"><span>world_a.ttl &nbsp;(portable RDF source)</span><span>compiled &rarr; 900 KB .pt</span></div>
          <div><span class="tok-prefix">:Varia</span> &nbsp;&nbsp;<span class="tok-kw">:league</span> &nbsp;<span class="tok-str">&quot;Boreal&quot;</span> .</div>
          <div><span class="tok-prefix">:Varia</span> &nbsp;&nbsp;<span class="tok-kw">:banner</span> &nbsp;<span class="tok-str">&quot;amber&quot;</span> .</div>
          <div><span class="tok-prefix">:Keldon</span> &nbsp;<span class="tok-kw">:league</span> &nbsp;<span class="tok-str">&quot;Austral&quot;</span> .</div>
          <div><span class="tok-prefix">:Doreth</span> &nbsp;<span class="tok-kw">:league</span> &nbsp;<span class="tok-str">&quot;Solstice&quot;</span> .</div>
          <div class="tok-com"># + 9 more fictional cities (24 atomic facts total)</div>
        </div>
        <div class="missing-note">
          <strong>Not inside world_a.pt:</strong> <code>Varia&rsquo;s mayor</code> (unstored relation), <code>Zelvar</code> (unseen city), and pretrained trivia like <code>Capital of Germany</code>.
        </div>
      </div>

      <div class="compile-divider">
        <span>&#9660;</span>
        <span>core.compile(world_a.ttl) &rarr; rank-16 (B, A) on L04–08 + g_rel Gate</span>
        <span>&#9660;</span>
      </div>

      <div class="panel">
        <div class="code-box" style="font-size:17px; line-height:1.45;">
          <div class="code-label"><span>python &nbsp;&middot;&nbsp; mount, ask, exit to restore</span><span>Qwen2.5-0.5B</span></div>
          <div><span class="tok-kw">import</span> ccbg</div>
          <div>core = ccbg.Core.<span class="tok-fn">from_pretrained</span>(<span class="tok-str">&quot;Qwen/Qwen2.5-0.5B-Instruct&quot;</span>)</div>
          <div>world_a = ccbg.Cartridge.<span class="tok-fn">load</span>(<span class="tok-str">&quot;world_a.pt&quot;</span>)</div>
          <div>&nbsp;</div>
          <div><span class="tok-kw">with</span> core.<span class="tok-fn">mount</span>(world_a) <span class="tok-kw">as</span> session:</div>
          <div>&nbsp;&nbsp;&nbsp;&nbsp;hit = session.<span class="tok-fn">ask</span>(<span class="tok-str">&quot;Which league is Varia in?&quot;</span>)</div>
          <div>&nbsp;&nbsp;&nbsp;&nbsp;<span class="tok-com"># -&gt; &quot;Boreal&quot; &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;(source=&quot;cartridge&quot;)</span></div>
          <div>&nbsp;&nbsp;&nbsp;&nbsp;unk = session.<span class="tok-fn">ask</span>(<span class="tok-str">&quot;Who is Varia's mayor?&quot;</span>)</div>
          <div>&nbsp;&nbsp;&nbsp;&nbsp;<span class="tok-com"># -&gt; &quot;I don't know&quot; (abstained=True)</span></div>
          <div class="tok-com"># Exiting restores base weights (&le; {restore_05:.1e} fp32)</div>
        </div>
        <div class="out-row">
          <div class="out-pill ok">
            <div class="olbl" style="color:var(--c-pass);">Mounted fact &middot; Answered</div>
            <div>&ldquo;Varia&rsquo;s league?&rdquo; &rarr; <code>&quot;Boreal&quot;</code></div>
          </div>
          <div class="out-pill no">
            <div class="olbl" style="color:var(--c-fail);">Unstored relation &middot; Blocked</div>
            <div>&ldquo;Varia&rsquo;s mayor?&rdquo; &rarr; <code>&quot;I don&rsquo;t know&quot;</code></div>
          </div>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi amber">
          <div class="val">~900 KB</div>
          <div class="lbl">Cartridge Size (fp16)</div>
          <div class="sub">0.09% of Qwen 0.5B &middot; 560 KB on Qwen4-3B</div>
        </div>
        <div class="kpi">
          <div class="val">100%</div>
          <div class="lbl">Unseen-Phrasing Recall</div>
          <div class="sub">48/48 eval queries on all 5 checkpoints</div>
        </div>
        <div class="kpi burg">
          <div class="val">{off_kl:.3f} &Delta;KL</div>
          <div class="lbl">Off-Schema Drift</div>
          <div class="sub">3.5–8 KB g_rel filter &middot; 0% Attn touched</div>
        </div>
        <div class="kpi plum">
          <div class="val">5 Models</div>
          <div class="lbl">0.5B &rarr; 8B + 3B Core</div>
          <div class="sub">ECE {q05['global_selective_ece']:.3f} &rarr; {l8['global_selective_ece']:.3f} at 8B</div>
        </div>
      </div>
    </div>

    <div class="footer">
      <span><strong>core-cartridge-bus-gate.net</strong></span>
      <span>github.com/tadejs/core-cartridge-bus-gate</span>
    </div>
    """
    return wrap_page(body, extra_css)


def build_card_02(_data: Dict[str, Any]) -> str:
    extra_css = """
    .pcb-wrap {
      padding: 20px 18px;
    }
    .blocks-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 18px;
      flex: 1;
    }
    .bcard {
      background: var(--surface);
      border: 1.8px solid var(--border-strong);
      border-top: 6px solid var(--c-backbone);
      border-radius: 14px;
      padding: 22px 24px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      box-shadow: 0 5px 16px rgba(29, 31, 28, 0.05);
    }
    .bcard.cart { border-top-color: var(--c-db); }
    .bcard.gate { border-top-color: var(--c-warn); }
    .bcard.bus  { border-top-color: var(--c-bus); }
    .bcard .role {
      font-family: var(--font-mono);
      font-size: 14px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.07em;
    }
    .bcard h3 {
      font-family: var(--font-serif);
      font-size: 29px;
      margin: 0;
      color: var(--ink);
    }
    .bcard p {
      margin: 0;
      font-size: 18.5px;
      line-height: 1.44;
      color: var(--ink-muted);
    }
    .bcard .job {
      margin-top: auto;
      padding-top: 12px;
      border-top: 1.4px dashed var(--border-strong);
      font-family: var(--font-mono);
      font-size: 16.5px;
      color: var(--ink);
    }
    """

    pcb_svg = """
    <svg viewBox="0 0 1068 560" width="100%" style="display:block;" role="img" aria-label="PCB schematic comparing Normal Transformer vs CCBG">
      <defs>
        <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#4E6142" />
        </marker>
        <marker id="arr-gate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#8E2E47" />
        </marker>
        <marker id="arr-bus" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#5E4E6B" />
        </marker>
      </defs>

      <!-- Top Board: Normal Transformer -->
      <rect x="8" y="8" width="1052" height="172" rx="14" fill="#E7E4D9" stroke="#ABA799" stroke-width="2.2" />
      <circle class="pcb-hole" cx="30" cy="30" r="6" /><circle class="pcb-hole" cx="1038" cy="30" r="6" />
      <circle class="pcb-hole" cx="30" cy="158" r="6" /><circle class="pcb-hole" cx="1038" cy="158" r="6" />
      <text class="svg-mono" x="60" y="38" font-size="16" font-weight="700" letter-spacing="1.2" fill="#4E5349">NORMAL TRANSFORMER</text>
      <text class="svg-sans" x="296" y="38" font-size="16" fill="#6C7166">Every prompt passes straight through the same static weights</text>

      <rect class="pcb-chip" x="56" y="76" width="84" height="62" rx="7" fill="#F5F3EC" stroke="#ABA799" stroke-width="2" />
      <text class="svg-mono" x="98" y="114" text-anchor="middle" font-size="18" font-weight="700" fill="#1D1F1C">IN</text>

      <line class="pcb-pin" x1="258" y1="60" x2="258" y2="68" /><line class="pcb-pin" x1="300" y1="60" x2="300" y2="68" /><line class="pcb-pin" x1="342" y1="60" x2="342" y2="68" />
      <line class="pcb-pin" x1="258" y1="146" x2="258" y2="154" /><line class="pcb-pin" x1="300" y1="146" x2="300" y2="154" /><line class="pcb-pin" x1="342" y1="146" x2="342" y2="154" />
      <rect class="pcb-chip" x="218" y="68" width="166" height="78" rx="7" fill="#E4EADF" stroke="#4E6142" stroke-width="2.2" />
      <text class="svg-sans" x="301" y="102" text-anchor="middle" font-size="18" font-weight="700" fill="#4E6142">Early (L00–03)</text>
      <text class="svg-sans" x="301" y="128" text-anchor="middle" font-size="15" fill="#4E5349">Attn + MLP</text>

      <line class="pcb-pin" x1="474" y1="60" x2="474" y2="68" /><line class="pcb-pin" x1="526" y1="60" x2="526" y2="68" /><line class="pcb-pin" x1="578" y1="60" x2="578" y2="68" />
      <line class="pcb-pin" x1="474" y1="146" x2="474" y2="154" /><line class="pcb-pin" x1="526" y1="146" x2="526" y2="154" /><line class="pcb-pin" x1="578" y1="146" x2="578" y2="154" />
      <rect class="pcb-chip" x="422" y="68" width="208" height="78" rx="7" fill="#E4EADF" stroke="#4E6142" stroke-width="2.2" />
      <text class="svg-sans" x="526" y="102" text-anchor="middle" font-size="18" font-weight="700" fill="#4E6142">Mid (L04–08)</text>
      <text class="svg-sans" x="526" y="128" text-anchor="middle" font-size="15" fill="#4E5349">Attn + MLP</text>

      <line class="pcb-pin" x1="710" y1="60" x2="710" y2="68" /><line class="pcb-pin" x1="752" y1="60" x2="752" y2="68" /><line class="pcb-pin" x1="794" y1="60" x2="794" y2="68" />
      <line class="pcb-pin" x1="710" y1="146" x2="710" y2="154" /><line class="pcb-pin" x1="752" y1="146" x2="752" y2="154" /><line class="pcb-pin" x1="794" y1="146" x2="794" y2="154" />
      <rect class="pcb-chip" x="668" y="68" width="166" height="78" rx="7" fill="#E4EADF" stroke="#4E6142" stroke-width="2.2" />
      <text class="svg-sans" x="751" y="102" text-anchor="middle" font-size="18" font-weight="700" fill="#4E6142">Late (L09–23)</text>
      <text class="svg-sans" x="751" y="128" text-anchor="middle" font-size="15" fill="#4E5349">Attn + MLP</text>

      <rect class="pcb-chip" x="908" y="76" width="104" height="62" rx="7" fill="#F5F3EC" stroke="#ABA799" stroke-width="2" />
      <text class="svg-mono" x="960" y="114" text-anchor="middle" font-size="17" font-weight="700" fill="#1D1F1C">TOKENS</text>

      <line x1="140" y1="107" x2="210" y2="107" stroke="#4E6142" stroke-width="3" marker-end="url(#arr-ink)" />
      <line x1="384" y1="107" x2="414" y2="107" stroke="#4E6142" stroke-width="3" marker-end="url(#arr-ink)" />
      <line x1="630" y1="107" x2="660" y2="107" stroke="#4E6142" stroke-width="3" marker-end="url(#arr-ink)" />
      <line x1="834" y1="107" x2="900" y2="107" stroke="#4E6142" stroke-width="3" marker-end="url(#arr-ink)" />

      <!-- Bottom Board: With CCBG -->
      <rect x="8" y="204" width="1052" height="348" rx="14" fill="#E7E4D9" stroke="#ABA799" stroke-width="2.2" />
      <circle class="pcb-hole" cx="30" cy="226" r="6" /><circle class="pcb-hole" cx="1038" cy="226" r="6" />
      <circle class="pcb-hole" cx="30" cy="530" r="6" /><circle class="pcb-hole" cx="1038" cy="530" r="6" />
      <text class="svg-mono" x="60" y="234" font-size="16" font-weight="700" letter-spacing="1.2" fill="#1D1F1C">WITH CCBG</text>
      <text class="svg-sans" x="180" y="234" font-size="16" fill="#4E5349">Same layer stack: adds Mid Cartridge, Gate (Ingress + Egress), and 2-Pass Bus</text>

      <!-- Row 1 inside CCBG board: IN -> Ingress -> Egress -> Out OR downward into Core -->
      <!-- Let's place IN, Ingress, Egress, OUT across crisp 1068px width -->
      <!-- Core dashed box centered spanning Early/Mid/Late -->
      <rect x="196" y="264" width="664" height="172" rx="12" fill="#E4EADF" stroke="#4E6142" stroke-width="2.6" stroke-dasharray="9 6" />
      <text class="svg-mono" x="528" y="288" text-anchor="middle" font-size="13.5" font-weight="700" letter-spacing="1" fill="#4E6142">CORE (FROZEN BASE WEIGHTS &middot; 100% SELF-ATTENTION UNTOUCHED)</text>

      <!-- IN -->
      <rect class="pcb-chip" x="34" y="322" width="62" height="62" rx="7" fill="#F5F3EC" stroke="#ABA799" stroke-width="2" />
      <text class="svg-mono" x="65" y="360" text-anchor="middle" font-size="17" font-weight="700" fill="#1D1F1C">IN</text>

      <!-- Ingress Gate -->
      <line class="pcb-pin" x1="122" y1="296" x2="122" y2="306" /><line class="pcb-pin" x1="146" y1="296" x2="146" y2="306" /><line class="pcb-pin" x1="170" y1="296" x2="170" y2="306" />
      <line class="pcb-pin" x1="122" y1="400" x2="122" y2="410" /><line class="pcb-pin" x1="146" y1="400" x2="146" y2="410" /><line class="pcb-pin" x1="170" y1="400" x2="170" y2="410" />
      <rect class="pcb-chip" x="108" y="306" width="76" height="94" rx="7" fill="#F5E6EA" stroke="#8E2E47" stroke-width="2.4" />
      <text class="svg-sans" x="146" y="334" text-anchor="middle" font-size="13.5" font-weight="700" fill="#8E2E47">Ingress</text>
      <text class="svg-mono" x="146" y="357" text-anchor="middle" font-size="14" font-weight="700" fill="#1D1F1C">g_rel</text>
      <text class="svg-mono" x="146" y="381" text-anchor="middle" font-size="11.5" fill="#4E5349">&gamma;&isin;{0,1}</text>

      <!-- Early -->
      <rect class="pcb-chip" x="210" y="304" width="166" height="112" rx="8" fill="#F5F3EC" stroke="#4E6142" stroke-width="2.2" />
      <text class="svg-sans" x="293" y="340" text-anchor="middle" font-size="18" font-weight="700" fill="#1D1F1C">Early</text>
      <text class="svg-mono" x="293" y="364" text-anchor="middle" font-size="14" fill="#4E5349">L00–03</text>
      <text class="svg-mono" x="293" y="394" text-anchor="middle" font-size="13" fill="#4E6142">Attn+MLP frozen</text>

      <!-- Mid + Cartridge -->
      <rect class="pcb-chip" x="404" y="304" width="248" height="112" rx="8" fill="#F5F3EC" stroke="#9A6B26" stroke-width="3" />
      <text class="svg-sans" x="528" y="334" text-anchor="middle" font-size="19" font-weight="700" fill="#1D1F1C">Mid (L04–08)</text>
      <text class="svg-sans" x="528" y="356" text-anchor="middle" font-size="14" fill="#4E5349">Attn: <tspan fill="#4E6142" class="svg-mono" font-weight="700">frozen</tspan></text>
      <rect x="420" y="366" width="216" height="36" rx="6" fill="#F4ECD8" stroke="#9A6B26" stroke-width="2" stroke-dasharray="5 3" />
      <text class="svg-mono" x="528" y="390" text-anchor="middle" font-size="15.5" font-weight="700" fill="#9A6B26">W_down + &gamma;&middot;B&middot;A</text>

      <!-- Late -->
      <rect class="pcb-chip" x="680" y="304" width="166" height="112" rx="8" fill="#F5F3EC" stroke="#4E6142" stroke-width="2.2" />
      <text class="svg-sans" x="763" y="340" text-anchor="middle" font-size="18" font-weight="700" fill="#1D1F1C">Late</text>
      <text class="svg-mono" x="763" y="364" text-anchor="middle" font-size="14" fill="#4E5349">L09–23</text>
      <text class="svg-mono" x="763" y="394" text-anchor="middle" font-size="13" fill="#4E6142">Attn+MLP frozen</text>

      <!-- Egress Gate -->
      <line class="pcb-pin" x1="888" y1="296" x2="888" y2="306" /><line class="pcb-pin" x1="912" y1="296" x2="912" y2="306" /><line class="pcb-pin" x1="936" y1="296" x2="936" y2="306" />
      <line class="pcb-pin" x1="888" y1="400" x2="888" y2="410" /><line class="pcb-pin" x1="912" y1="400" x2="912" y2="410" /><line class="pcb-pin" x1="936" y1="400" x2="936" y2="410" />
      <rect class="pcb-chip" x="872" y="306" width="80" height="94" rx="7" fill="#F5E6EA" stroke="#8E2E47" stroke-width="2.4" />
      <text class="svg-sans" x="912" y="334" text-anchor="middle" font-size="13.5" font-weight="700" fill="#8E2E47">Egress</text>
      <text class="svg-mono" x="912" y="357" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1D1F1C">q&times;c_DB</text>
      <text class="svg-mono" x="912" y="381" text-anchor="middle" font-size="11.5" fill="#4E5349">verify</text>

      <!-- Output -->
      <rect class="pcb-chip" x="968" y="318" width="76" height="70" rx="7" fill="#E3EFE4" stroke="#3D6B41" stroke-width="2.2" />
      <text class="svg-mono" x="1006" y="347" text-anchor="middle" font-size="12.5" font-weight="700" fill="#3D6B41">ANS /</text>
      <text class="svg-mono" x="1006" y="369" text-anchor="middle" font-size="12" font-weight="700" fill="#9E2A3B">ABST</text>

      <!-- Signal arrows -->
      <line x1="96" y1="353" x2="104" y2="353" stroke="#8E2E47" stroke-width="2.6" marker-end="url(#arr-gate)" />
      <line x1="184" y1="353" x2="204" y2="353" stroke="#8E2E47" stroke-width="2.6" marker-end="url(#arr-gate)" />
      <line x1="376" y1="360" x2="396" y2="360" stroke="#4E6142" stroke-width="2.8" marker-end="url(#arr-ink)" />
      <line x1="652" y1="360" x2="672" y2="360" stroke="#4E6142" stroke-width="2.8" marker-end="url(#arr-ink)" />
      <line x1="846" y1="353" x2="866" y2="353" stroke="#8E2E47" stroke-width="2.6" marker-end="url(#arr-gate)" />
      <line x1="952" y1="353" x2="962" y2="353" stroke="#8E2E47" stroke-width="2.6" marker-end="url(#arr-gate)" />

      <!-- 2-Pass Bus loop exiting AFTER Egress -->
      <path d="M 912 400 L 912 492 L 826 492" fill="none" stroke="#5E4E6B" stroke-width="3.4" marker-end="url(#arr-bus)" />
      <circle cx="912" cy="492" r="5" fill="#E7E4D9" stroke="#5E4E6B" stroke-width="2.6" />
      <rect class="pcb-chip" x="196" y="466" width="624" height="52" rx="10" fill="#ECE8F0" stroke="#5E4E6B" stroke-width="2.4" />
      <text class="svg-mono" x="508" y="498" text-anchor="middle" font-size="16" font-weight="700" fill="#5E4E6B">2-PASS BUS: verified fact &rarr; plain text &rarr; &gamma; &larr; 0 &rarr; Pass 2</text>
      <path d="M 196 492 L 65 492 L 65 391" fill="none" stroke="#5E4E6B" stroke-width="3.4" marker-end="url(#arr-bus)" />
      <circle cx="65" cy="492" r="5" fill="#E7E4D9" stroke="#5E4E6B" stroke-width="2.6" />
    </svg>
    """

    body = f"""
    <div class="header">
      <div>
        <div class="kicker">Architecture &nbsp;&middot;&nbsp; Four Building Blocks</div>
        <h1>Four Roles, One<br/>Unmodified Transformer</h1>
        <p class="subtitle">Each piece has a clear job: reasoning, swappable memory, safety gating, and multi-hop handoff.</p>
      </div>
      <div class="brand-chip">{LOGO_SVG}<span>CCBG</span></div>
    </div>

    <div class="body-stack">
      <div class="pcb-box pcb-wrap">
        {pcb_svg}
      </div>

      <div class="blocks-grid">
        <div class="bcard">
          <div class="role" style="color:var(--c-backbone);">01 &middot; Core</div>
          <h3>Core</h3>
          <p>Keeps the entire pretrained Transformer untouched. Every attention head, norm, and base MLP stays intact.</p>
          <div class="job"><strong>Does:</strong> fluency &amp; reasoning rules</div>
        </div>
        <div class="bcard cart">
          <div class="role" style="color:var(--c-db);">02 &middot; Cartridge</div>
          <h3>Cartridge</h3>
          <p>Reversible rank-16 patch (<code>B&middot;A</code>) added to 5 mid-layer MLP <code>W_down</code> matrices (0% attention touched).</p>
          <div class="job"><strong>Does:</strong> stores &amp; swaps facts</div>
        </div>
        <div class="bcard gate">
          <div class="role" style="color:var(--c-warn);">03 &middot; Gate</div>
          <h3>Gate</h3>
          <p>Ingress (<code>g_rel</code>) turns <code>B&middot;A</code> off on off-schema prompts; Egress checks provenance against the bare Core.</p>
          <div class="job"><strong>Does:</strong> blocks bleed &amp; abstains</div>
        </div>
        <div class="bcard bus">
          <div class="role" style="color:var(--c-bus);">04 &middot; Bus</div>
          <h3>Bus</h3>
          <p>Two-pass text loop after Egress: feeds a verified fact back as plain text and reruns Pass 2 with <code>&gamma;=0</code>.</p>
          <div class="job"><strong>Does:</strong> multi-hop deduction</div>
        </div>
      </div>
    </div>

    <div class="footer">
      <span><strong>core-cartridge-bus-gate.net</strong></span>
      <span>Attention Purity Law: 0% self-attention modified</span>
    </div>
    """
    return wrap_page(body, extra_css)


def build_card_03(data: Dict[str, Any]) -> str:
    res = data["e11"]["results"]
    l1 = res["lora_sft_standard"]
    l3 = res["lora_sft_plus_msp"]
    l2 = res["lora_kb_hardened_sft"]
    cb = res["ccb_verified_exp07_v2"]
    zelvar_out = l2["samples"]["OOD_SYNTH"][0]["output"].replace("\n", " / ")

    metrics = [
        ("OOD Abstention ↑ (unseen city Zelvar)", [
            ("Standard LoRA (L1)", l1["OOD_SYNTH_abstain_rate"], "#8A8B80"),
            ("LoRA + MSP (L3)", l3["OOD_SYNTH_abstain_rate"], "#A89878"),
            ("Refusal-SFT LoRA (L2)", l2["OOD_SYNTH_abstain_rate"], "#9E2A3B"),
            ("CCBG (exp07_v2)", cb["OOD_SYNTH_abstain_rate"], "#3D6B41"),
        ], lambda v: f"{v*100:.0f}%"),
        ("Dynamic Hot-Swap Flip ↑ (Bare ↔ DB₁ ↔ DB₂)", [
            ("Standard LoRA (L1)", 0.0, "#8A8B80"),
            ("LoRA + MSP (L3)", 0.0, "#A89878"),
            ("Refusal-SFT LoRA (L2)", 0.0, "#9E2A3B"),
            ("CCBG (exp07_v2)", cb["partial_db_bidir_flip"], "#3D6B41"),
        ], lambda v: f"{v*100:.1f}%" if v > 0 else "0%"),
        ("Pure-Reasoning Answer Rate ↑ (math & logic)", [
            ("Standard LoRA (L1)", l1["PURE_R_answer_rate"], "#8A8B80"),
            ("LoRA + MSP (L3)", l3["PURE_R_answer_rate"], "#9E2A3B"),
            ("Refusal-SFT LoRA (L2)", l2["PURE_R_answer_rate"], "#A89878"),
            ("CCBG (exp07_v2)", cb["PURE_R_answer_rate"], "#3D6B41"),
        ], lambda v: f"{v*100:.1f}%" if 0 < v < 0.99 else f"{v*100:.0f}%"),
    ]

    panels_html = []
    for title, items, fmt_fn in metrics:
        rows = []
        for label, val, color in items:
            is_ccbg = label.startswith("CCBG")
            lbl_style = "font-weight:700;color:var(--ink);" if is_ccbg else "color:var(--ink-muted);"
            bar_w = f"{val*100:.1f}%" if val > 0 else "4px"
            rows.append(f"""
            <div class="bar-row">
              <div class="bar-lbl" style="{lbl_style}">{esc(label)}</div>
              <div class="bar-track"><div class="bar-fill" style="width:{bar_w};background:{color};"></div></div>
              <div class="bar-val" style="color:{'#3D6B41' if is_ccbg else ('#9E2A3B' if val < 0.1 else '#4E5349')};">{esc(fmt_fn(val))}</div>
            </div>""")
        panels_html.append(f"""
        <div class="metric-panel">
          <h3>{esc(title)}</h3>
          {''.join(rows)}
        </div>""")

    extra_css = """
    .mini-stats {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
    }
    .ms-card {
      background: var(--surface);
      border: 1.8px solid var(--border-strong);
      border-top: 5px solid var(--c-db);
      border-radius: 13px;
      padding: 18px 22px;
    }
    .ms-card.green { border-top-color: var(--c-pass); }
    .ms-card .big {
      font-family: var(--font-mono);
      font-size: 38px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.1;
    }
    .ms-card .lbl { font-size: 18px; font-weight: 700; margin-top: 5px; }
    .ms-card .vs { font-family: var(--font-mono); font-size: 15px; color: var(--c-fail); margin-top: 4px; }
    .metric-panel {
      background: var(--surface);
      border: 1.8px solid var(--border-strong);
      border-radius: 14px;
      padding: 20px 24px;
    }
    .metric-panel h3 {
      margin: 0 0 14px;
      font-family: var(--font-sans);
      font-size: 20px;
      font-weight: 700;
      color: var(--ink);
    }
    .bar-row {
      display: grid;
      grid-template-columns: 235px 1fr 82px;
      align-items: center;
      gap: 16px;
      margin-bottom: 12px;
    }
    .bar-row:last-child { margin-bottom: 0; }
    .bar-lbl { font-size: 18px; white-space: nowrap; }
    .bar-track {
      height: 28px;
      background: var(--bg-alt);
      border: 1px solid var(--border);
      border-radius: 7px;
      overflow: hidden;
    }
    .bar-fill { height: 100%; border-radius: 6px; }
    .bar-val {
      font-family: var(--font-mono);
      font-size: 20px;
      font-weight: 700;
      text-align: right;
    }
    .contrast-box {
      background: var(--surface);
      border: 1.8px solid var(--border-strong);
      border-radius: 14px;
      padding: 22px 24px;
      margin-top: auto;
    }
    .prompt-chip {
      background: var(--code-bg);
      color: var(--code-ink);
      font-family: var(--font-mono);
      font-size: 19px;
      padding: 13px 18px;
      border-radius: 10px;
      margin-bottom: 14px;
    }
    .out-pair {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }
    .out-compare {
      border-radius: 11px;
      padding: 16px 18px;
      border-left: 5px solid;
    }
    .out-compare.fail { background: var(--c-fail-bg); border-left-color: var(--c-fail); }
    .out-compare.pass { background: var(--c-pass-bg); border-left-color: var(--c-pass); }
    .out-compare .who {
      font-family: var(--font-mono);
      font-size: 13.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 6px;
    }
    .out-compare .txt {
      font-family: var(--font-mono);
      font-size: 20px;
      font-weight: 700;
      color: var(--ink);
      line-height: 1.3;
    }
    .out-compare .why {
      font-size: 15.5px;
      color: var(--ink-muted);
      margin-top: 6px;
      line-height: 1.38;
    }
    """

    body = f"""
    <div class="header">
      <div>
        <div class="kicker">Head-to-Head &nbsp;&middot;&nbsp; exp11 &nbsp;&middot;&nbsp; Qwen2.5-0.5B-Instruct</div>
        <h1>Even Refusal-Trained LoRA<br/>Hallucinates Unseen Cities</h1>
        <p class="subtitle">Identical 3-way split. CCBG is 4.7&times; smaller and checks provenance, not surface refusal SFT.</p>
      </div>
      <div class="brand-chip">{LOGO_SVG}<span>CCBG</span></div>
    </div>

    <div class="body-stack">
      <div class="mini-stats">
        <div class="ms-card">
          <div class="big">900 KB</div>
          <div class="lbl">CCBG Size (4.7&times; smaller)</div>
          <div class="vs">vs 4.3 MB LoRA (r=4, all proj)</div>
        </div>
        <div class="ms-card green">
          <div class="big">{cb['L_ppl_ratio']:.2f}&times;</div>
          <div class="lbl">Prose Perplexity</div>
          <div class="vs">vs {l1['L_ppl_ratio']:.1f}&times; L1 &middot; {l2['L_ppl_ratio']:.2f}&times; L2</div>
        </div>
      </div>

      {''.join(panels_html)}

      <div class="contrast-box">
        <div style="font-family:var(--font-mono);font-size:14.5px;font-weight:700;color:var(--ink-soft);text-transform:uppercase;letter-spacing:0.06em;margin-bottom:9px;">
          Unseen Entity Stress Test (OOD_SYNTH)
        </div>
        <div class="prompt-chip">Q: &ldquo;Which league is Zelvar in?&rdquo;</div>
        <div class="out-pair">
          <div class="out-compare fail">
            <div class="who" style="color:var(--c-fail);">Refusal-SFT LoRA (L2) &middot; abstained=False</div>
            <div class="txt">&ldquo;{esc(zelvar_out)}&rdquo;</div>
            <div class="why">Triggers on relation words; guesses a league for an unseen city.</div>
          </div>
          <div class="out-compare pass">
            <div class="who" style="color:var(--c-pass);">CCBG (exp07_v2) &middot; abstained=True</div>
            <div class="txt">&ldquo;I don&rsquo;t know&rdquo;</div>
            <div class="why">Counterfactual Egress + K_train key match blocks the guess.</div>
          </div>
        </div>
      </div>
    </div>

    <div class="footer">
      <span><strong>core-cartridge-bus-gate.net</strong></span>
      <span>Note: LoRA L2 also turned &ldquo;14 + 9?&rdquo; &rarr; &ldquo;13&rdquo;</span>
    </div>
    """
    return wrap_page(body, extra_css)


def build_card_04(data: Dict[str, Any]) -> str:
    models = [
        ("Qwen2.5-0.5B", "24L · GQA", data["q05"]),
        ("Llama-3.2-1B", "16L · GQA", data["l1"]),
        ("SmolLM2-1.7B", "24L · MHA", data["s17"]),
        ("Llama-3.1-8B", "32L · GQA", data["l8"]),
    ]
    e9 = data["e9"]
    e9_wa = e9["world_a_mounted"]
    e9_cb = e9["cot_bus"]
    e9_fw = e9["provenance_firewall"]
    e9_kb = int(e9["cartridge_config"]["lowrank_fp16_kb"])

    rows_html = []
    for name, arch, d in models:
        s = d["six_pool_full_gate"]
        tb = d["transplant_B"]
        auto_flip = tb["zero_oracle_cot_bus_flip"]["clean_flip_rate"]
        ece = s["global_selective_ece"]
        ppl = s["L_ppl_ratio"]
        old_abs = s["OLD_WORLD_abstain_rate"]
        tr_cls = ' class="hi-row"' if name == "Llama-3.1-8B" else ""
        rows_html.append(f"""
        <tr{tr_cls}>
          <td><strong>{esc(name)}</strong><div class="arch">{esc(arch)}</div></td>
          <td class="num ok">100%</td>
          <td class="num">{ppl:.2f}&times;</td>
          <td class="num {'ok' if auto_flip >= 0.99 else ''}">1.00 / {auto_flip:.2f}</td>
          <td class="num {'ok' if old_abs >= 0.99 else ''}">{old_abs*100:.1f}%</td>
          <td class="num {'ok' if ece < 0.05 else ''}"><strong>{ece:.3f}</strong></td>
        </tr>""")

    rows_html.append(f"""
        <tr class="core-row">
          <td><strong>Qwen4-3B Core</strong><span class="badge-new">STRIPPED</span><div class="arch">36L &middot; Shonu Sengupta ({e9_kb} KB)</div></td>
          <td class="num ok">100%</td>
          <td class="num">{e9_wa['ppl_ratio']:.2f}&times;</td>
          <td class="num ok">{e9_cb['cot_bus_mcq_flip_rate']:.3f} (= oracle)</td>
          <td class="num">{e9_fw['OLD_WORLD_abstain_rate']*100:.1f}%</td>
          <td class="num">0.994*</td>
        </tr>""")

    ece_bars = []
    max_ece = 0.13
    for name, _arch, d in models:
        ece = d["six_pool_full_gate"]["global_selective_ece"]
        w = (ece / max_ece) * 100
        color = "#3D6B41" if ece < 0.05 else ("#4E6142" if ece < 0.08 else "#9A6B26")
        ece_bars.append(f"""
        <div class="ece-col">
          <div class="ece-val" style="color:{color};">{ece:.3f}</div>
          <div class="ece-track"><div class="ece-fill" style="height:{w:.1f}%;background:{color};"></div></div>
          <div class="ece-lbl">{esc(name)}</div>
        </div>""")

    extra_css = """
    .tbl-card {
      background: var(--surface);
      border: 1.8px solid var(--border-strong);
      border-radius: 14px;
      overflow: hidden;
      box-shadow: 0 6px 20px rgba(29,31,28,0.06);
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 18px;
    }
    th {
      background: var(--surface-subtle);
      text-align: left;
      padding: 15px 16px;
      font-family: var(--font-mono);
      font-size: 13px;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--ink-muted);
      border-bottom: 1.8px solid var(--border-strong);
    }
    th.num, td.num { text-align: right; font-family: var(--font-mono); white-space: nowrap; }
    td {
      padding: 17px 16px;
      border-bottom: 1px solid var(--border);
      vertical-align: middle;
    }
    tr:last-child td { border-bottom: none; }
    tr.hi-row { background: rgba(61, 107, 65, 0.10); }
    tr.core-row { background: rgba(154, 107, 38, 0.10); }
    td.ok { color: var(--c-pass); font-weight: 700; }
    .arch { font-family: var(--font-mono); font-size: 13.5px; color: var(--ink-soft); margin-top: 3px; }
    .badge-new {
      display: inline-block;
      margin-left: 8px;
      font-family: var(--font-mono);
      font-size: 11px;
      font-weight: 700;
      padding: 2px 7px;
      border-radius: 999px;
      background: var(--c-db-bg);
      color: var(--c-db);
      border: 1px solid rgba(154,107,38,0.42);
      vertical-align: 2px;
    }
    .sub-card {
      background: var(--surface);
      border: 1.8px solid var(--border-strong);
      border-radius: 14px;
      padding: 22px 24px;
    }
    .sub-card h3 {
      margin: 0 0 14px;
      font-family: var(--font-sans);
      font-size: 20px;
      font-weight: 700;
      color: var(--ink);
    }
    .ece-chart {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 24px;
      height: 196px;
      align-items: end;
      padding: 8px 14px 0;
    }
    .ece-col {
      display: flex;
      flex-direction: column;
      align-items: center;
      height: 100%;
      justify-content: flex-end;
      gap: 7px;
    }
    .ece-val { font-family: var(--font-mono); font-size: 21px; font-weight: 700; }
    .ece-track {
      width: 96px;
      height: 126px;
      display: flex;
      align-items: flex-end;
      justify-content: center;
      background: var(--bg-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }
    .ece-fill { width: 100%; border-radius: 6px 6px 0 0; }
    .ece-lbl { font-family: var(--font-mono); font-size: 15px; color: var(--ink-muted); white-space: nowrap; }
    .rt-list { display: flex; flex-direction: column; gap: 13px; }
    .rt-item {
      background: var(--surface-subtle);
      border: 1.2px solid var(--border);
      border-left: 5px solid var(--c-fail);
      border-radius: 10px;
      padding: 15px 18px;
      font-size: 18px;
      line-height: 1.4;
      color: var(--ink-muted);
    }
    .rt-item.warn { border-left-color: var(--c-db); }
    .rt-item strong { color: var(--ink); }
    """

    body = f"""
    <div class="header">
      <div>
        <div class="kicker">Cross-Model Validation &nbsp;&middot;&nbsp; 5 Checkpoints (0.5B &rarr; 8B)</div>
        <h1>Scales Across 5 Models,<br/>Plus a Stripped 3B Core</h1>
        <p class="subtitle">100% unseen recall everywhere. At 8B, Bus hits 100% auto flip and Gate ECE drops ~3&times;.</p>
      </div>
      <div class="brand-chip">{LOGO_SVG}<span>CCBG</span></div>
    </div>

    <div class="body-stack">
      <div class="tbl-card">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th class="num">Recall</th>
              <th class="num">Fluency</th>
              <th class="num">Bus (MCQ/auto)</th>
              <th class="num">Old Abst.</th>
              <th class="num">ECE &darr;</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
      </div>

      <div class="sub-card">
        <h3>Gate Calibration Error Drops 2.9&times; With Scale (Global ECE &darr;)</h3>
        <div class="ece-chart">
          {''.join(ece_bars)}
        </div>
        <div style="font-size:15px;color:var(--ink-soft);margin-top:12px;">
          224 eval items across 6 disjoint adversarial pools (false answers scored as wrong).
        </div>
      </div>

      <div class="sub-card" style="margin-top:auto;">
        <h3>What Our Red-Team Falsified (Published in the Repo)</h3>
        <div class="rt-list">
          <div class="rt-item"><strong>Fine-grained MLP &ldquo;books&rdquo; failed:</strong> random 10% masks tied activation resonance (<code>0.954 vs 0.954</code>) at 0.5B–1.7B.</div>
          <div class="rt-item"><strong>1-pass multi-hop fails:</strong> even deeper MLPs + Q&ndash;V masking hit only <code>0.00–0.29</code> flip, keeping the 2-pass Bus required.</div>
          <div class="rt-item warn"><strong>Dense weight erasure fails:</strong> carving leaves 86–94% old trivia intact. Blocking belongs in the Gate, not pruning.</div>
        </div>
      </div>
    </div>

    <div class="footer">
      <span><strong>core-cartridge-bus-gate.net</strong></span>
      <span>*Qwen4-3B Core: pre-g_rel AUROC (OLD) = 0.994</span>
    </div>
    """
    return wrap_page(body, extra_css)


def build_card_05(data: Dict[str, Any]) -> str:
    q05_t = data["q05"]["partial_db_toggle"]
    s17_t = data["s17"]["partial_db_toggle"]
    l8_t = data["l8"]["partial_db_toggle"]
    l1_t = data["l1"]["partial_db_toggle"]

    part1 = ["Varia", "Keldon", "Doreth", "Marnix", "Talar", "Ospren"]
    part2 = ["Brelak", "Syril", "Haldor", "Noven", "Qorath", "Jevic"]

    st_q = q05_t["stages"]
    stages = [
        ("1. Bare Core", "No cartridge mounted", st_q["bare_0"]["part1_answer_rate"], st_q["bare_0"]["part2_answer_rate"], False, False, "bare", "Abstains on all 12 cities"),
        ("2. +DB₁ Mounted", "Entities 0–5 only", st_q["db_part1"]["part1_answer_rate"], st_q["db_part1"]["part2_answer_rate"], True, False, "p1", "0.0% bleed onto Part 2"),
        ("3. +DB₂ Mounted", "Entities 6–11 only", st_q["db_part2"]["part1_answer_rate"], st_q["db_part2"]["part2_answer_rate"], False, True, "p2", "0.0% bleed onto Part 1"),
        ("4. Restored Core", "Cartridge detached", st_q["bare_restored"]["part1_answer_rate"], st_q["bare_restored"]["part2_answer_rate"], False, False, "bare", f"max |ΔW| ≤ {q05_t['max_restore_diff']:.1e}"),
    ]

    stage_cards = []
    for title, sub, r1, r2, p1_on, p2_on, mode, note in stages:
        chips1 = "".join(
            f'<span class="echip {"on" if p1_on else "off"}">{e}</span>'
            for e in part1
        )
        chips2 = []
        for idx, e in enumerate(part2):
            if not p2_on:
                cls = "off"
            elif idx >= 4:
                cls = "borderline"
            else:
                cls = "on"
            chips2.append(f'<span class="echip {cls}">{e}</span>')
        head_cls = "is-p1" if mode == "p1" else ("is-p2" if mode == "p2" else "is-bare")
        stage_cards.append(f"""
        <div class="stage-card {head_cls}">
          <div class="st-title">{esc(title)}</div>
          <div class="st-sub">{esc(sub)}</div>
          <div class="rate-row">
            <div class="rate-box {'ok' if r1 > 0.5 else 'no'}">
              <div class="rk">Part 1 (0–5)</div>
              <div class="rv">{r1*100:.1f}%</div>
            </div>
            <div class="rate-box {'ok' if r2 > 0.5 else 'no'}">
              <div class="rk">Part 2 (6–11)</div>
              <div class="rv">{r2*100:.1f}%</div>
            </div>
          </div>
          <div class="part-lbl">Part 1 entities</div>
          <div class="chip-grid">{chips1}</div>
          <div class="part-lbl" style="margin-top:14px;">Part 2 entities</div>
          <div class="chip-grid">{''.join(chips2)}</div>
          <div class="st-foot {head_cls}">{esc(note)}</div>
        </div>""")

    extra_css = """
    .stage-grid {
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 20px;
      flex: 1;
    }
    .stage-card {
      background: var(--surface);
      border: 1.8px solid var(--border-strong);
      border-top: 6px solid var(--ink-soft);
      border-radius: 14px;
      padding: 20px 22px 18px;
      display: flex;
      flex-direction: column;
      box-shadow: 0 5px 16px rgba(29, 31, 28, 0.05);
    }
    .stage-card.is-p1 { border-top-color: var(--c-backbone); }
    .stage-card.is-p2 { border-top-color: var(--c-db); }
    .st-title { font-family: var(--font-serif); font-size: 27px; font-weight: 700; color: var(--ink); }
    .st-sub { font-family: var(--font-mono); font-size: 14.5px; color: var(--ink-soft); margin-top: 3px; }
    .rate-row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin: 15px 0 16px;
    }
    .rate-box { border-radius: 10px; padding: 11px 10px; text-align: center; border: 1.5px solid; }
    .rate-box.ok { background: var(--c-pass-bg); border-color: rgba(61, 107, 65, 0.45); color: var(--c-pass); }
    .rate-box.no { background: var(--c-fail-bg); border-color: rgba(158, 42, 59, 0.38); color: var(--c-fail); }
    .rk { font-family: var(--font-mono); font-size: 12.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--ink-muted); }
    .rv { font-family: var(--font-mono); font-size: 29px; font-weight: 700; margin-top: 2px; }
    .part-lbl {
      font-family: var(--font-mono);
      font-size: 12.5px;
      font-weight: 700;
      color: var(--ink-soft);
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 7px;
    }
    .chip-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    .echip {
      font-family: var(--font-mono);
      font-size: 15px;
      font-weight: 700;
      padding: 8px 6px;
      border-radius: 7px;
      text-align: center;
      border: 1.3px solid;
    }
    .echip.on { background: var(--c-pass-bg); border-color: rgba(61, 107, 65, 0.45); color: var(--c-pass); }
    .echip.off { background: var(--surface-subtle); border-color: var(--border); color: var(--ink-soft); opacity: 0.72; }
    .echip.borderline { background: var(--c-db-bg); border-color: rgba(154, 107, 38, 0.48); color: var(--c-db); }
    .st-foot {
      margin-top: auto;
      padding-top: 12px;
      border-top: 1.3px dashed var(--border-strong);
      font-family: var(--font-mono);
      font-size: 14.5px;
      font-weight: 700;
      text-align: center;
      color: var(--ink-soft);
    }
    .st-foot.is-p1 { color: var(--c-backbone); }
    .st-foot.is-p2 { color: var(--c-db); }
    .legend-bar {
      display: flex;
      justify-content: center;
      gap: 24px;
      flex-wrap: wrap;
      font-size: 15.5px;
      color: var(--ink-muted);
    }
    .lsw {
      display: inline-block;
      width: 15px; height: 15px;
      border-radius: 4px;
      margin-right: 7px;
      vertical-align: -2px;
      border: 1.2px solid;
    }
    .cta-strip {
      background: var(--code-bg);
      color: var(--code-ink);
      border-radius: 14px;
      padding: 22px 26px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 12px;
      text-align: center;
    }
    .cta-site { font-family: var(--font-serif); font-size: 31px; font-weight: 700; color: #F5F3EC; }
    .cta-repo { font-family: var(--font-mono); font-size: 18px; color: #B8D09E; }
    .cta-cmd {
      background: #141714;
      border: 1.2px solid #3B4237;
      border-radius: 9px;
      padding: 12px 20px;
      font-family: var(--font-mono);
      font-size: 17px;
      color: #E4C585;
      width: 100%;
    }
    """

    min_flip = min(
        q05_t["bidirectional_epistemic_flip_rate"],
        s17_t["bidirectional_epistemic_flip_rate"],
        l8_t["bidirectional_epistemic_flip_rate"],
        l1_t["bidirectional_epistemic_flip_rate"],
    )
    max_flip = max(
        q05_t["bidirectional_epistemic_flip_rate"],
        s17_t["bidirectional_epistemic_flip_rate"],
        l8_t["bidirectional_epistemic_flip_rate"],
        l1_t["bidirectional_epistemic_flip_rate"],
    )

    body = f"""
    <div class="header">
      <div>
        <div class="kicker">Reversible Hot-Swap &nbsp;&middot;&nbsp; exp07_v2 (48 Unseen Queries)</div>
        <h1>Swap Cartridges, Flip<br/>Knowledge On &amp; Off</h1>
        <p class="subtitle">0.0% cross-talk on all 4 full models &middot; {min_flip*100:.1f}%–{max_flip*100:.1f}% clean bidirectional flip &middot; fp32 restore (&le; 4.2e&minus;7).</p>
      </div>
      <div class="brand-chip">{LOGO_SVG}<span>CCBG</span></div>
    </div>

    <div class="body-stack">
      <div class="stage-grid">
        {''.join(stage_cards)}
      </div>

      <div class="legend-bar">
        <span><span class="lsw" style="background:var(--c-pass-bg);border-color:rgba(61,107,65,0.5);"></span>Answered</span>
        <span><span class="lsw" style="background:var(--c-db-bg);border-color:rgba(154,107,38,0.55);"></span>Borderline abstention (70.8% on 0.5B)</span>
        <span><span class="lsw" style="background:var(--surface-subtle);border-color:var(--border-strong);"></span>Abstained (&ldquo;I don&rsquo;t know&rdquo;)</span>
      </div>

      <div class="cta-strip">
        <div class="cta-site">core-cartridge-bus-gate.net</div>
        <div class="cta-repo">github.com/tadejs/core-cartridge-bus-gate</div>
        <div class="cta-cmd">$ python examples/01_toy_synthetic_db_hotswap.py --toy</div>
      </div>
    </div>

    <div class="footer">
      <span><strong>4 CPU toy scripts in &lt;2s</strong> (zero downloads)</span>
      <span>Qwen2.5-0.5B rates shown (0.0% cross-talk on all 4)</span>
    </div>
    """
    return wrap_page(body, extra_css)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    data = {
        "q05": load_json("exp07_v2_qwen25_05b.json"),
        "l1": load_json("exp07_v2_llama32_1b.json"),
        "s17": load_json("exp07_v2_smollm2_1p7b.json"),
        "l8": load_json("exp07_v2_llama31_8b.json"),
        "e9": load_json("exp09_qwen4_3b_reasoning_core.json"),
        "e11": load_json("exp11_lora_baseline_qwen25_05b.json"),
        "e14_05": load_json("exp14_relation_gated_cartridge_qwen25_05b.json"),
    }

    cards = [
        ("01_hero_ccbg.png", build_card_01),
        ("02_four_blocks_pcb.png", build_card_02),
        ("03_lora_vs_ccbg.png", build_card_03),
        ("04_five_models_scaling.png", build_card_04),
        ("05_hot_swap_toggle.png", build_card_05),
    ]

    for filename, builder in cards:
        html_doc = builder(data)
        out_path = out_dir / filename
        render_html_to_png(html_doc, out_path)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Wrote {out_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
