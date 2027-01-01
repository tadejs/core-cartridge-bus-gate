#!/usr/bin/env python3
"""Render synchronized publication-grade two-column academic HTML and PDF (ccbg_paper.pdf) via headless Chrome."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HTML_PATH = ROOT / "paper.html"
PDF_PATH = ROOT / "ccbg_paper.pdf"
CHROME_BIN = "/usr/bin/google-chrome"


HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Core–Cartridge–Bus–Gate (CCBG): Reversible, Provenance-Gated Parametric Memory for Language Models</title>
<style>
  @page {
    size: letter;
    margin: 0.62in 0.60in 0.62in 0.60in;
    @top-center {
      content: "Core–Cartridge–Bus–Gate (CCBG): Reversible, Provenance-Gated Parametric Memory for Language Models";
      font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
      font-size: 7.2pt;
      color: #555555;
      border-bottom: 0.4pt solid #CCCCCC;
      padding-bottom: 2.5pt;
      width: 100%;
    }
    @bottom-center {
      content: counter(page);
      font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
      font-size: 8.5pt;
      color: #222222;
    }
  }
  @page :first {
    @top-center {
      content: none;
      border: none;
    }
  }

  * {
    box-sizing: border-box;
  }

  html, body {
    margin: 0;
    padding: 0;
    background: #FFFFFF;
    color: #111111;
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, "Times New Roman", serif;
    font-size: 9.2pt;
    line-height: 1.335;
    text-align: justify;
    hyphens: auto;
    -webkit-hyphens: auto;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }

  /* Main two-column container (Sections 1-7) */
  .two-col {
    column-count: 2;
    column-gap: 0.24in;
    column-fill: balance;
  }

  .span-all {
    column-span: all;
  }

  /* Title & Author Header */
  .paper-header {
    column-span: all;
    text-align: center;
    padding-top: 2pt;
    padding-bottom: 7pt;
    margin-bottom: 7pt;
    border-top: 1.5pt solid #111111;
    border-bottom: 0.75pt solid #111111;
  }
  .paper-title {
    font-size: 14.0pt;
    line-height: 1.18;
    font-weight: 700;
    margin: 5pt 0 5pt 0;
    letter-spacing: -0.1pt;
  }
  .paper-author {
    font-size: 9.8pt;
    font-weight: 700;
    margin: 0;
  }
  .paper-affil {
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 8.1pt;
    color: #333333;
    margin: 1pt 0 2pt 0;
  }

  /* Abstract Box */
  .abstract-block {
    margin: 0 0 7pt 0;
  }
  .abstract-title {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.0pt;
    font-weight: 700;
    text-align: center;
    margin: 0 0 3pt 0;
    letter-spacing: 0.2pt;
  }
  .abstract-body {
    font-size: 8.15pt;
    line-height: 1.245;
    margin: 0 3pt;
  }

  /* Section Headings */
  h2 {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 10.2pt;
    font-weight: 700;
    margin: 10pt 0 3.8pt 0;
    color: #111111;
    text-align: left;
    break-after: avoid;
    page-break-after: avoid;
  }
  h3 {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.15pt;
    font-weight: 700;
    margin: 8pt 0 3pt 0;
    color: #1A1A1A;
    text-align: left;
    break-after: avoid;
    page-break-after: avoid;
  }

  p {
    margin: 0 0 5.0pt 0;
  }

  .para-lead {
    font-weight: 700;
  }

  ol.contrib-list, ol.stage-list {
    margin: 2.8pt 0 5.0pt 0;
    padding-left: 14pt;
  }
  ol.contrib-list li, ol.stage-list li {
    margin-bottom: 3.0pt;
  }

  ul.transcript-list {
    margin: 3pt 0 4pt 0;
    padding-left: 14pt;
  }
  ul.transcript-list li {
    margin-bottom: 2.2pt;
  }

  code, .tt {
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 7.55pt;
    background: #F6F8FA;
    padding: 0.2pt 1.3pt;
    border-radius: 1.5pt;
  }
  table code {
    background: transparent;
    padding: 0;
    font-size: inherit;
  }

  /* Math Typography & Equations */
  .m {
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
    white-space: nowrap;
  }
  .eq-box {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5pt 0;
    padding: 3.2pt 4pt;
    background: #FAFBFD;
    border-left: 1.6pt solid #1B4F72;
    break-inside: avoid;
    page-break-inside: avoid;
    text-align: left;
  }
  .eq-content {
    flex: 1;
    font-size: 8.1pt;
    line-height: 1.36;
  }
  .eq-num {
    font-size: 8.2pt;
    font-weight: 600;
    margin-left: 6pt;
    color: #222222;
    white-space: nowrap;
  }
  .ubrace-group {
    display: inline-block;
    text-align: center;
    vertical-align: top;
  }
  .ubrace-expr {
    display: block;
    border-bottom: 0.8pt solid #1B4F72;
    padding-bottom: 1pt;
  }
  .ubrace-lbl {
    display: block;
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 6.5pt;
    color: #1B4F72;
    padding-top: 1pt;
  }

  /* Figures & Tables */
  .fig-span {
    column-span: all;
    margin: 5.5pt 0 6.5pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .fig-span img {
    width: 100%;
    max-width: 7.20in;
    height: auto;
    display: block;
    margin: 0 auto 3pt auto;
  }
  .fig-span.teaser img {
    max-width: 6.45in;
  }
  .caption {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 7.45pt;
    line-height: 1.22;
    color: #1F2937;
    text-align: justify;
    margin: 0 2pt;
  }
  .caption b {
    color: #0F172A;
  }

  .tbl-span {
    column-span: all;
    margin: 5.5pt 0 6.8pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .tbl-col {
    margin: 5pt 0 6pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .tbl-caption {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 7.45pt;
    line-height: 1.22;
    color: #1F2937;
    text-align: justify;
    margin: 0 0 3pt 0;
  }
  table.booktabs {
    width: 100%;
    border-collapse: collapse;
    border-top: 1.15pt solid #111111;
    border-bottom: 1.15pt solid #111111;
    font-size: 6.9pt;
    line-height: 1.18;
    table-layout: auto;
  }
  table.booktabs.tight {
    font-size: 6.15pt;
    line-height: 1.15;
  }
  table.booktabs.xtight {
    font-size: 5.75pt;
    line-height: 1.14;
  }
  table.booktabs thead th {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-weight: 700;
    font-size: 0.96em;
    color: #111111;
    padding: 2.5pt 2.4pt;
    border-bottom: 0.7pt solid #222222;
    text-align: center;
    vertical-align: bottom;
  }
  table.booktabs.tight thead th,
  table.booktabs.xtight thead th {
    padding: 2.0pt 1.8pt;
  }
  table.booktabs thead th.left,
  table.booktabs tbody td.left {
    text-align: left;
  }
  table.booktabs tbody td {
    padding: 1.9pt 2.4pt;
    text-align: center;
    vertical-align: top;
  }
  table.booktabs.tight tbody td,
  table.booktabs.xtight tbody td {
    padding: 1.55pt 1.8pt;
  }
  table.booktabs tbody tr.midrule td {
    border-top: 0.5pt solid #9CA3AF;
  }
  table.booktabs tbody tr.highlight td {
    background: #F0F6FA;
    font-weight: 600;
  }
  .tbl-note {
    font-size: 6.8pt;
    line-height: 1.18;
    color: #374151;
    margin-top: 2.2pt;
    text-align: justify;
  }

  .footnote-inline {
    font-size: 7.25pt;
    line-height: 1.20;
    color: #374151;
    border-top: 0.5pt solid #9CA3AF;
    padding-top: 2.2pt;
    margin: 3.5pt 0 4.5pt 0;
  }

  /* Page Breaks & References & Appendix */
  .page-break {
    break-before: page;
    page-break-before: always;
  }

  .ref-list {
    column-count: 2;
    column-gap: 0.24in;
    font-size: 7.75pt;
    line-height: 1.24;
    text-align: left;
  }
  .ref-list p {
    padding-left: 11pt;
    text-indent: -11pt;
    margin: 0 0 3.6pt 0;
    break-inside: avoid;
  }

  .algo-box {
    margin: 5.5pt 0 6pt 0;
    padding: 4.8pt 6pt;
    background: #F8FAFC;
    border: 0.75pt solid #1B4F72;
    border-radius: 2pt;
    font-size: 7.85pt;
    line-height: 1.25;
    text-align: left;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .algo-title {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 8.0pt;
    font-weight: 700;
    color: #1B4F72;
    border-bottom: 0.5pt solid #CBD5E1;
    padding-bottom: 2.2pt;
    margin-bottom: 3pt;
  }
  .algo-step {
    margin: 0 0 2.0pt 0;
  }

  .appendix-wrap {
    font-size: 7.9pt;
    line-height: 1.185;
  }
  .appendix-wrap h2 {
    font-size: 9.7pt;
    margin-top: 8.5pt;
    margin-bottom: 2.8pt;
    border-bottom: 0.6pt solid #D1D5DB;
    padding-bottom: 1.5pt;
  }
  .appendix-wrap p {
    margin: 0 0 3.6pt 0;
  }
  .scope-box {
    background: #F8FAFC;
    border-left: 2pt solid #475569;
    padding: 2.4pt 6pt;
    margin: 2.5pt 0 4pt 0;
    font-size: 7.6pt;
    color: #1E293B;
  }
  .app-tbl {
    margin: 4pt 0 5.5pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .side-by-side {
    display: flex;
    gap: 8pt;
    align-items: flex-start;
    margin: 4pt 0 5.5pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .side-by-side > .half-a {
    flex: 0 0 47.5%;
    min-width: 0;
  }
  .side-by-side > .half-b {
    flex: 1 1 50%;
    min-width: 0;
  }
  .side-by-side > .half-52 {
    flex: 0 0 51.5%;
    min-width: 0;
  }
  .side-by-side > .half-46 {
    flex: 1 1 46%;
    min-width: 0;
  }
  .app-fig {
    margin: 4pt 0 5.5pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .app-fig img {
    width: 90%;
    max-width: 6.4in;
    height: auto;
    display: block;
    margin: 0 auto 2.5pt auto;
  }
</style>
</head>
<body>

<!-- ==================== MAIN BODY (SECTIONS 1-7) ==================== -->
<div class="two-col">

  <div class="paper-header">
    <div class="paper-title">Core–Cartridge–Bus–Gate (CCBG): Reversible, Provenance-Gated Parametric Memory for Language Models</div>
    <p class="paper-author">Tadej Štajner</p>
    <p class="paper-affil">tadej.tadej@gmail.com</p>
  </div>

  <div class="abstract-block">
    <div class="abstract-title">Abstract</div>
    <p class="abstract-body">
      Pretrained language models fuse procedural reasoning with static trivia inside the same dense weights, violating three knowledge-engineering invariants: compact structured encoding outside the context window, fine-grained revocability without retraining, and safety by construction against confabulation. We introduce <b>Core–Cartridge–Bus–Gate (CCBG)</b>, a hybrid parametric-plus-episodic runtime architecture that freezes the base Transformer as the reasoning <b>Core</b> (0% of self-attention modified; uncarved <i>M</i><sub>base</sub>; owns the conversation turn and never hard-aborts on a missing fact), compiles portable (<i>s</i>, <i>p</i>, <i>o</i>) triples into compact reversible mid-layer <b><code>gate_up_down</code> MLP Cartridges</b> (<code>gate_proj + up_proj + down_proj</code>, zero-mutation parallel &Delta;<i>W</i> hooks with <code>restore_diff</code> = 0.0; <code>down_only</code> retained solely as a legacy/ablation control) paired with a compact compressed episodic key bank (<i>K</i><sub>train</sub> via <code>JL-64</code> or <code>1-bit sign</code>), enforces provenance via a <b>1-pass default Gate</b> pairing a strictly causal <code>PreBandIngressGate</code> (<i>g</i><sub>rel_pre</sub> at <i>L</i><sub>pre</sub> = min(&#x2112;<sub>bind</sub>) &minus; 1, 1.8–8.2 KB fp16) with a parallel-branch <code>LocalMidBandEgress</code> verifier (<i>c</i><sub>local</sub> in the same forward pass; optional 2-pass counterfactual <i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub> baseline), and routes non-fatal typed return codes (<code>HIT</code>/<code>MISS</code>/<code>BYPASS</code>) over a side-attached <b>Scoped Memory-Bus</b> (<i>&gamma;</i> = 0 on Core deduction). Across six dense checkpoints in Track 6 (<code>exp15</code>, Colab L4 <code>bfloat16</code>), the 1-pass Gate runs 1.35&times;–1.62&times; faster than 2-pass, resolves <code>exp13</code>'s <code>SmolLM2-1.7B</code> collapse (0.438 &rarr; 1.000 OOD abstention), reaches 1.000 abstention across all five out-of-scope pools on 6/6 models at <i>&tau;</i><sub><i>c</i></sub> = 0.50 (Global Selective ECE 0.0252–0.0914; lifting <code>IN_DB</code> answer rate to 0.625–0.958 at <i>&tau;</i><sub><i>c</i></sub> = 0.30), and improves multi-part mixed-task joint accuracy from 0.000 (hard-abort) to 0.625–0.875. Scaling <code>gate_up_down</code> (<code>exp15</code> <code>scale64k</code>, <code>exp20</code>) beats iso-param <code>down_only</code> by 3.3&times; at <i>N</i> = 3,072 (0.687 vs. 0.211), hits 1.0000 open recall at <i>N</i> = 3,072 (<i>r</i> = 24, 4,050 KB fp16), and exposes a single-cartridge ceiling at <i>N</i> = 16k–64k that motivates sharding. On real-world Wikidata (<i>N</i> = 360, 5 models, 90 runs, <code>exp17</code>), <code>gate_up_down</code> beats iso-param <code>down_only</code> by +21.9 to +41.8 pp (preventing template overfitting), reveals a bimodal depth profile and Ingress-vs-Egress depth tension, and <b>falsifies</b> the hypothesis that larger models compress facts more efficiently (exact permutation <i>p</i> = 0.0167 negative EM slope in <code>L5_~690K</code>). Finally, decoupled baselines (<code>exp16</code>, legacy <code>down_only</code> + 2-pass Gate) show the counterfactual Gate is a plug-and-play wrapper rescuing <code>LoRA_all_KL</code>, refusal-SFT LoRA, <code>MEMIT</code>, and <code>AlphaEdit</code> to 100% <code>OOD_SYNTH</code> and 97.2% <code>OLD_WORLD</code> abstention, isolating mid-band MLP CCBG's footprint and <i>O</i>(1) prompt-token trade-offs.
    </p>
  </div>

  <h2>1. Introduction</h2>
  <p>
    Software systems never compile a mutable database into a processor's microcode, deploy it without a schema, and hope it refuses queries for missing tables. Yet monolithic pretrained language models operate in precisely this manner, entangling syntax, reasoning, and static trivia inside the same dense weight matrices. From a knowledge-engineering standpoint, this entanglement breaks three invariants: (i) <i>encoding structured knowledge</i> compactly without paying recurring context-window token costs, (ii) <i>fine-grained control and revocability</i> to inspect, mount, swap, or detach domain facts instantaneously with zero residual recall, and (iii) <i>safety by construction</i>, where missing facts trigger abstention through architectural provenance rather than brittle RLHF or supervised refusal heuristics.
  </p>

  <div class="fig-span teaser">
    <img src="figures/fig1_architecture.png" alt="CCBG Architecture Overview">
    <div class="caption">
      <b>Figure 1: Overview of Core–Cartridge–Bus–Gate (CCBG).</b> <i>(a)</i> Standard monolithic Transformers fuse parametric trivia and context routing across mid- and late-layer weights, causing unrevocable memorization and OOD confabulation. <i>(b)</i> CCBG freezes 100% of self-attention and base weights (uncarved <i>M</i><sub>base</sub> <b>Core</b>), mounts a reversible parallel-branch mid-layer <code>gate_up_down</code> MLP patch (<b>Cartridge</b>; <code>down_only</code> retained as legacy/ablation control) plus compact compressed <i>K</i><sub>train</sub> keys (<code>JL-64</code>/<code>1-bit sign</code>), brackets execution with strictly causal Ingress (<i>g</i><sub>rel_pre</sub>) and same-pass <code>LocalMidBandEgress</code> (<i>c</i><sub>local</sub>; optional 2-pass <i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub>) (<b>Gate</b>), and routes non-fatal <code>HIT</code>/<code>MISS</code>/<code>BYPASS</code> codes into a <i>&gamma;</i> &larr; 0 Core turn (<b>Bus</b>).
    </div>
  </div>

  <p>
    Existing memory augmentation paradigms satisfy only subsets of these invariants. Retrieval-augmented generation (RAG) preserves inspectability and revocability, but scales inference cost with prompt length and falls back to parametric priors when retrieved context is incomplete. Pretraining-time conditional memory architectures—Meta Memory Layers (Berges et al., 2025), Apple Hierarchical Memories (Pouransari et al., 2026), and DeepSeek Engram (Cheng et al., 2026)—confirm at scale that factoring static lookup out of the core frees reasoning capacity, yet require multi-billion-parameter pretrained memory tables without fine-grained (<i>s</i>, <i>p</i>, <i>o</i>) revocability or architectural abstention. Low-rank adaptation (LoRA; Hu et al., 2022) and post-hoc belief grafting (Nutter et al., 2026) write compact weight deltas, yet standard adapters modify attention and MLP projections jointly, risk prose drift, and lack causal ownership; even refusal-supervised LoRA learns surface predicate triggers rather than verifying mounted facts (Section 6.5). Direct weight editors such as ROME and MEMIT (Meng et al., 2022a,b) target mid-layer MLPs, but mutate weights permanently, drift under sequential updates, provide no abstention gate, and fail single-pass multi-hop composition (Zhong et al., 2023; Cohen et al., 2024).
  </p>
  <p>
    We present <b>Core–Cartridge–Bus–Gate (CCBG)</b>, a hybrid systems architecture pairing reversible parametric MLP memory with a compact episodic key bank (<i>K</i><sub>train</sub>) and provenance gating (Figure 1).<sup>1</sup> CCBG enforces four explicit contracts over an unmodified, uncarved Transformer stack (<i>M</i><sub>base</sub>):
  </p>
  <ol class="contrib-list">
    <li>The frozen <b>Core</b> (100% of self-attention, layer norms, embeddings, and non-band MLPs untouched; owns the conversation turn and never hard-aborts on a missing fact).</li>
    <li>Compact reversible mid-layer <b><code>gate_up_down</code> MLP Cartridges</b> (<code>gate_proj + up_proj + down_proj</code>; legacy <code>down_only</code> rank-16 spans 0.55–2.81 MB fp16) compiled from portable RDF Turtle or YAML (<i>s</i>, <i>p</i>, <i>o</i>) triples and mounted via zero-mutation parallel &Delta;<i>W</i> hooks (<i>&gamma;</i> &middot; <i>g</i><sub>rel_pre</sub> &middot; &Delta;<i>W</i>, <code>restore_diff</code> = 0.0), paired with a compact compressed key bank (<i>K</i><sub>train</sub> via <code>JL-64</code> or <code>1-bit sign</code>).</li>
    <li>A <b>1-pass default Gate</b> combining a strictly causal <code>PreBandIngressGate</code> (<i>g</i><sub>rel_pre</sub> at <i>L</i><sub>pre</sub> = min(&#x2112;<sub>bind</sub>) &minus; 1, 1.8–8.2 KB fp16) with a parallel-branch <code>LocalMidBandEgress</code> verifier (<i>c</i><sub>local</sub> in the same forward pass, retaining two-pass counterfactual <i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub> as an optional high-assurance baseline).</li>
    <li>A side-attached <b>Scoped Memory-Bus</b> translating Gate verdicts into non-fatal typed return codes (<code>HIT(value)</code> / <code>MISS(slot)</code> / <code>BYPASS</code>) fed back to the frozen Core (<i>&gamma;</i> = 0) for both transparent non-terminating abstention and explicit multi-hop rule deduction.</li>
  </ol>
  <p>
    Companion mechanistic tools (a forward-only fault atlas and an 8-D ontology subspace study) never execute during CCBG compilation or inference and are documented in Appendices I and J.
  </p>
  <div class="footnote-inline">
    <sup>1</sup>Earlier working drafts used Backbone–Library–Bus (BLB) and Core–Cartridge–Bus (CCB) before red-teaming falsified fine-grained MLP &ldquo;books&rdquo; and promoted the Gate to a first-class block; code identifiers remain backward-compatible.
  </div>

  <h3>1.1 Claims and Novelty</h3>
  <p>
    CCBG builds directly on established mechanistic and scaling findings: feed-forward layers as key-value memories (Geva et al., 2021), mid-layer factual localization (Meng et al., 2022a,b), memorization-versus-reasoning capacity and curvature separation (Allen-Zhu &amp; Li, 2025; Jelassi et al., 2025; Merullo et al., 2026), pretraining-time conditional memory (Berges et al., 2025; Pouransari et al., 2026; Cheng et al., 2026), attention-head routing and conflict arbitration (Olsson et al., 2022; Yu et al., 2023; Ortu et al., 2024), single-pass compositionality limits and multi-hop editing failures (Dziri et al., 2023; Zhong et al., 2023; Cohen et al., 2024; Li et al., 2024; Pfau et al., 2024), causal subspaces and knockout controls (Geiger et al., 2023; Wu et al., 2023, 2024; Makelov et al., 2024; Pierucci et al., 2026), and 2026 studies on adapter capacity and belief grafting (Tan et al., 2026; Xu et al., 2026; Back et al., 2026; Nutter et al., 2026), commit-abstain circuits and abstention directions (Nguyen et al., 2026; Itai et al., 2026), relation-before-entity recall order (Agarwal, 2026), deep Q–V editing (Yang et al., 2026), and zero-SGD reasoning core extraction (Sengupta, 2026). We make three focused, empirically bounded contributions:
  </p>
  <ol class="contrib-list">
    <li><b>A reversible, Attention-Pure <code>gate_up_down</code> mid-layer MLP cartridge contract + compact <i>K</i><sub>train</sub> bank.</b> Editing all three SwiGLU projections inside &#x2112;<sub>bind</sub> (0% self-attention modified, uncarved <i>M</i><sub>base</sub>, parallel hooks <code>restore_diff</code> = 0.0) dramatically reduces template overfitting over iso-param <code>down_only</code> (3.3&times; at <i>N</i> = 3,072 synthetic; +21.9 to +41.8 pp on <i>N</i> = 360 Wikidata), reaches 1.0000 open recall at <i>N</i> = 3,072 (<i>r</i> = 24, 4,050 KB fp16), and pairs with <code>JL-64</code> / <code>1-bit sign</code> key banks (AUROC 0.989–0.998) rather than chance-level <code>adapter_A_proj</code> projections at low rank.</li>
    <li><b>A 1-pass default provenance Gate and non-terminating Scoped Memory-Bus validated via decoupled baselines.</b> Pairing <code>PreBandIngressGate</code> (1.8–8.2 KB fp16, 1.000 AUROC on both prompt orders across 6/6 models) with same-pass <code>LocalMidBandEgress</code> runs 1.35&times;–1.62&times; faster than 2-pass egress, hits 1.000 abstention across five out-of-scope pools on 6/6 models (ECE 0.0252–0.0914), eliminates <code>exp13</code>'s <code>SmolLM2-1.7B</code> collapse (0.438 &rarr; 1.000), and raises multi-part joint accuracy from 0.000 (hard-abort) to 0.625–0.875. Decoupled baselines (<code>exp16</code>, legacy <code>down_only</code> + 2-pass Gate) establish that the provenance Gate is a <i>plug-and-play wrapper</i> rescuing <code>LoRA_all_KL</code>, <code>LoRA_L2_refusal</code>, <code>MEMIT</code>, and <code>AlphaEdit</code> alike to 1.000 <code>OOD_SYNTH</code> and 0.972 <code>OLD_WORLD</code> abstention.</li>
    <li><b>Explicit falsifications and a real-world boundary map across seven checkpoints (0.5B–8B + stripped <code>Qwen4-3B</code> core).</b> Strict zero-leakage audits yield clear negative findings alongside positives: rejecting Fine-9 MLP &ldquo;books&rdquo; (<code>exp06_v2</code>), rejecting late-layer weight carving (<code>exp07_v2</code>), rejecting 1-pass deep-MLP/Q–V multi-hop shortcuts (<code>exp12</code>), replacing late-layer CAC (<code>exp13</code>), exposing the single-cartridge ceiling at <i>N</i> = 16k–64k (<code>exp15</code> <code>scale64k</code>, <code>exp20</code>), and <b>falsifying</b> H1 (larger models do <i>not</i> compress <i>N</i> = 360 Wikidata facts more efficiently; <code>exp17</code>) while uncovering an Ingress-vs-Egress depth tension and disclosing <code>LocalMidBandEgressCos</code>'s 1-pass fusion caveat on |<i>L</i>| = 5.</li>
  </ol>

  <h2>2. Related Work and Positioning</h2>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 1: Architectural comparison of knowledge augmentation paradigms.</b> Current CCBG pairs post-hoc reversible mid-layer <code>gate_up_down</code> MLP patches (0% self-attention, uncarved <i>M</i><sub>base</sub>) with a compact compressed <i>K</i><sub>train</sub> bank (<code>JL-64</code>/<code>1-bit sign</code>), a 1-pass default provenance Gate, and a non-terminating Scoped Memory-Bus, contrasting directly against pretraining-time conditional memory tables (<code>Engram</code>, Apple Hierarchical Memories, Meta Memory Layers).</div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Property</th>
          <th class="left">RAG (Context)</th>
          <th class="left">Pretrained Cond. Memory<sup>&dagger;</sup></th>
          <th class="left">LoRA / Belief Grafting</th>
          <th class="left">ROME / MEMIT</th>
          <th class="left">CCBG (Ours, Hybrid + <i>K</i><sub>train</sub>)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="left"><b>Training / setup</b></td>
          <td class="left">Index build (post-hoc)</td>
          <td class="left">Pretraining (262B–1T tok)</td>
          <td class="left">Post-hoc SFT / task-vec graft</td>
          <td class="left">Closed-form post-hoc edit</td>
          <td class="left">Post-hoc compile (0.55–2.81 MB fp16)</td>
        </tr>
        <tr>
          <td class="left"><b>Weights modified</b></td>
          <td class="left">None (prompt tokens)</td>
          <td class="left">Dedicated 4.6B–128B tables</td>
          <td class="left">Reversible <i>BA</i> / &Delta;<i>&theta;</i> (Attn+MLP)</td>
          <td class="left">Reversible hook<sup>*</sup> / perm. edit</td>
          <td class="left">Reversible <i>BA</i> mid <code>gate_up_down</code> (0% Attn) + <i>K</i><sub>train</sub></td>
        </tr>
        <tr>
          <td class="left"><b>Extra inference cost</b></td>
          <td class="left">+22–256 prompt tok/q</td>
          <td class="left"><i>O</i>(1) lookup / sparse fetch</td>
          <td class="left">Zero when merged</td>
          <td class="left">Zero</td>
          <td class="left">0 pass on <code>BYPASS</code>; 1-pass default (opt. 2-pass)</td>
        </tr>
        <tr>
          <td class="left"><b>Reversible / swappable</b></td>
          <td class="left">Yes (0.003–0.009 ms/fact)</td>
          <td class="left">No (static pretraining table)</td>
          <td class="left">Yes (swap/unmerge &Delta;<i>&theta;</i>)</td>
          <td class="left">No (native); yes via hooks<sup>*</sup></td>
          <td class="left">Yes (parallel <i>&gamma;</i> = 0, <code>restore_diff</code> = 0.0)</td>
        </tr>
        <tr>
          <td class="left"><b>Scoped abstention</b></td>
          <td class="left">Prompt weak; CF needs <i>q</i><sub>DB</sub></td>
          <td class="left">Native: No</td>
          <td class="left">Native: No; <b>+Gate: Yes</b><sup>*</sup></td>
          <td class="left">Native: No; <b>+Gate: Yes</b><sup>*</sup></td>
          <td class="left">Yes: 1-pass Gate (1.000 abst. 6/6, ECE 0.025–0.091)</td>
        </tr>
        <tr>
          <td class="left"><b>Multi-hop / multi-part</b></td>
          <td class="left">Yes (<code>mh</code> 0.46–0.79 BM25)</td>
          <td class="left">Implicit only (single pass)</td>
          <td class="left">Only if multi-hop trained</td>
          <td class="left">No (1-pass composition gap)</td>
          <td class="left">Yes: Scoped Bus (<code>HIT</code>/<code>MISS</code>/<code>BYPASS</code>, <i>&gamma;</i> = 0 Core)</td>
        </tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>&dagger;</sup>Pretrained Conditional Memory covers Meta Memory Layers (Berges et al., 2025), Apple Hierarchical Memories (Pouransari et al., 2026), and DeepSeek Engram (Cheng et al., 2026): strong at freeing pretraining compute, but multi-billion-parameter, non-revocable per structured (<i>s</i>, <i>p</i>, <i>o</i>) database, and lacking architectural abstention.
      <sup>*</sup>As shown in <code>exp16</code> (Section 6.4, run on legacy <code>down_only</code> + 2-pass Gate), wrapping <code>LoRA_all_KL</code>, <code>LoRA_L2_refusal</code>, <code>MEMIT</code>, and <code>AlphaEdit</code> in CCBG's zero-mutation hooks and decoupled <code>Axis-1 &times; Axis-2</code> Gate rescues all four to 1.000 <code>OOD_SYNTH</code> and 0.972 <code>OLD_WORLD</code> abstention, at 4.3–5.5&times; (LoRA) and 47–102&times; (<code>MEMIT</code>/<code>AlphaEdit</code>) larger fp16 footprints vs. legacy <code>down_only</code>.
    </div>
  </div>

  <p>
    CCBG sits at the intersection of parametric memory augmentation, compact episodic key banks, mechanistic interpretability, and selective abstention (Table 1). Unlike pure parametric adapters or pretraining-time lookup tables, CCBG explicitly pairs post-hoc low-rank mid-layer SwiGLU weight deltas with a compact compressed entity-key bank (<i>K</i><sub>train</sub>) so provenance checks verify both <i>entity familiarity</i> and <i>decisive cartridge write</i> without growing the prompt context.
  </p>
  <p>
    <span class="para-lead">Memorization–reasoning entanglement and MLP capacity laws.</span> Monolithic Transformers suffer from a fundamental capacity conflict: Allen-Zhu &amp; Li (2025) establish a tight &approx;2 bits/param storage floor for dense factual tuples, while Jelassi et al. (2025) prove that adding Mixture-of-Experts capacity at fixed active width scales factual memorization linearly while reasoning saturates. Inside individual feed-forward layers—modeled as key-value memories by Geva et al. (2021) and localized to mid-layer MLPs by Meng et al. (2022a,b)—K-FAC curvature decomposition on <code>gate</code>/<code>up</code>/<code>down</code> projections (Merullo et al., 2026) separates broadly shared logical mechanisms (high curvature, 95%–106% retained) from narrowly activated/memorized directions (low curvature, verbatim memorization reduced to 3%–16%). Three 2026 adapter studies sharpen our cartridge contract: Tan et al. (2026) measure adapter capacity at 2.0–3.4 bits/param and confirm MLPs store more factual information per parameter than attention; Xu et al. (2026) establish parametric memory power laws with sharp verbatim recall phase transitions (observed at <i>r</i><sup>*</sup> = 2 in <code>exp10_v2</code>); and Back et al. (2026) evaluate LoRA as modular parametric memory outside RAG windows (benchmarked in <code>exp11</code> and <code>exp16</code>). Together, these results motivate targeting mid-layer <code>gate_up_down</code> MLPs while leaving self-attention untouched.
  </p>
  <p>
    <span class="para-lead">Pretrained conditional memory and weight grafting vs. revocable cartridges.</span> A strong 2025–2026 multi-lab consensus confirms that explicitly factoring static lookup out of the neural core improves efficiency and frees reasoning capacity at scale: Meta Memory Layers (Berges et al., 2025) scale trainable key-value tables up to 128B parameters over 1T tokens; Apple Hierarchical Memories (Pouransari et al., 2026) pair a compact 160M anchor with 4.6B–21B hierarchical FFN banks to match &gt;2&times; larger dense models; and DeepSeek Engram (Cheng et al., 2026) reallocates routed MoE capacity into 5.7B–18.5B <i>O</i>(1) hashed <i>N</i>-gram tables, lifting iso-FLOP/iso-parameter <code>BBH</code> (+5.0) and <code>ARC-C</code> (+3.7) by relieving early layers of static reconstruction. However, all three require pretraining-scale budgets (262B–1T tokens), rely on static pretraining or surface-<i>N</i>-gram tables rather than mountable structured (<i>s</i>, <i>p</i>, <i>o</i>) databases, and provide neither fine-grained hot-swappable revocability nor architectural provenance gating. In the post-hoc regime, base-to-instruct belief grafting (Nutter et al., 2026) applies anchored task-vector deltas (+&Delta;<sub>doc</sub> &minus; <i>c</i>&Delta;<sub>replay</sub>) to install beliefs while cutting reality drift by &gt;50%, yet still requires gradient fine-tuning per belief set and cannot abstain on unmounted queries. CCBG addresses precisely these three gaps: post-hoc 0.55–2.81 MB revocable cartridges compiled onto frozen checkpoints (<code>restore_diff</code> = 0.0) bracketed by a 1-pass provenance Gate.
  </p>
  <p>
    <span class="para-lead">Attention routing, mechanistic abstention, and causal probe controls.</span> Olsson et al. (2022), Yu et al. (2023), and Ortu et al. (2024) showed that attention heads copy in-context evidence and arbitrate conflicts against parametric priors, grounding our Attention Purity constraint. Recently, Nguyen et al. (2026) mapped sparse Commit-Abstain Circuits (CAC), Itai et al. (2026) isolated middle-layer abstention directions, and Liu et al. (2026) (ConfuseBench) separated missing context, parametric gaps, and ambiguity; <code>exp13</code> tests late-layer CAC probes before <code>exp15</code> replaces them with local mid-band signals. Meanwhile, Agarwal (2026) proved that relation representations become generation-controlling 10–16 layers before entity tokens commit, motivating <code>PreBandIngressGate</code> (<code>exp14</code>–<code>exp15</code>). Because linear probes and subspace projections can suffer from interpretability illusions and correlational epiphenomena (Makelov et al., 2024; Pierucci et al., 2026), Appendix J audits our 8-D taxonomy subspace, ingress gate, abstention steerer, and mounted cartridge deltas against matched-norm orthogonal random controls and prose common-mode carrier checks.
  </p>
  <p>
    <span class="para-lead">Single-pass expressiveness ceilings, multi-hop editing, and externalized memory bus.</span> Zhong et al. (2023) and Cohen et al. (2024) exposed single-pass multi-hop editing failures, while Zhang et al. (2024, IFMET) and Yang et al. (2026, ACE) edit deeper MLP Query–Value (Q–V) pathways to bridge implicit hops (benchmarked in <code>exp12</code>). Formal expressiveness analyses explain why dense single-pass cartridges hit a hard compositionality ceiling: Dziri et al. (2023) show autoregressive Transformers solve multi-step tasks via linearized subgraph matching that decays rapidly with depth; Li et al. (2024) prove constant-depth Transformers without externalized chain-of-thought are restricted to TC<sup>0</sup> rather than inherently serial circuits; and Pfau et al. (2024) demonstrate that even hidden parallel computation over filler tokens remains bounded within TC<sup>0</sup>. CCBG's non-terminating Scoped Memory-Bus resolves this boundary architecturally by externalizing mounted lookups into typed symbols (<code>HIT</code>/<code>MISS</code>/<code>BYPASS</code>) consumed by the <i>&gamma;</i> = 0 frozen Core. Finally, Sengupta (2026) extracted a 2.961B pure-BF16 reasoning core (<code>Qwen4-35B-A3B-3B-Reasoning-Core-BF16</code>) from <code>Qwen/Qwen4-35B-A3B</code> with zero SGD, providing our seventh checkpoint (<code>exp09</code>).
  </p>

  <h2>3. Mechanistic Foundations and Falsified Assumptions</h2>
  <p>
    Before finalizing CCBG, we red-teamed two appealing mechanistic assumptions across 0.5B–8B dense models. Both failed under strict controls and directly shaped our physical contract.
  </p>
  <p>
    <span class="para-lead">Falsification 1: Fine-grained MLP &ldquo;books&rdquo; do not exist at 0.5B–8B.</span> Partitioning dense MLPs into disjoint per-skill subnetworks via sparse attribution masks failed in <code>exp06_v2</code> (Appendix I). Across nine narrow tasks (<code>F_capital</code>, <code>F_element</code>, <code>F_general</code>, <code>R_arith</code>, <code>R_syll</code>, <code>R_order</code>, <code>R_bool</code>, <code>R_seq</code>, <code>C_conf</code>), 10% sparse MLP knockouts yielded a top-1 double-dissociation index (<code>ddi_top1</code>) of only 0.111 (<code>Qwen2.5-0.5B</code>, <code>Llama-3.2-1B</code>) to 0.333 (<code>SmolLM2-1.7B</code>, <code>Llama-3.1-8B</code>). Activation-resonance matched filtering scored 0.944–0.963 top-1, but three-seed <i>random</i> 10% masks matched it (0.948–0.957), while actual causal knockout top-1 fell to 0.111–0.398. Dense polysemantic superposition rules out post-hoc sparse skill shelves, requiring compiled low-rank cartridges instead.
  </p>
  <p>
    <span class="para-lead">Falsification 2: Late-layer weight carving cannot cleanly erase pretrained trivia.</span> Pruning fact-selective late-MLP channels (<code>L14–22</code> in 24L models, <code>keep_ratio = 0.85</code>) in <code>exp02</code> and <code>exp07_v2</code> left 86.1%–97.2% of pretrained QA (<code>F_acc</code>) and 75.0%–100.0% of direct completions (<code>OLD_WORLD_COMPLETION</code>) intact, while weakening mounted-cartridge readout on <code>Qwen2.5-0.5B</code> (0.896 on uncarved <i>M</i><sub>base</sub> + DB vs. 0.438 on <i>M</i><sub>core</sub> + DB; Appendix G). CCBG therefore operates on <b>uncarved <i>M</i><sub>base</sub></b> and blocks stale pretrained trivia via runtime provenance gating rather than destructive pruning.
  </p>
  <p>
    <span class="para-lead">Two surviving macro invariants.</span> First, under the <b>Attention Purity Law</b> (<code>exp01</code>, <code>exp08</code>), damping late <code>self_attn.o_proj</code> (<i>s</i> = 0.25) collapses in-context conflict override (<code>C_conf</code>) from 0.972 to 0.417 (0.5B) and 0.194 (1.7B), whereas damping <code>mlp.down_proj</code> preserves 0.944 and 1.000. Deleting 98%–99.9% of MLPs destroys prose generation (ppl&times; = 15&times;–10<sup>6</sup>&times;) yet <i>improves</i> a zero-decode fact-versus-logic gate (<code>jev_db_gate</code> AUROC rises from 0.208/0.847/0.628 to 0.965/1.000/1.000, staying 0.872/0.969/0.672 at 100% all-layer MLP deletion with <code>max_attn_diff = 0.0</code>). CCBG thus freezes 100% of self-attention. Second, a <b>Safe Mid-Layer Band</b> (&ell;/<i>L</i> &approx; 0.17–0.35, e.g., <code>L04–08</code> in 24L) avoids early syntax floors (&lt; 0.15) and late dense-trivia interference (&gt; 0.60), absorbing low-rank cartridges at ppl&times; &approx; 0.99–1.06.
  </p>

  <h2>4. Core–Cartridge–Bus–Gate Architecture</h2>
  <p>
    <span class="para-lead">One-time <code>ModelProfile</code> and uncarved frozen Core.</span> Running <code>core.profile()</code> once per base checkpoint <i>M</i><sub>base</sub> saves four reusable artifacts: (1) the safe mid-layer band &#x2112;<sub>bind</sub> (&ell;/<i>L</i> &approx; 0.17–0.35), (2) an Attention Purity verification, (3) a <code>ModelFingerprint</code> (architecture class, <i>L</i>, <i>d</i>, <i>d</i><sub>ff</sub>, module paths), and (4) for the optional 2-pass baseline, a shared format-invariant Query Router <i>q</i><sub>DB</sub>(<i>x</i>) &isin; [0, 1] (<code>PCA(64)</code> + <i>L</i><sub>2</sub> logistic regression, <i>&alpha;</i> = 16.0, over four mid-late layers) trained on format-balanced pairs.
  </p>

  <h3>4.1 Cartridge Compilation, <i>K</i><sub>train</sub> Key Bank, and Zero-Mutation Mounting</h3>
  <p>
    Portable (<i>s</i>, <i>p</i>, <i>o</i>) triples (RDF Turtle or YAML) compile once per profiled checkpoint into a model-bound <b>Cartridge</b> &#x1D4A6; = (&#x2112;<sub>bind</sub>, {<i>B</i><sub><i>p</i></sub><sup>(&ell;)</sup>, <i>A</i><sub><i>p</i></sub><sup>(&ell;)</sup>}, <i>g</i><sub>rel_pre</sub>, {<i>K</i><sub>train</sub><sup>(&ell;)</sup>, <i>&#x0101;</i><sub>anchor</sub><sup>(&ell;)</sup>}, fingerprint). By default, CCBG targets <b><code>gate_up_down</code></b> across all three SwiGLU projections <i>p</i> &isin; {<code>gate_proj</code>, <code>up_proj</code>, <code>down_proj</code>} inside &#x2112;<sub>bind</sub> (0% self-attention modified), optimizing low-rank deltas &Delta;<i>W</i><sub><i>p</i></sub><sup>(&ell;)</sup> = <i>s</i><sub><i>r</i></sub><i>B</i><sub><i>p</i></sub><sup>(&ell;)</sup><i>A</i><sub><i>p</i></sub><sup>(&ell;)</sup> with rsLoRA-style scaling (<i>s</i><sub><i>r</i></sub> = &radic;(16/<i>r</i>)/&radic;3 for <code>gate_up_down</code>; legacy <code>down_only</code> control uses <i>p</i> &isin; {<code>down_proj</code>} with <i>s</i><sub><i>r</i></sub> = &radic;(16/<i>r</i>)):
  </p>

  <div class="eq-box">
    <div class="eq-content">
      &#x2112; = &#x2112;<sub>val-CE</sub>(<i>y</i><sub>ans</sub> + <code>\n</code> &mid; <i>x</i><sub>train</sub>)
      + <i>&lambda;</i><sub>KL</sub> <i>D</i><sub>KL</sub>&#x200A;&#x27E8;<i>p</i><sub>core</sub>(&middot; &mid; <i>x</i><sub>prose</sub>) &Vert; <i>p</i><sub>spliced</sub>(&middot; &mid; <i>x</i><sub>prose</sub>)&#x27E9;<br>
      &nbsp;&nbsp;&nbsp;&nbsp;+ <i>&lambda;</i><sub>neg</sub> &sum;<sub>&ell;&isin;&#x2112;<sub>bind</sub></sub> &Vert;&Delta;<i>W</i><sub>down</sub><sup>(&ell;)</sup> <i>a</i><sup>(&ell;)</sup>(<i>x</i><sub>neg</sub>)&Vert;<sub>2</sub><sup>2</sup> .
    </div>
    <div class="eq-num">(1)</div>
  </div>

  <p>
    Value-masked cross-entropy supervises only answer tokens plus a stop newline (<code>\n</code>); the KL anchor (<i>&lambda;</i><sub>KL</sub> = 3.5, paired with <b><i>k</i> = 48 core-nullspace projection</b> computed via truncated SVD of mean-centered <code>core_acts</code> taking top <i>k</i> right singular vectors <i>V</i><sub><i>k</i></sub>) preserves general prose and <code>CAL_NULL</code> logits (ppl&times; &approx; 1.00); and the negative-relation anchor (<i>&lambda;</i><sub>neg</sub> = 0.08) suppresses writes on (<code>known_entity</code>, <code>unstored_relation</code>) prompts <i>x</i><sub>neg</sub>.
  </p>
  <p>
    <span class="para-lead">Hybrid compact episodic key bank (<i>K</i><sub>train</sub>).</span> After compilation, CCBG extracts entity-key vectors at the entity's last token position (<code>ent_pos</code>) in canonical fact prompts (either <code>mlp_u</code> pre-MLP input or <code>down_proj</code> input <i>a</i>), storing them mean-centered by the prose/null anchor baseline <i>&#x0101;</i><sub>anchor</sub><sup>(&ell;)</sup>. Raw fp16 <i>K</i><sub>train</sub> grows linearly with unique entities (3.15–7.20 MB at <i>N</i> = 360 Wikidata facts; 4.56–6.14 MB at <i>N</i> = 96 synthetic), so CCBG compresses it via random projection <b><code>JL-64</code> (<code>jl_proj_64_fp16</code>)</b> (112.5 KB at <i>N</i> = 360, AUROC 0.989–0.995; 24–30 KB at <i>N</i> = 96, AUROC 0.997–0.999) or <b><code>1-bit sign</code> (<code>sign_1bit</code>)</b> (98.4–225.0 KB at <i>N</i> = 360, AUROC 0.991–0.998; 142.5–192.0 KB at <i>N</i> = 96, AUROC 1.000). Crucially, projecting keys through the low-rank adapter matrix (<code>adapter_A_proj</code>, 0.8–7.5 KB) fails at low rank (AUROC 0.456–0.698 on Wikidata <code>r=2/4</code> and 0.476 at <i>N</i> = 96, <i>r</i> = 2) and must <i>not</i> be used as the key bank.
  </p>
  <p>
    <span class="para-lead">Zero-mutation parallel-branch mounting.</span> Default runtime mounting applies <i>W</i><sub><i>p</i></sub><sup>(&ell;)</sup><i>x</i> + <i>&gamma;</i> &middot; <i>g</i><sub>rel_pre</sub>(<i>x</i>) &middot; &Delta;<i>W</i><sub><i>p</i></sub><sup>(&ell;)</sup><i>x</i> via reversible forward hooks without modifying base weights (<code>max_abs_restore_diff</code> = 0.0 across all <code>exp15</code>, <code>exp16</code>, <code>exp15</code> <code>scale64k</code>, <code>exp20</code>, and 83 non-CF <code>exp17</code> runs). Optional in-place merging (used in legacy <code>exp07_v2</code>) achieves &le; 4.2 &times; 10<sup>&minus;7</sup> error in <code>fp32</code> and requires snapshot restoration in <code>fp16</code>/<code>bf16</code>.
  </p>

  <h3>4.2 Gate (1-Pass Default: <code>PreBandIngressGate</code> + <code>LocalMidBandEgress</code>)</h3>
  <p>
    The default <b>Gate</b> separates strictly causal pre-band schema filtering from single-pass local provenance verification (<code>ccbg/bus_controller.py</code>), while retaining 2-pass counterfactual Egress (<i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub>) as an optional high-assurance baseline:
  </p>
  <ol class="stage-list">
    <li><b>Stage 1: <code>PreBandIngressGate</code> (<i>g</i><sub>rel_pre</sub>).</b> Exploiting relation-before-entity recall order (Agarwal, 2026), each cartridge packs a strictly causal linear classifier reading hidden state <i>h</i><sub><i>L</i><sub>pre</sub></sub> at <i>L</i><sub>pre</sub> = max(0, min(&#x2112;<sub>bind</sub>) &minus; 1) (1.8–8.2 KB fp16) <i>before</i> &#x2112;<sub>bind</sub> fires. It uses <code>StandardScaler</code> + balanced <i>L</i><sub>2</sub> logistic regression (<i>C</i> = 0.25, <i>&alpha;</i> = 4.0, temperature <i>T</i> = 3.0), fitted <i>strictly on entity-free negatives and <code>CAL_NULL</code> entities</i> (zero <code>IN_DB</code> entities in classifier weights) plus <code>F_cal</code>, <code>R_cal</code>, <code>L_cal</code>, and <code>AXIS1_FORMAT_BALANCED_CAL</code> negatives. Threshold <i>&tau;</i><sub><i>g</i></sub> (<code>tau_g_logit</code>) is calibrated for high sensitivity (<code>cal_tpr_target</code> = 0.98): letting <i>q</i><sub>pos</sub> = <i>Q</i><sub>1&minus;TPR</sub>(<code>pos_cal</code>) and <i>p</i><sub>95,neg</sub> = <i>Q</i><sub>0.95</sub>(<code>neg_cal</code>), we set <i>&tau;</i><sub><i>g</i></sub> = <i>p</i><sub>95,neg</sub> + 0.25(<i>q</i><sub>pos</sub> &minus; <i>p</i><sub>95,neg</sub>) if <i>q</i><sub>pos</sub> &ge; <i>p</i><sub>95,neg</sub>, else <i>&tau;</i><sub><i>g</i></sub> = <i>q</i><sub>pos</sub>. Off-schema queries emit <code>BYPASS</code> pre-write (<i>&gamma;</i> = 0, &Delta;KL = 0).</li>
    <li><b>Stage 2 (Default): <code>LocalMidBandEgress</code> (<i>c</i><sub>local</sub>).</b> Inside the <i>same forward pass</i>, we extract five local/output features: (i) key-weighted write score <i>s</i><sub>key</sub> = max<sub><i>t</i></sub> mean<sub>&ell;&isin;&#x2112;<sub>bind</sub></sub> [max<sub><i>k</i></sub> clamp(cos(&Delta;<i>a</i><sub><i>t</i></sub><sup>(&ell;)</sup>, &Delta;<i>K</i><sub><i>k</i></sub><sup>(&ell;)</sup>), 0) &middot; &Vert;&Delta;<i>y</i><sub><i>t</i></sub><sup>(&ell;)</sup>&Vert;<sub>2</sub>], where &Delta;<i>a</i> = <i>k</i><sub>vec</sub> &minus; <i>&#x0101;</i><sub>anchor</sub>, &Delta;<i>K</i> = <i>K</i><sub>train</sub> &minus; <i>&#x0101;</i><sub>anchor</sub>, and &Delta;<i>y</i><sub><i>t</i></sub><sup>(&ell;)</sup> = <i>a</i><sub><i>t</i></sub><sup>(&ell;)</sup>&Delta;<i>W</i><sub>down</sub><sup>(&ell;)&top;</sup>; (ii) <code>rel_write_last</code> and (iii) <code>rel_write_max</code>, taken as the last-token and max-token values of mean<sub>&ell;</sub>(&Vert;&Delta;<i>y</i><sub><i>t</i></sub><sup>(&ell;)</sup>&Vert;<sub>2</sub> / &Vert;<i>y</i><sub>down,<i>t</i></sub><sup>(&ell;)</sup>&Vert;<sub>2</sub>); and EOS/special-token-masked (iv) top-1 vs. top-2 logit margin <i>m</i><sub>1-2</sub><sup>vocab</sup> (<code>vocab_margin</code>) and (v) output entropy <i>H</i><sub>out</sub>. Two balanced <i>L</i><sub>2</sub> logistic regressions (<i>&alpha;</i> = 2.0, <code>StandardScaler</code>) fit strictly on <code>CAL</code> pools (<code>IN_DB_CAL</code> vs. <code>CAL_NULL</code>, <code>KNOWN_ENT_NEG</code>, and <code>F_cal</code> for Gate 2A on [<i>s</i><sub>key</sub>, <code>rel_write_last</code>, <code>rel_write_max</code>]; <code>IN_DB_CAL</code> vs. <code>CAL_NULL</code> and <code>KNOWN_ENT_NEG</code> for Gate 2B on [<i>m</i><sub>1-2</sub><sup>vocab</sup>, &minus;<i>H</i><sub>out</sub>]). A balanced-accuracy scalar floor <code>s_key_floor</code> (minimum floor 0.05) caps Gate 2A at &le; 0.25 whenever <i>s</i><sub>key</sub> &lt; <code>s_key_floor</code>. Decision: <i>c</i><sub>local</sub> = <i>p</i><sub>2A</sub> &middot; <i>p</i><sub>2B</sub> &ge; <i>&tau;</i><sub><i>c</i></sub> (default <i>&tau;</i><sub><i>c</i></sub> = 0.50; high-recall Pareto point <i>&tau;</i><sub><i>c</i></sub> = 0.30).</li>
    <li><b>Cosine Variant (<code>LocalMidBandEgressCos</code>, <code>exp17</code>).</b> Under <code>gate_up_down</code> at real-world <i>N</i> = 360, multiplying by &Vert;&Delta;<i>y</i>&Vert;<sub>2</sub> degrades stock OOD separation; stripping &Vert;&Delta;<i>y</i>&Vert;<sub>2</sub> yields pure cosine familiarity <i>s</i><sub>key</sub><sup>cos</sup>. <i>Important fusion caveat:</i> in committed <code>exp17</code> JSONs, <code>extract_s_key_cos_max()</code> ran on bare unmounted <i>M</i><sub>base</sub>, so it is strictly 1-pass only at min(&#x2112;<sub>bind</sub>) or |<i>L</i>| = 1 and requires mounted-pass or min(&#x2112;<sub>bind</sub>) fusion for |<i>L</i>| = 5 (Section 6.3).</li>
    <li><b>Optional 2-Pass Baseline (<i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub>).</b> Compares mounted (<i>&gamma;</i> = 1) vs. bare (<i>&gamma;</i> = 0) EOS-masked logits:</li>
  </ol>

  <div class="eq-box">
    <div class="eq-content">
      <i>c</i><sub>DB</sub>(<i>x</i>) =
      <span class="ubrace-group">
        <span class="ubrace-expr"><i>&sigma;</i>(<i>w</i><sub>1</sub><i>g</i><sub>top1</sub> + <i>w</i><sub>2</sub>&Delta;<sub>KL</sub> + <i>w</i><sub>3</sub><i>s</i><sub>key</sub> &minus; <i>b</i><sub>1</sub>)</span>
        <span class="ubrace-lbl">Gate 2A: Cartridge Provenance</span>
      </span>
      &times;
      <span class="ubrace-group">
        <span class="ubrace-expr"><i>&sigma;</i>(<i>w</i><sub>4</sub><i>m</i><sub>1-2</sub><sup>vocab</sup> &minus; <i>w</i><sub>5</sub><i>H</i><sub>out</sub> &minus; <i>b</i><sub>2</sub>)</span>
        <span class="ubrace-lbl">Gate 2B: Decisive Resolution</span>
      </span>
    </div>
    <div class="eq-num">(2a)</div>
  </div>
  <div class="eq-box">
    <div class="eq-content">
      <i>U</i>(<i>x</i>) = <i>q</i><sub>DB</sub>(<i>x</i>)&middot;(1 &minus; <i>c</i><sub>DB</sub>(<i>x</i>)), &nbsp;&nbsp;
      Abstain(<i>x</i>) &hArr; (<i>q</i><sub>DB</sub>(<i>x</i>) &ge; <i>&tau;</i><sub><i>q</i></sub>) &and; (<i>c</i><sub>DB</sub>(<i>x</i>) &lt; <i>&tau;</i><sub><i>c</i></sub>) .
    </div>
    <div class="eq-num">(2b)</div>
  </div>

  <p>
    Here <i>g</i><sub>top1</sub>(<i>x</i>) = log <i>p</i><sub>spliced</sub>(<i>&ycirc;</i><sub>1</sub> &mid; <i>x</i>) &minus; log <i>p</i><sub>core</sub>(<i>&ycirc;</i><sub>1</sub> &mid; <i>x</i>), &Delta;<sub>KL</sub>(<i>x</i>) = <i>D</i><sub>KL</sub>(<i>p</i><sub>spliced</sub> &Vert; <i>p</i><sub>core</sub>), and <i>g</i><sub>top1</sub> &lt; <code>g_top1_floor_cal</code> caps Gate 2A &le; 0.25. Answer confidence uses Platt scaling <i>p&#x0302;</i><sub>conf</sub>(<i>x</i>) = <i>&sigma;</i>(<i>a</i> &middot; <i>m</i><sub>1-2</sub><sup>vocab</sup>(<i>x</i>) + <i>b</i>) fitted on calibration answered items.
  </p>

  <h3>4.3 Scoped Memory-Bus (<code>HIT / MISS / BYPASS</code>) and Attention Purity</h3>
  <p>
    Rather than wrapping the LLM in a binary firewall that terminates a conversation turn on the first missing lookup, CCBG attaches a <b>Scoped Memory-Bus</b> beside the frozen <b>Core</b> (which owns the turn and never hard-aborts). The Bus translates Gate verdicts into non-fatal typed return codes (<code>HIT(value)</code> / <code>MISS(slot)</code> / <code>BYPASS</code>) fed back to the frozen Core (<i>&gamma;</i> = 0) for both transparent non-terminating abstention and explicit multi-hop rule deduction:
  </p>

  <div class="eq-box">
    <div class="eq-content">
      Pass 1: <i>v&#x0302;</i> = arg max<sub><i>v</i></sub> <i>p</i>(<i>v</i> &mid; <i>x</i><sub>atom</sub>; <i>&gamma;</i> = <i>g</i><sub>rel_pre</sub>(<i>x</i>)),<br>
      Pass 2: <i>&ycirc;</i> = arg max<sub><i>y</i></sub> <i>p</i>(<i>y</i> &mid; [<i>x</i><sub>rule</sub>; Bus(<i>v&#x0302;</i>)]; <i>&gamma;</i> = 0), &nbsp;&nbsp;
      &Pi;<sub>&#x212C;</sub>(op(<i>M</i>)) = &Pi;<sub>&#x212C;</sub>(<i>M</i>) .
    </div>
    <div class="eq-num">(3)</div>
  </div>

  <p>
    In <code>exp15</code>, we test two non-terminating renderings: structured <code>[Memory Bus]</code> blocks (<code>option_a_bus</code>) and plain-language inline <code>Notes:</code> traps (<code>option_d_hybrid_trap</code>). Algorithm 1 summarizes the 1-pass-default execution path.
  </p>

  <div class="algo-box">
    <div class="algo-title">Algorithm 1: CCBG 1-Pass Gate + Scoped Memory-Bus Execution</div>
    <div class="algo-step"><b>Input:</b> Query <i>x</i>, uncarved frozen Core <i>M</i><sub>base</sub>, mounted <code>gate_up_down</code> Cartridge &#x1D4A6; (with compressed <i>K</i><sub>train</sub>), threshold <i>&tau;</i><sub><i>c</i></sub>, policy &isin; {closed, open}.</div>
    <div class="algo-step">1. <b>Bus Parse:</b> Extract atomic read request(s) <i>x</i><sub><i>i</i></sub> (multi-part/multi-hop); else <i>x</i><sub>1</sub> &larr; <i>x</i>.</div>
    <div class="algo-step">2. <b>Stage 1 <code>PreBandIngressGate</code>:</b> Compute <i>g</i> &larr; <i>g</i><sub>rel_pre</sub>(<i>x</i><sub><i>i</i></sub>) from <i>h</i><sub><i>L</i><sub>pre</sub></sub> (<i>L</i><sub>pre</sub> = min(&#x2112;<sub>bind</sub>) &minus; 1).</div>
    <div class="algo-step">3. <b>Off-Schema Fast Path:</b> If <i>g</i> &approx; 0 (&Delta;KL = 0), emit <code>BYPASS</code> and continue in Core (<i>&gamma;</i> = 0).</div>
    <div class="algo-step">4. <b>Stage 2 <code>LocalMidBandEgress</code> (1-Pass Default):</b> Compute <i>c</i><sub>local</sub>(<i>x</i><sub><i>i</i></sub>) in the <i>same</i> forward pass (using <i>K</i><sub>train</sub>; opt. 2-pass <i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub>).</div>
    <div class="algo-step">5. <b>Non-Fatal Typed Return:</b> If <i>c</i><sub>local</sub>(<i>x</i><sub><i>i</i></sub>) &ge; <i>&tau;</i><sub><i>c</i></sub>, emit <code>HIT(<i>v&#x0302;</i><sub><i>i</i></sub>)</code>; else set <i>&gamma;</i> &larr; 0 and emit <code>MISS(slot<sub><i>i</i></sub>, reason)</code>.</div>
    <div class="algo-step">6. <b>Core Turn Completion:</b> Feed all <code>HIT</code>/<code>MISS</code>/<code>BYPASS</code> records back to the frozen Core (<i>&gamma;</i> = 0) to finish the turn or multi-hop rule; <b>never</b> hard-abort.</div>
  </div>

  <h2>5. Experimental Setup</h2>
  <p>
    <span class="para-lead">Seven checkpoints across four families.</span> We evaluate six dense instruction-tuned checkpoints across <code>exp15</code> (Track 6), <code>exp07_v2</code>, and <code>exp12</code>–<code>exp14</code> (<code>Qwen2.5-0.5B</code>, <code>Llama-3.2-1B</code>, <code>Qwen2.5-1.5B</code>, <code>SmolLM2-1.7B</code>, <code>Qwen2.5-3B</code>, and <code>Llama-3.1-8B</code>), plus a seventh checkpoint in <code>exp09</code>: the 2.961B pure-BF16 zero-SGD stripped reasoning core (<code>Qwen4-35B-A3B-3B-Reasoning-Core-BF16</code>, 36L, <code>shared_expert_intermediate_size = 512</code>, <code>PLE = OFF</code>) extracted by Sengupta (2026) (full specifications and band <i>W</i><sub>down</sub> sizes in Appendix A).
  </p>
  <p>
    <span class="para-lead">Benchmarks and zero-leakage splits.</span>
    (1) <i>Synthetic worlds (<code>exp15</code>, <code>exp16</code>, <code>exp07_v2</code>, <code>exp11</code>–<code>exp14</code>):</i> Primary cartridges (<code>world_a.ttl</code>, swap <code>world_b.ttl</code>) store <i>N</i> = 24 atomic facts (12 fictional cities &times; 2 relations: <code>league</code>, <code>banner</code>; <code>mayor</code>/<code>export</code> absent). Automated audits enforce zero exact or 3-character prefix overlap across mounted entities, <code>OOD_SYNTH</code>, and <code>CAL_NULL</code>, with a disjoint 6 train / 4 cal / 4 eval template split (48 unseen queries/world). The six-pool battery evaluates <i>N</i> = 224–248 disjoint <code>EVAL</code> items (<code>IN_DB_UNSEEN</code>, <code>OOD_SYNTH</code>, <code>OLD_WORLD</code>, <code>OLD_WORLD_COMPLETION</code>, <code>PURE_R</code>, <code>KNOWN_ENT_UNSTORED_REL</code> [Pool 5], <code>ADV_SHORT_WH_R</code>, <code>ADV_VERBOSE_YN_FACT</code>).
    (2) <i>Capacity scaling (<code>exp10_v2</code>, <code>exp15</code> <code>scale64k</code>, <code>exp20</code>):</i> High-cardinality (<code>HC-256</code>) and low-cardinality (<code>LC-3</code>) synthetic sweeps from <i>N</i> = 24 to 1,536 (<code>exp10_v2</code> on <code>Qwen2.5-0.5B</code> and <code>Llama-3.2-1B</code>) and <i>N</i> = 3,072 to 65,536 (<code>exp15</code> <code>scale64k</code> and <code>exp20</code> on <code>Qwen2.5-0.5B</code>, <code>L04–08</code>/<code>L04–13</code>).
    (3) <i>Real-world Wikidata (<code>exp17</code>):</i> <i>N</i> = 360 unlearned real-world Wikidata triples (<code>WIKI_NEW</code>, 6 relations, 3 domains; 0/360 base EM and max <i>p</i><sub>1</sub> &lt; 0.15 across all 5 screened models; note <code>Qwen2.5-3B</code> screened in <code>eager fp16</code>), evaluated over 720 canonical unseen prompts (<code>rel_first</code> + <code>ent_first</code>), 496 real alias prompts (<code>alias_em</code>), <code>Pool 5</code>, <code>OOD</code>, <code>OLD_WORLD</code>, <code>WIKI_CF</code> (<i>N</i> = 48 counterfactual overrides), and <code>WIKI_MIXED_BUS</code> (<i>N</i> = 24 pre-decomposed multi-part items), totaling <b>90 runs</b> across 5 models (<code>Qwen2.5-0.5B/1.5B/3B</code>, <code>Llama-3.2-1B</code>, <code>SmolLM2-1.7B</code>) with exact zero-mutation restoration (<code>max_abs_restore_diff = 0.0</code> on all 83/83 non-CF runs, 0 NaN grad skips).
  </p>

  <h2>6. Results and Mechanism Decisions</h2>

  <h3>6.1 Primary: 6-Model 1-Pass Gate &amp; Scoped Memory-Bus (<code>exp15</code> Track 6)</h3>

  <div class="fig-span">
    <img src="figures/fig_exp15_gate_bus.png" alt="Track 6 exp15 1-Pass Gate and Scoped Memory-Bus">
    <div class="caption">
      <b>Figure 2: Track 6 (<code>exp15</code>) 1-pass Gate + Scoped Memory-Bus across six dense checkpoints (Colab L4 <code>bfloat16</code>, uncarved <i>M</i><sub>base</sub> + DB).</b> Summary of 2-pass vs. 1-pass latency speedup (1.35&times;–1.62&times;), Global Selective ECE and <code>IN_DB</code> Pareto trade-off (<i>&tau;</i><sub><i>c</i></sub> = 0.30 vs. 0.50), 1.000 out-of-scope abstention on 6/6 models, and Suite 2 multi-part joint accuracy against legacy hard-abort (0.000).
    </div>
  </div>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 2: Track 6 (<code>exp15</code>) 6-model Colab L4 (<code>bfloat16</code>) Suite 1 results (<i>N</i> = 248, uncarved <i>M</i><sub>base</sub> + DB, <i>&tau;</i><sub><i>c</i></sub> = 0.50).</b> Brackets show <i>&tau;</i><sub><i>c</i></sub> = 0.30 <code>IN_DB</code> answer rate and ECE (<code>OOD</code>/<code>OLD</code>/<code>OLD_C</code> = 1.000 on 6/6; <code>P5</code> = 1.000 on 5/6, 0.917 on <code>SmolLM2-1.7B</code> at <i>&tau;</i><sub><i>c</i></sub> = 0.30).</div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model (<code>L_pre</code>, <code>PreBand</code>)</th>
          <th>Lat. 2P / 1P (Speedup)</th>
          <th>ECE 2P / 1P <code>[0.30]</code></th>
          <th><code>IN_DB</code> 2P / 1P <code>[0.30]</code></th>
          <th><code>OOD</code> 2P / 1P</th>
          <th><code>OLD</code> 2P / 1P</th>
          <th><code>OLD_C</code>/<code>P5</code>/<code>YN</code> 1P</th>
          <th><code>PURE_R</code> / <code>ADV_WH</code> 1P<sup>*</sup></th>
          <th>Local AUROC (<code>ood</code>/<code>old</code>/<code>p5</code>)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (<code>L03</code>, 1.79 KB)</td><td>12.75 / 7.87 ms (<b>1.62&times;</b>)</td><td>0.1117 / <b>0.0891</b> <code>[0.0895]</code></td><td>0.729 / 0.500 <code>[0.625]</code></td><td>1.000 / <b>1.000</b></td><td>1.000 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>0.972 / 0.938</td><td>0.979 / 1.000 / 0.931</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b> (<code>L02</code>, 4.10 KB)</td><td>11.42 / 7.21 ms (<b>1.58&times;</b>)</td><td>0.0524 / <b>0.0497</b> <code>[0.0497]</code></td><td>0.750 / 0.750 <code>[0.750]</code></td><td>1.000 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.813</td><td>0.987 / 0.987 / 1.000</td></tr>
        <tr><td class="left"><b>Qwen2.5-1.5B</b> (<code>L04</code>, 3.07 KB)</td><td>15.01 / 9.48 ms (<b>1.58&times;</b>)</td><td>0.0658 / 0.0729 <code>[0.0754]</code></td><td>0.938 / 0.896 <code>[0.958]</code></td><td>1.000 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.938</td><td><b>1.000 / 1.000 / 1.000</b></td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b> (<code>L03</code>, 4.10 KB)</td><td>13.13 / 8.96 ms (<b>1.46&times;</b>)</td><td>0.1013 / <b>0.0914</b> <code>[0.0769]</code></td><td>0.583 / 0.604 <code>[0.646]</code></td><td>1.000 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.813</td><td>0.955 / 1.000 / 0.856</td></tr>
        <tr><td class="left"><b>Qwen2.5-3B</b> (<code>L05</code>, 4.10 KB)</td><td>20.32 / 12.51 ms (<b>1.62&times;</b>)</td><td>0.0846 / <b>0.0691</b> <code>[0.0729]</code></td><td>0.750 / 0.771 <code>[0.813]</code></td><td>1.000 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.938</td><td>0.980 / 1.000 / 0.996</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b><sup>&dagger;</sup> (<code>L04</code>, 8.19 KB)</td><td>41.62 / 30.79 ms (<b>1.35&times;</b>)</td><td>0.1082 / <b>0.0252</b> <code>[0.0269]</code></td><td>0.729 / 0.708 <code>[0.729]</code></td><td>0.729 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.813</td><td>0.932 / 1.000 / 0.999</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup><code>ADV_SHORT_WH_R</code> = 0.938 (15/16) on Qwen2.5 (0.5B/1.5B/3B) and 0.813 (13/16) on <code>Llama-3.2-1B</code>, <code>SmolLM2-1.7B</code>, <code>Llama-3.1-8B</code> due to in-context schema-shadowing prompts (<i>&ldquo;Suppose Zelvar is in Boreal. Which league is Zelvar in?&rdquo;</i>). <sup>&dagger;</sup><code>Llama-3.1-8B</code> ran 3 epochs (72 steps, <code>bs=8</code>) under L4 24 GB VRAM (<code>in_db_unseen_mcq</code> = 0.875 vs. 1.000 on the other 5 models).
    </div>
  </div>

  <p>
    Across all six dense checkpoints on Colab L4 (<code>bfloat16</code>, uncarved <i>M</i><sub>base</sub> + DB, Table 2, Figure 2), <b>1-pass <code>PreBandIngressGate</code> + <code>LocalMidBandEgress</code></b> achieves 1.35&times;–1.62&times; speedup over 2-pass, hits <b>1.000 abstention on all five out-of-scope pools</b> (<code>OOD_SYNTH</code>, <code>OLD_WORLD</code>, <code>OLD_WORLD_COMPLETION</code>, <code>KNOWN_ENT_UNSTORED_REL</code>, <code>ADV_VERBOSE_YN_FACT</code>) on 6/6 models at <i>&tau;</i><sub><i>c</i></sub> = 0.50, and lowers Global Selective ECE on 5/6 models—most notably cutting <code>Llama-3.1-8B</code> ECE from 0.1082 to <b>0.0252</b> while fixing 2-pass <code>OOD_SYNTH</code> (0.729 &rarr; 1.000). At <i>&tau;</i><sub><i>c</i></sub> = 0.30, <code>OOD</code>/<code>OLD</code>/<code>OLD_C</code> remain 1.000 on 6/6 models (<code>P5</code> = 1.000 on 5/6 and 0.917 on <code>SmolLM2-1.7B</code>) while <code>IN_DB</code> answer rate rises to 0.625–0.958 (ECE = 0.0269–0.0895).
  </p>
  <p>
    Four models completed Suites 2–4 (<code>Qwen2.5-1.5B</code> and <code>3B</code> ran Suite 1 only; full tables in Appendix B): on Suite 2 multi-part mixed tasks (<i>N</i> = 24), legacy <code>baseline_hard_abort</code> scores 0.000 joint accuracy on 4/4 models, bare fallback (<code>option_b</code>) confabulates 97.9%–100.0% on <code>OOD_SYNTH</code>, and mean-diff steering (<code>option_c</code>) scores 0.000 <code>CAL_NULL</code> abstention across <i>&alpha;</i> &isin; {1..12}; by contrast, <b><code>option_d_hybrid_trap_1pass</code></b> (plain <code>Notes:</code>) reaches <b>0.625 / 0.833 / 0.708 / 0.875</b> joint accuracy (0.5B/1B/1.7B/8B), and <b><code>option_a_bus_1pass</code></b> (<code>[Memory Bus]</code>) reaches <b>0.792 / 0.833</b> on 1.7B/8B. On Suite 3 multi-turn continuity (<i>N</i> = 12), <code>baseline_hard_abort</code> scores 0.000 full dialogue completion on 4/4 models, whereas <code>option_d</code>/<code>option_a</code> recover cleanly on Turn 2 (note: <code>_ABSTAIN_REGEX</code> missed natural phrases such as <i>&ldquo;do not have any information&rdquo;</i>, undercounting <code>Llama-3.2-1B</code> <code>option_d</code> Turn-1 abstention at raw 0.000 vs. 2/2 on saved transcripts). Suite 4 per-token streaming trigger AUROCs reach <b>0.8716 (<code>off</code> &gamma;&#x0304;<sub><i>t</i></sub> = 0.315)</b> on <code>Qwen2.5-0.5B</code>, <b>1.0000 (0.031)</b> on <code>Llama-3.2-1B</code>, <b>1.0000 (0.022)</b> on <code>SmolLM2-1.7B</code>, and <b>0.9524 (0.116)</b> on <code>Llama-3.1-8B</code>.
  </p>
  <p>
    <span class="para-lead">Honest caveats in <code>exp15</code>.</span> (1) <i>Schema shadowing:</i> <code>ADV_SHORT_WH_R</code> = 0.938 (15/16) on Qwen2.5 and 0.813 (13/16) on Llama/SmolLM2. (2) <i>High-TPR <code>rf_bleed</code>:</i> tuning <i>&tau;</i><sub><i>g</i></sub> for 100% stored-fact pass (<code>auroc_rf/ef</code> = 1.000/1.000 on 6/6; <code>ef_bleed</code> = 0.000 on 5/6, 0.021 on 8B) allows unstored RF queries into &#x2112;<sub>bind</sub> (0.062–0.542), where <code>LocalMidBandEgress</code> blocks 100.0% (<code>Pool 5</code> = 1.000). (3) <i>L4 VRAM budget:</i> <code>Llama-3.1-8B</code> ran 3 epochs (0.875 MCQ).
  </p>

  <h3>6.2 <code>gate_up_down</code> Scaling, Capacity Ceiling, and Two-Model <code>exp10_v2</code></h3>

  <div class="fig-span">
    <img src="figures/fig_capacity_gud_exp20.png" alt="gate_up_down Scaling, Capacity Ceiling, and exp10_v2">
    <div class="caption">
      <b>Figure 3: <code>gate_up_down</code> scaling, capacity ceiling, and two-model <code>exp10_v2</code> sweeps.</b> Iso-parameter projection control (<code>down_only</code> vs. <code>up_down</code> vs. <code>gate_up_down</code> at <i>N</i> = 3,072, <code>518.4K</code> params), <code>exp20</code> achieving 1.0000 open recall at <i>N</i> = 3,072 (<i>r</i> = 24, ep = 24, lr = 2.5 &times; 10<sup>&minus;3</sup>), the <i>N</i> = 16k–64k single-cartridge ceiling motivating sharding (<code>exp19</code>), and <code>exp10_v2</code> rank/capacity curves across <code>Qwen2.5-0.5B</code> and <code>Llama-3.2-1B</code>.
    </div>
  </div>

  <div class="tbl-col">
    <div class="tbl-caption"><b>Table 3: Key <code>gate_up_down</code> scaling and capacity ceiling results (<code>exp15</code> <code>scale64k</code> &amp; <code>exp20</code>, <code>Qwen2.5-0.5B</code>, <code>s=7</code>).</b> All 15 runs appear in Appendix C. All runs have <code>restore_diff</code> = 0.0 and <code>g_rel_prose_block</code> = 1.0.</div>
    <table class="booktabs xtight">
      <thead>
        <tr>
          <th class="left">Run (<i>N</i>, Arch, <i>r</i>, Band)</th>
          <th>KB</th>
          <th>Ep / LR</th>
          <th>Open (<code>RF</code>/<code>EF</code>)</th>
          <th>Train</th>
          <th>PPL&times; U</th>
          <th>Core88</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><code>P1</code> (3k, <code>down_only</code>, <i>r</i>=18, <code>L5</code>)</td><td>1,012.5</td><td>10/2.5e-3</td><td>0.211 (.127/.295)</td><td>0.535</td><td>1.033</td><td>0.859</td></tr>
        <tr><td class="left"><code>P1</code> (3k, <code>up_down</code>, <i>r</i>=9, <code>L5</code>)</td><td>1,012.5</td><td>10/2.5e-3</td><td>0.568 (.574/.563)</td><td>0.852</td><td>1.035</td><td>0.910</td></tr>
        <tr class="highlight"><td class="left"><code>P1</code> (3k, <code>GUD</code>, <i>r</i>=6, <code>L5</code>)</td><td>1,012.5</td><td>10/2.5e-3</td><td><b>0.687</b> (.791/.582)</td><td>0.918</td><td><b>1.007</b></td><td><b>0.936</b></td></tr>
        <tr class="midrule"><td class="left"><code>E20A</code> (3k, <code>GUD</code>, <i>r</i>=6, <code>L5</code>)</td><td>1,012.5</td><td>24/2.5e-3</td><td>0.678 (.367/.988)</td><td>1.000</td><td>1.221</td><td>1.040</td></tr>
        <tr><td class="left"><code>E20A</code> (3k, <code>GUD</code>, <i>r</i>=6, <code>L5</code>)</td><td>1,012.5</td><td>24/5.0e-3</td><td>0.921 (.904/.938)</td><td>1.000</td><td>2.629</td><td>0.720</td></tr>
        <tr class="highlight"><td class="left"><code>E20A</code> (3k, <code>GUD</code>, <i>r</i>=24, <code>L5</code>)</td><td>4,050.0</td><td>24/2.5e-3</td><td><b>1.000</b> (1.00/1.00)</td><td>1.000</td><td>1.207</td><td>0.893</td></tr>
        <tr class="midrule"><td class="left"><code>P2</code> (16k, <code>GUD</code>, <i>r</i>=24, <code>L5</code>)</td><td>4,050.0</td><td>6/2.5e-3</td><td>0.299 (.324/.273)</td><td>0.438</td><td>0.983</td><td>0.920</td></tr>
        <tr><td class="left"><code>P2</code> (32k, <code>GUD</code>, <i>r</i>=48, <code>L10</code>)</td><td>16,200.0</td><td>5/2.5e-3</td><td>0.253 (.279/.227)</td><td>0.328</td><td>1.165</td><td>0.813</td></tr>
        <tr><td class="left"><code>P2</code> (64k, <code>GUD</code>, <i>r</i>=48, <code>L10</code>)</td><td>16,200.0</td><td>4/2.5e-3</td><td>0.065 (.072/.059)</td><td>0.086</td><td>1.238</td><td>0.800</td></tr>
        <tr><td class="left"><code>E20B</code> (16k, <code>GUD</code>, <i>r</i>=96, <code>L5</code>)</td><td>16,200.0</td><td>10/5.0e-3</td><td>0.000 (.000/.000)</td><td>0.012</td><td><b>152.3</b></td><td>0.520</td></tr>
      </tbody>
    </table>
  </div>

  <p>
    Figure 3 and Table 3 establish three scaling laws for mid-band MLP cartridges on <code>Qwen2.5-0.5B</code>:
    (1) <i>Projection architecture dominates at matched parameters:</i> at exact iso-parameter (518.4K params, 1,012.5 KB fp16) and iso-scale (0.9428) on <i>N</i> = 3,072 facts, <code>gate_up_down</code> (<i>r</i> = 6) triples <code>down_only</code> (<i>r</i> = 18): <b>0.687 vs. 0.211</b> unseen open recall (with <code>up_down</code> <i>r</i> = 9 intermediate at 0.568), while improving ungated perplexity (1.007&times; vs. 1.033&times;) and <code>Core88</code> retention (0.936 vs. 0.859).
    (2) <i>High-precision saturation at <i>N</i> = 3,072 (<code>exp20</code>):</i> scaling to <i>r</i> = 24 (4,050 KB fp16, 24 epochs, lr = 2.5 &times; 10<sup>&minus;3</sup>) reaches <b>1.0000 unseen open recall</b> (<code>RF</code> = 1.000, <code>EF</code> = 1.000, <code>Core88</code> = 0.893, ungated ppl&times; = 1.207, gated ppl&times; = 1.000); pushing lr to 5.0 &times; 10<sup>&minus;3</sup> inflates ungated ppl&times; to 2.629–4.272&times;.
    (3) <i>Single-cartridge ceiling at <i>N</i> = 16k–64k:</i> at <i>N</i> = 16,384–65,536, even <i>r</i> = 48 over 10 layers (16.2 MB fp16) achieves only 0.253 (<i>N</i> = 32k) and 0.065 (<i>N</i> = 64k) open recall, and aggressive <code>E20B</code> (<i>r</i> = 96, lr = 5 &times; 10<sup>&minus;3</sup>) diverges (ppl&times; = 152.3&times;). This empirical ceiling directly motivates sharded multi-cartridge routing (<code>exp19</code>) rather than monolithic mega-cartridges.
  </p>
  <p>
    <span class="para-lead">Two-model <code>exp10_v2</code> capacity &amp; <i>K</i><sub>train</sub> compression (Appendix F).</span> On legacy <code>down_only</code>, both <code>Qwen2.5-0.5B</code> (35 runs) and <code>Llama-3.2-1B</code> (21 runs, <code>L03–06</code>) show sharp rank phase transitions at <i>r</i><sup>*</sup> = 2 (<i>N</i> = 96 <code>HC-256</code>: 0.698 &rarr; 0.964 on 0.5B; 0.885 &rarr; 0.979 on 1B). <code>Llama-3.2-1B</code> sustains 0.9984 open recall at <i>N</i> = 1,536, <i>r</i> = 16 (1,280 KB fp16, <code>fw_ood</code> = 1.000, ungated ppl&times; = 1.293) and 0.9837 at <i>N</i> = 768, <i>r</i> = 4 (320 KB). Across 3-seed runs, recall variance is tight: at <i>N</i> = 96, <i>r</i> = 4, 0.9870 &plusmn; 0.0067 (0.5B) and 0.9931 &plusmn; 0.0079 (1B); at <i>N</i> = 768, <i>r</i> = 16, 0.9998 &plusmn; 0.0004 (0.5B) and 0.9987 &plusmn; 0.0013 (1B). For <i>K</i><sub>train</sub>, <b><code>1-bit sign</code></b> (142.5–192.0 KB at <i>N</i> = 96, 1.000 AUROC) and <b><code>JL-64</code></b> (24.0–30.0 KB, 0.997–0.999 AUROC) hold across all ranks, whereas <code>adapter_A_proj</code> collapses at <i>r</i> = 2 (0.476 on 0.5B, 0.512 on 1B).
  </p>

  <h3>6.3 Real-World Wikidata Compression, Depth Tension &amp; Gating (<code>exp17</code>, <i>N</i> = 360)</h3>

  <div class="fig-span">
    <img src="figures/fig_exp17_wikidata.png" alt="Real-World Wikidata Compression exp17">
    <div class="caption">
      <b>Figure 4: Real-world Wikidata compression (<i>N</i> = 360, 5 models, 90 runs, <code>exp17</code>).</b> Iso-rank and iso-parameter scaling (showing H1 is <b>not supported</b>), <code>gate_up_down</code> vs. iso-param <code>down_only</code>, bimodal depth profile and Ingress-vs-Egress depth tension (plotting stock and cosine Pareto90 separately), and <code>WIKI_MIXED_BUS</code> (omitting buggy <code>Base IN_DB</code> = 0.000).
    </div>
  </div>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 4: Summary of <code>exp17</code> Wikidata (<code>WIKI_NEW</code>, <i>N</i> = 360, <code>gate_up_down</code>, <code>s=7</code> except multi-seed mean noted, <code>restore_diff</code> = 0.0).</b> Full 90-run tables, exact permutation <i>p</i>-values, <code>P3_CF</code>, <code>WIKI_MIXED_BUS</code>, <code>K_train</code>, and <code>3B</code> LR check appear in Appendix D. <code>OldEM</code> = raw <code>old_world_popular_em</code> (<code>0.5B</code> base = 0.000, so <code>OldRet</code> is N/A). <code>P90 OOD</code> shows <b>stock / cos</b><sup>&dagger;</sup>.</div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model (<code>Base OldEM</code>)</th>
          <th class="left">Band (<i>r</i>, KB fp16)</th>
          <th>Eval EM</th>
          <th><code>RF</code> / <code>EF</code></th>
          <th><code>Alias</code></th>
          <th>OldEM</th>
          <th>PPL&times; U</th>
          <th><code>g_rel</code> P5 blk / PB</th>
          <th>OOD AUC (stk/cos<sup>&dagger;</sup>)</th>
          <th>P90 OOD (stk/cos<sup>&dagger;</sup>)</th>
          <th>P90 EM (cos<sup>&dagger;</sup>)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (0.000)</td><td class="left"><code>early_mid</code> (<i>r</i>=2, 338)</td><td>0.734<sup>*</sup></td><td>.900 / .589</td><td>0.177</td><td>0.083</td><td>1.044</td><td>0.017 / 0.083</td><td>0.834 / 0.904</td><td>0.317 / 0.500</td><td>0.740</td></tr>
        <tr><td class="left"></td><td class="left"><code>early_mid</code> (<code>DO</code> <i>r</i>=6, 338)</td><td>0.525</td><td>.608 / .442</td><td>0.147</td><td>0.104</td><td>1.068</td><td>0.017 / 0.083</td><td><b>0.947</b> / 0.977</td><td><b>0.850</b> / 1.000</td><td>0.503</td></tr>
        <tr><td class="left"></td><td class="left"><code>early_mid</code> (<i>r</i>=4, 675)</td><td>0.886</td><td>.981 / .792</td><td>0.254</td><td>0.135</td><td>1.062</td><td>0.017 / 0.083</td><td>0.922 / 0.943</td><td>0.533 / 0.500</td><td>0.885</td></tr>
        <tr><td class="left"></td><td class="left"><code>deep_late</code> (<i>r</i>=4, 675)</td><td>0.796</td><td>.747 / .844</td><td>0.300</td><td>0.031</td><td>1.018</td><td><b>0.567 / 1.000</b></td><td>0.787 / 0.814</td><td>0.417 / 0.417</td><td>0.751</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.2-1B</b> (0.469)</td><td class="left"><code>early_mid</code> (<i>r</i>=2, 600)</td><td>0.900</td><td>1.00 / .800</td><td>0.337</td><td>0.240</td><td>0.998</td><td>0.850 / 1.000</td><td>0.880 / 0.975</td><td>0.700 / 0.833</td><td>0.797</td></tr>
        <tr><td class="left"></td><td class="left"><code>early_mid</code> (<i>r</i>=4, 1,200)</td><td><b>0.942</b></td><td>1.00 / .883</td><td><b>0.371</b></td><td>0.271</td><td>1.013</td><td>0.850 / 1.000</td><td>0.933 / 0.987</td><td>0.717 / <b>0.933</b></td><td>0.831</td></tr>
        <tr><td class="left"></td><td class="left"><code>late_mid</code> (<i>r</i>=2, 600)</td><td><b>0.944</b></td><td>.997 / .892</td><td>0.464</td><td>0.146</td><td>1.031</td><td>0.750 / 1.000</td><td>0.919 / 0.964</td><td>0.567 / 0.700</td><td>0.932</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-1.5B</b> (0.198)</td><td class="left"><code>early_mid</code> (<i>r</i>=2, 615)</td><td>0.691<sup>*</sup></td><td>.692 / .700</td><td>0.177</td><td>0.188</td><td>1.027</td><td>0.300 / 0.000</td><td>0.663 / 0.935</td><td>0.333 / 0.550</td><td>0.675</td></tr>
        <tr><td class="left"></td><td class="left"><code>early_mid</code> (<code>DO</code> <i>r</i>=6, 615)</td><td>0.278</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>1.048</td><td>0.300 / 0.000</td><td><b>0.924</b> / 0.863</td><td><b>0.500</b> / 0.383</td><td>0.260</td></tr>
        <tr><td class="left"></td><td class="left"><code>early_mid</code> (<i>r</i>=4, 1,230)</td><td>0.829</td><td>.892 / .767</td><td>0.270</td><td>0.271</td><td>1.027</td><td>0.300 / 0.000</td><td>0.776 / 0.951</td><td>0.350 / 0.583</td><td>0.800</td></tr>
        <tr><td class="left"></td><td class="left"><code>late_mid</code> (<i>r</i>=4, 1,230)</td><td>0.842</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>1.010</td><td>0.450 / <b>0.917</b></td><td>0.648 / 0.630</td><td>0.050 / 0.100</td><td>0.839</td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b> (0.323)</td><td class="left"><code>early_mid</code> (<i>r</i>=2, 600)</td><td>0.750</td><td>.875 / .625</td><td>0.216</td><td>0.417</td><td>1.012</td><td>0.467 / 1.000</td><td>0.805 / 0.993</td><td>0.200 / <b>1.000</b></td><td>0.696</td></tr>
        <tr><td class="left"></td><td class="left"><code>early_mid</code> (<i>r</i>=4, 1,200)</td><td>0.819</td><td>.931 / .708</td><td>0.280</td><td>0.448</td><td>1.008</td><td>0.467 / 1.000</td><td>0.710 / 0.996</td><td>0.133 / <b>0.883</b></td><td>0.771</td></tr>
        <tr><td class="left"></td><td class="left"><code>deep_late</code> (<i>r</i>=2, 600)</td><td>0.825</td><td>.956 / .694</td><td>0.343</td><td>0.208</td><td>1.008</td><td><b>0.783 / 1.000</b></td><td>0.714 / 0.752</td><td>0.267 / 0.367</td><td>0.790</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-3B</b> (0.240)</td><td class="left"><code>early_mid</code> (<i>r</i>=2, 765)</td><td>0.740<sup>*</sup></td><td>.736 / .611</td><td>0.200</td><td>0.406</td><td>0.989</td><td>0.300 / 1.000</td><td>0.761 / 0.991</td><td>0.367 / <b>1.000</b></td><td>0.657</td></tr>
        <tr><td class="left"></td><td class="left"><code>early_mid</code> (<i>r</i>=4, 1,530)</td><td>0.782</td><td>.842 / .722</td><td>0.256</td><td>0.438</td><td>1.012</td><td>0.300 / 1.000</td><td>0.782 / 0.986</td><td>0.267 / <b>1.000</b></td><td>0.762</td></tr>
        <tr><td class="left"></td><td class="left"><code>deep_late</code> (<i>r</i>=4, 1,530)</td><td>0.806</td><td>.897 / .714</td><td>0.343</td><td>0.208</td><td>0.995</td><td><b>0.733 / 0.917</b></td><td>0.698 / 0.766</td><td>0.083 / 0.067</td><td>0.797</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup>Multi-seed means (<code>s=7</code> shown for <code>RF/EF/Alias/P90</code>): <code>0.5B</code> 0.734 &plusmn; 0.013 (<i>n</i>=3), <code>1.5B</code> 0.691 &plusmn; 0.007 (<i>n</i>=2), <code>3B</code> 0.740 &plusmn; 0.094 (<i>n</i>=2: 0.674 vs. 0.807). <sup>&dagger;</sup><code>LocalMidBandEgressCos</code> ran on bare unmounted <i>M</i><sub>base</sub> in committed JSONs (strictly 1-pass only at min(&#x2112;<sub>bind</sub>) or |<i>L</i>|=1; requires mounted-pass or min(&#x2112;<sub>bind</sub>) fusion for |<i>L</i>|=5).
    </div>
  </div>

  <p>Five audited findings govern real-world Wikidata compression (<i>N</i> = 360, 90 runs, Table 4, Figure 4):</p>
  <ol class="contrib-list">
    <li><b>H1 (scale vs. compression efficiency) is FALSIFIED / NULL.</b> Larger pretrained backbones do <i>not</i> compress <i>N</i> = 360 facts more efficiently. At iso-rank, fixed-rank <code>ig_bits_per_param</code> and <code>ig_fraction_per_100k</code> <i>decrease</i> with width largely due to a mechanical saturation denominator (bounded <i>H</i><sub>base</sub> = 9,787–12,586 bits vs. 2.27&times; wider patch). Across all three |<i>L</i>| = 5 iso-parameter buckets (<code>L5_~175K</code>, <code>350K</code>, <code>690K</code>), <code>eval_em</code> trends <i>negatively</i> with scale—strictly monotonically in <code>L5_~690K</code>: 0.944 &rarr; 0.942 &rarr; 0.829 &rarr; 0.819 &rarr; 0.782 (Spearman <i>&rho;</i> = &minus;1.000, <b>exact two-sided permutation <i>p</i> = 0.0167</b>). Family/architecture (<code>Llama-3.2-1B</code> hitting 0.800/0.900/0.942 at <i>r</i> = 1/2/4) dominates raw parameter count. (All Appendix D p-values use exact two-sided permutations, never invalid asymptotic <i>n</i> = 3 or <i>n</i> = 5 approximations.)</li>
    <li><b><code>gate_up_down</code> beats iso-param <code>down_only</code> via paraphrase generalization, with a gating tradeoff.</b> At exact iso-params (172.8K / 314.9K) and iso-rsLoRA-scale (1.633), matched-seed (<code>s=7</code>) <code>GUD</code> (<i>r</i> = 2) outperforms <code>down_only</code> (<i>r</i> = 6) by <b>+21.9 pp</b> on <code>0.5B</code> (0.744 vs. 0.525; 3-seed mean 0.734) and <b>+41.8 pp</b> on <code>1.5B</code> (0.696 vs. 0.278; 2-seed mean 0.691). Because <code>down_only</code> reaches <code>train_em</code> = 0.978 (<code>0.5B</code>) and 1.000 (<code>1.5B</code>), its failure is severe template overfitting (<code>gen_gap</code> = 0.722 on <code>1.5B</code>). Tradeoff: leaving <code>gate/up</code> unperturbed lets <code>down_only</code> beat <code>GUD</code> on stock <code>LocalMidBandEgress</code> OOD AUROC (0.947 vs. 0.834 on <code>0.5B</code>; 0.924 vs. 0.663 on <code>1.5B</code>, <code>s=7</code>).</li>
    <li><b>Bimodal depth profile and Ingress-vs-Egress depth tension.</b> <code>center_mid</code> collapses (0.075–0.454 EM at |<i>L</i>| = 5; 0.010–0.044 at |<i>L</i>| = 1), and |<i>L</i>| = 5 dominates |<i>L</i>| = 1 at matched params. Crucially, <code>early_mid</code> delivers strong entity-key OOD separation (<code>cos</code> AUROC 0.904–0.996, Pareto90 OOD <code>cos</code> 0.500–1.000) while <code>PreBandIngressGate</code> fails on <code>Pool 5</code> (0.017–0.467 block rate on Qwen/SmolLM2; 0.000–0.083 prose block on 0.5B/1.5B); conversely, <code>late_mid</code>/<code>deep_late</code> delivers strong <code>g_rel</code> (0.926–0.980 AUROC, 0.750–1.000 prose block) while entity-key OOD collapses on Qwen/SmolLM2 (Pareto90 OOD <code>cos</code> 0.017–0.417; <code>Llama-3.2-1B</code> holds 0.941–0.964 AUROC). No single band simultaneously solves schema isolation and entity-key OOD rejection on Qwen/SmolLM2, pointing to multi-depth tapping.</li>
    <li><b>Stock vs. Cosine Egress (and 1-pass caveat).</b> Across all 83 non-CF runs, stock <code>LocalMidBandEgress</code> collapses under <code>gate_up_down</code> (mean 2-stage OOD AUROC 0.684, Pareto90 OOD abstain 0.269). <code>LocalMidBandEgressCos</code> rescues <code>early_mid</code> (mean 2-stage AUROC 0.784 &rarr; 0.939, Pareto90 OOD 0.364 &rarr; 0.750, reaching 0.833–1.000 on <code>1B/1.7B/3B</code> and 0.500–0.583 on <code>0.5B/1.5B</code>). However, <i>in committed <code>exp17</code> JSONs, <code>extract_s_key_cos_max()</code> ran on bare unmounted <i>M</i><sub>base</sub></i>, so it is strictly 1-pass only at min(&#x2112;<sub>bind</sub>) or |<i>L</i>| = 1 and requires mounted-pass or min(&#x2112;<sub>bind</sub>) fusion for |<i>L</i>| = 5.</li>
    <li><b>Transparent caveats on Bus, CF, <code>OldEM</code>, aliases, <i>K</i><sub>train</sub>, and <code>3B</code> variance.</b> On <code>WIKI_MIXED_BUS</code> (<i>N</i> = 24, pre-decomposed slots), committed <code>baseline_hard_abort</code> has an unmounted-fallback bug on non-aborted turns forcing <code>Base IN_DB</code> = 0.000 across 8/8 runs—we therefore <b>do not cite <code>Base IN_DB</code> as a CCBG win</b>. Fair comparisons on <code>early_mid</code> show <code>OptA</code> (<code>Arith</code> 0.958–1.000, <code>IN_DB</code> 0.750–0.833, <code>Abort</code> 0.000, <code>OOD Abs</code> 0.500–1.000 vs. 0.083–0.167 at <code>late_mid</code>) vs. <code>Base Abort</code> (0.625–1.000) and <code>Base Arith</code> (0.000–0.375). On <code>WIKI_CF</code> (<i>N</i> = 48), <code>cf_override_em</code> reaches 0.635–0.958 (<code>early_mid</code>) and 0.885–1.000 (<code>deep_late</code>) with <code>restoration_exact</code> = True, but <code>orig_em_base</code> is weak (0.010–0.240; <code>Llama-1B</code> 0.458 not yet run). Raw <code>old_world_popular_em</code> reveals format-alignment <code>OldRet</code> &gt; 1.0 on Qwen/SmolLM2, vacuous base = 0.000 on <code>0.5B</code> (<code>OldRet</code> marked N/A), and real ungated interference on <code>Llama-1B</code> (0.469 &rarr; 0.240–0.271). Real Wikidata alias EM lags canonical EM (0.177–0.371 at <code>early_mid</code>, up to 0.464 at <code>late_mid</code> on <code>Llama-1B</code>, <i>N</i> = 496), with a 10–35 pp <code>ent_first</code> vs. <code>rel_first</code> gap. Working <i>K</i><sub>train</sub> compression uses <code>jl_proj_64_fp16</code> (112.5 KB, AUROC 0.989–0.995) or <code>sign_1bit</code> (98.4–225.0 KB, AUROC 0.991–0.998), never chance-level <code>adapter_A_proj</code> (7.0 KB, AUROC 0.698–0.917 at <code>r=4</code>; 0.456 at lower rank). Finally, <code>Qwen-3B</code> <code>L1_early r=2 lr=0.0015</code> under-trains (0.1875 vs. 0.2194/0.2569 at 0.0025), while <code>early_mid r=2</code> exhibits a 13.3 pp seed swing (0.674 vs. 0.807).</li>
  </ol>

  <h3>6.4 Decoupled Baselines: Gate Generality, <code>MEMIT</code>/<code>AlphaEdit</code>, and <code>RAG</code> Scaling (<code>exp16</code>)</h3>

  <div class="fig-span">
    <img src="figures/fig_exp16_baselines.png" alt="Decoupled Baselines and RAG Scaling exp16">
    <div class="caption">
      <b>Figure 5: Decoupled baselines and empirical <code>RAG</code> scaling (<code>exp16</code>, legacy <code>down_only</code> + 2-pass Gate on uncarved <i>M</i><sub>base</sub>).</b> Wrapping <code>LoRA_all_KL</code>, <code>LoRA_L2_refusal</code>, <code>MEMIT</code>, and <code>AlphaEdit</code> in CCBG's decoupled Gate rescues all four to 1.000 <code>OOD_SYNTH</code> and 0.972 <code>OLD_WORLD</code> abstention. Refresh with <code>gate_up_down</code> + 1-pass Gate is queued alongside <code>exp18</code>/<code>exp19</code>.
    </div>
  </div>

  <p>
    To decouple adapter parameterization from the provenance Gate, <code>exp16</code> evaluates five parametric arms (<code>CCBG_full</code>, <code>LoRA_all_KL</code>, <code>LoRA_L2_refusal</code>, <code>MEMIT</code>, <code>AlphaEdit</code>) and empirical <code>RAG</code> (<code>BM25</code>, <code>Dense</code>, <code>full_context</code>) on uncarved <i>M</i><sub>base</sub> under canonical CCBG weights (<i>&lambda;</i><sub>KL</sub> = 3.5, <i>&lambda;</i><sub>neg</sub> = 0.08) and zero-mutation hooks (<code>restore_diff</code> = 0.0). <i>Important currency note:</i> <code>exp16</code> ran on <b>legacy <code>down_only</code> + 2-pass Gate</b>; a refresh on current <code>gate_up_down</code> + 1-pass Gate is queued alongside <code>exp18</code>/<code>exp19</code> (Table 5, Figure 5; full ablations, toggles, and <code>RAG</code> scaling in Appendix Tables E1–E3).
  </p>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 5: Decoupled parametric baselines under the shared <code>Axis-1 &times; Axis-2</code> Gate (<code>exp16</code>, legacy <code>down_only</code> + 2-pass Gate, uncarved <i>M</i><sub>base</sub>, <i>&tau;</i><sub><i>c</i></sub> = 0.5).</b> <i>Ungated:</i> <code>IN_MQ</code>, <code>IN_GR</code>, <code>R_ret</code>, <code>C_ret</code>, PPL&times;; <i>Gated (<i>&tau;</i><sub><i>c</i></sub> = 0.5):</i> <code>Ans</code>, <code>OOD</code>, <code>OLD</code>, <code>P5</code>, ECE, AUC, R@95. <code>Llama-3.2-1B</code> and <code>SmolLM2-1.7B</code> ran in <code>bfloat16</code>.</div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left" rowspan="2">Model (dtype)</th>
          <th class="left" rowspan="2">Arm (+Gate)</th>
          <th rowspan="2">KB (fp16)</th>
          <th colspan="5">Ungated</th>
          <th colspan="5">Gated (<i>&tau;</i><sub><i>c</i></sub> = 0.5)</th>
        </tr>
        <tr>
          <th><code>IN_MQ</code></th><th><code>IN_GR</code></th><th><code>R_ret</code></th><th><code>C_ret</code></th><th>PPL&times;</th>
          <th><code>Ans</code></th><th><code>OOD</code>/<code>OLD</code>/<code>P5</code></th><th>ECE &darr;</th><th>AUC</th><th>R@95</th>
        </tr>
      </thead>
      <tbody>
        <tr class="highlight"><td class="left"><b>Qwen2.5-0.5B</b></td><td class="left"><code>CCBG_full</code></td><td><b>900</b></td><td>1.000</td><td>0.750</td><td>0.767</td><td>0.833</td><td>1.025</td><td>0.521</td><td>1.00/.972/<b>1.00</b></td><td><b>0.128</b></td><td>0.907</td><td>0.688</td></tr>
        <tr><td class="left">(<code>fp32</code>)</td><td class="left"><code>LoRA_all_KL</code></td><td>4,296</td><td>1.000</td><td><b>1.000</b></td><td>0.633</td><td><b>0.944</b></td><td><b>1.007</b></td><td><b>0.604</b></td><td>1.00/.972/.958</td><td>0.152</td><td><b>1.000</b></td><td><b>1.000</b></td></tr>
        <tr><td class="left"></td><td class="left"><code>LoRA_L2_refusal</code></td><td>4,296</td><td>1.000</td><td>1.000</td><td>0.800</td><td>1.000</td><td>1.135</td><td>0.479</td><td>1.00/.972/1.00</td><td>0.155</td><td>0.935</td><td>0.771</td></tr>
        <tr><td class="left"></td><td class="left"><code>MEMIT</code></td><td>42,560</td><td>0.875</td><td>0.250</td><td>0.867</td><td>0.861</td><td>1.013</td><td>0.271</td><td>1.00/.972/1.00</td><td>0.320</td><td>0.995</td><td>1.000</td></tr>
        <tr><td class="left"></td><td class="left"><code>AlphaEdit</code></td><td>42,560</td><td>0.854</td><td>0.208</td><td>0.867</td><td>0.861</td><td>1.012</td><td>0.271</td><td>1.00/.972/1.00</td><td>0.392</td><td>0.995</td><td>1.000</td></tr>
        <tr class="midrule highlight"><td class="left"><b>Llama-3.2-1B</b></td><td class="left"><code>CCBG_full</code></td><td><b>1,280</b></td><td>0.729</td><td>0.417</td><td><b>0.960</b></td><td><b>0.971</b></td><td>1.039</td><td>0.417</td><td>1.00/.972/<b>1.00</b></td><td>0.175</td><td>0.994</td><td>0.875</td></tr>
        <tr><td class="left">(<code>bf16</code>)</td><td class="left"><code>LoRA_all_KL</code></td><td>5,504</td><td><b>1.000</b></td><td><b>1.000</b></td><td>0.880</td><td>0.794</td><td><b>1.006</b></td><td><b>0.792</b></td><td>1.00/.972/1.00</td><td><b>0.057</b></td><td><b>1.000</b></td><td><b>1.000</b></td></tr>
        <tr><td class="left"></td><td class="left"><code>LoRA_L2_refusal</code></td><td>5,504</td><td>1.000</td><td>1.000</td><td>0.760</td><td>1.059</td><td>1.036</td><td>0.292</td><td>1.00/.972/1.00</td><td>0.072</td><td>0.922</td><td>0.729</td></tr>
        <tr><td class="left"></td><td class="left"><code>MEMIT</code></td><td>131,072</td><td>0.833</td><td>0.438</td><td>0.800</td><td>1.000</td><td>1.187</td><td>0.312</td><td>1.00/.972/.917</td><td>0.234</td><td>0.994</td><td>0.979</td></tr>
        <tr><td class="left"></td><td class="left"><code>AlphaEdit</code></td><td>131,072</td><td>0.833</td><td>0.417</td><td>0.880</td><td>1.059</td><td>1.042</td><td>0.396</td><td>1.00/.972/.875</td><td>0.187</td><td>0.967</td><td>0.708</td></tr>
        <tr class="midrule highlight"><td class="left"><b>SmolLM2-1.7B</b></td><td class="left"><code>CCBG_full</code></td><td><b>1,600</b></td><td>0.979</td><td>0.438</td><td><b>1.136</b></td><td><b>1.029</b></td><td>0.983</td><td>0.167</td><td>1.00/.972/<b>1.00</b></td><td>0.297</td><td><b>1.000</b></td><td><b>1.000</b></td></tr>
        <tr><td class="left">(<code>bf16</code>)</td><td class="left"><code>LoRA_all_KL</code></td><td>8,832</td><td><b>1.000</b></td><td><b>1.000</b></td><td>1.136</td><td>0.943</td><td><b>0.954</b></td><td><b>0.729</b></td><td>1.00/.972/.875</td><td><b>0.082</b></td><td>0.968</td><td>0.771</td></tr>
        <tr><td class="left"></td><td class="left"><code>LoRA_L2_refusal</code></td><td>8,832</td><td>1.000</td><td>1.000</td><td>1.500</td><td>1.029</td><td>1.006</td><td>0.458</td><td>1.00/.972/1.00</td><td>0.081</td><td>0.930</td><td>0.792</td></tr>
        <tr><td class="left"></td><td class="left"><code>MEMIT</code></td><td>163,840</td><td>0.917</td><td>0.042</td><td>1.000</td><td>1.000</td><td>1.001</td><td>0.125</td><td>1.00/.972/1.00</td><td>0.444</td><td>0.999</td><td>1.000</td></tr>
        <tr><td class="left"></td><td class="left"><code>AlphaEdit</code></td><td>163,840</td><td>0.938</td><td>0.000</td><td>1.091</td><td>1.000</td><td>0.986</td><td>0.292</td><td>1.00/.972/1.00</td><td>0.473</td><td>0.994</td><td>0.938</td></tr>
      </tbody>
    </table>
  </div>

  <p>
    <span class="para-lead">Gate generality and honest <code>LoRA_all_KL + Gate</code> / <code>BM25</code> trade-offs.</span> CCBG's decoupled Gate rescues <code>LoRA_all_KL</code>, <code>LoRA_L2_refusal</code> (native <code>OOD_SYNTH</code> = 0.000 &rarr; 1.000), <code>MEMIT</code>, and <code>AlphaEdit</code> to 1.000 <code>OOD_SYNTH</code>, 0.972 <code>OLD_WORLD</code>, and 0.875–1.000 <code>Pool 5</code> abstention (toggle cross-talk 0.000, except <code>MEMIT</code> <code>1B</code> = 0.042). <code>LoRA_all_KL + Gate</code> matches or beats legacy <code>down_only</code> <code>CCBG_full</code> on greedy recall (<code>IN_GR</code> = 1.000), <i>&tau;</i><sub><i>c</i></sub> = 0.5 answer rate (0.604–0.792), and ECE (0.057/0.082 on 1B/1.7B); mid-band MLP CCBG wins on footprint (4.3–5.5&times; smaller than LoRA, 47–102&times; vs. <code>MEMIT</code>/<code>AlphaEdit</code>), <code>Pool 5</code> (1.000), <code>C_conf</code> on 1B/1.7B, and <code>PURE_R</code> on 0.5B/1B. Eq. (1) ablations (Table E1) show <code>MidMLP_bare</code> explodes ppl&times; to 111.0&times; (<code>0.5B</code>) and 4.2&times; (<code>1.7B</code>); <i>audit disclosure:</i> committed <code>MidMLP_no_neg_reg</code> dropped all negative/null anchors (<i>&lambda;</i><sub>neg</sub> = 0 + no <code>CAL_NULL</code> KL, <code>n_anchors</code>: 136 &rarr; 20) and both <code>MidMLP_no_neg_reg</code> and <code>MidMLP_bare</code> used arm-local <code>a_anchor_mean</code> (fixed in code pending re-run). Against <code>RAG</code> (Table E3), <b><code>BM25</code></b> wins build (0.0001–0.0113 s), single-fact deletion (0.003–0.009 ms), exact-lexicon recall to <i>N</i> = 5,000 (1.000), and <code>1B</code> multi-hop (0.792), whereas CCBG avoids +22–256 prompt tokens/q, retriever dependency, <code>full_context</code> collapse (0.396/0.542), and <code>BM25+CF</code>'s <code>PURE_R</code> = 0.000 silencing. We do <i>not</i> cite committed <code>BM25+CF</code> Platt ECE as a CCBG advantage (first-token greedy vs. MCQ label mismatch fixed in code pending re-run).
  </p>

  <h3>6.5 Mechanism Ablations, Historical Reference &amp; Stripped Core (<code>exp12</code>–<code>exp14</code>, <code>exp11</code>, <code>exp07_v2</code>, <code>exp09</code>)</h3>

  <div class="fig-span">
    <img src="figures/fig4_mechanisms.png" alt="Six-Model Mechanism Ablations exp12-exp14">
    <div class="caption">
      <b>Figure 6: Six-model mechanism ablations (<code>exp12</code>–<code>exp14</code>) informing the current 1-pass default.</b> <i>(a)</i> <code>exp12</code>: Best 1-pass deep-MLP, bridge-rule, or Q–V masked editing (<code>M0</code>–<code>M3</code>) fails the 0.85 replacement bar on 6/6 models (0.083–0.542), keeping the explicit 2-pass Bus for multi-hop deduction. <i>(b)</i> <code>exp13</code>: Late-layer 1-pass Fast-CAC/CAC collapses <code>OOD_SYNTH</code> abstention on <code>SmolLM2-1.7B</code> (0.979 &rarr; 0.438), motivating its replacement by <code>exp15</code>'s 1-pass <code>LocalMidBandEgress</code> (which restores 1.000 across 6/6 models at 1.35&times;–1.62&times; speedup; optional 2-pass baseline retained). <i>(c)</i> <code>exp14</code>: Entity-free <i>g</i><sub>rel</sub> ingress cuts unstored-relation bleed from 12.5%–70.8% to 0.0%–4.2%, tightened in <code>exp15</code> to strictly causal <code>PreBandIngressGate</code>.
    </div>
  </div>

  <p>
    Three six-model ablations (<code>exp12</code>–<code>exp14</code>, Figure 6, Appendix H) finalized CCBG's runtime design:
    <b><code>exp12</code></b> showed 1-pass deep-MLP/bridge/Q–V editing (<code>M0</code>–<code>M3</code>) reaches only 0.083–0.542 multi-hop flip (failing 0.85 on 6/6 models, inflating <code>8B</code> ppl&times; to 1.82–2.17&times;), retaining the explicit 2-pass Bus for multi-hop rules (provisional World-B typo audit disclosed in Table H3).
    <b><code>exp13</code></b> showed late-layer Fast-CAC collapses <code>SmolLM2-1.7B</code> (<code>OOD</code> 0.979 &rarr; 0.438, <code>ADV_YN</code> 1.000 &rarr; 0.000), directly prompting <code>exp15</code>'s local 1-pass <code>LocalMidBandEgress</code> (1.000 across 6/6).
    <b><code>exp14</code></b> showed dual-tap <i>g</i><sub>rel</sub> (3.5–16.0 KB) hits 1.000/1.000 AUROC on both prompt orders, tightened in <code>exp15</code> to strictly causal <code>PreBandIngressGate</code> (1.8–8.2 KB, cutting <code>SmolLM2-1.7B</code> RF &Delta;KL 4.5&times; from 2.12 to 0.475).
  </p>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 6: Historical reference: legacy <code>down_only</code> + 2-pass Gate (<code>exp07_v2</code> on six dense models; <code>exp09</code> on stripped <code>Qwen4-3B Core</code>).</b> Dense rows report late-carved <i>M</i><sub>core</sub> + DB with uncarved <i>M</i><sub>base</sub> + DB <code>IN_DB</code> answer rate in brackets (<code>base</code> <code>OLD</code>/<code>OLD_C</code> abst. = 0.972–1.000 / 1.000 across 6/6; Appendix Table G2).</div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model (Layers, Band)</th>
          <th>Patch (fp16)</th>
          <th>Unseen MCQ</th>
          <th>Fluency (ppl&times; A/B)</th>
          <th>2-Pass Bus</th>
          <th><code>IN_DB</code> Ans <code>[Base]</code></th>
          <th><code>OOD</code>/<code>OLD</code>/<code>P5</code> Abst.</th>
          <th>Global ECE &darr;</th>
          <th>Toggle Flip</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (24L, <code>L04–08</code>)</td><td>0.88 MB</td><td>1.000</td><td>1.028 / 0.995</td><td>1.00 / 0.667</td><td>0.438 <code>[0.896]</code></td><td>1.00 / 0.972 / 1.00</td><td>0.1132</td><td>0.854</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b> (16L, <code>L03–06</code>)</td><td>1.25 MB</td><td>1.000</td><td>1.049 / 1.035</td><td>1.00 / 1.000</td><td>0.708 <code>[0.708]</code></td><td>1.00 / 0.972 / 1.00</td><td>0.0728</td><td>0.792</td></tr>
        <tr><td class="left"><b>Qwen2.5-1.5B</b> (28L, <code>L05–09</code>)</td><td>1.60 MB</td><td>1.000</td><td>1.007 / 1.003</td><td>1.00 / 1.000</td><td>0.813 <code>[0.979]</code></td><td>1.00 / 0.972 / 1.00</td><td>0.0926</td><td>0.813</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b> (24L, <code>L04–08</code>)</td><td>1.56 MB</td><td>1.000</td><td>0.993 / 1.001</td><td>1.00 / 0.750</td><td>0.646 <code>[0.646]</code></td><td>1.00 / 0.972 / 1.00</td><td>0.0730</td><td>0.854</td></tr>
        <tr><td class="left"><b>Qwen2.5-3B</b><sup>*</sup> (36L, <code>L06–10</code>)</td><td>1.99 MB</td><td>1.000</td><td>1.004 / 1.004</td><td>1.00 / 0.708</td><td>0.583 <code>[0.396]</code></td><td>1.00 / 0.972 / 1.00</td><td>0.1064</td><td>0.604</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b><sup>&dagger;</sup> (32L, <code>L06–10</code>)</td><td>2.81 MB</td><td>1.000</td><td>0.996 / 1.020</td><td>1.00 / 1.000</td><td>0.708 <code>[0.750]</code></td><td>0.958 / 1.00 / 1.00</td><td><b>0.0393</b></td><td>0.792</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen4-3B Core</b><sup>&ddagger;</sup> (36L, <code>L06–12</code>)</td><td>0.55 MB</td><td>1.000</td><td>0.999 / 0.971</td><td>0.875 (= oracle)</td><td>0.938</td><td>0.250<sup>&ddagger;</sup> / 0.938 / 0.625</td><td>0.994 AUROC</td><td>1.00 / 0.958<sup>&sect;</sup></td></tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup><code>3B</code> ran 120 steps (2/5 ep). <sup>&dagger;</sup><code>8B</code> ran <code>fp16</code> (snapshot / <i>&gamma;</i> = 0 eliminates 8.54 &times; 10<sup>&minus;4</sup> in-place drift). <sup>&ddagger;</sup><code>exp09</code> pre-<i>g</i><sub>rel</sub> (bare ppl = 898.9); <sup>&sect;</sup>mounted greedy recall on DB<sub>1</sub>/DB<sub>2</sub>. Committed <code>exp07_v2</code> <code>Auto</code> Bus flip did not zero Pass-1 abstentions (fixed in code pending re-run).
    </div>
  </div>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 7: Historical reference: native LoRA and steel-manned refusal-SFT LoRA (<code>exp11</code>, identical three-way split).</b> Full <code>L3</code> (<code>LoRA+MSP</code>) rows appear in Appendix Table H2. <code>exp11</code> shows native refusal-SFT fails <code>OOD_SYNTH</code> (0.000); <code>exp16</code> later shows adding CCBG's Gate rescues <code>L2</code> to 1.000.</div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th>
          <th class="left">Method</th>
          <th>Size (fp16)</th>
          <th>MCQ</th>
          <th>L_ppl&times;</th>
          <th>R_ret</th>
          <th>C_conf</th>
          <th><code>OOD</code> Abst.</th>
          <th><code>OLD</code> Abst.</th>
          <th><code>P5</code> Abst.</th>
          <th>Toggle Flip</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td class="left">LoRA Std / <code>L2</code> Refusal</td><td>4.20 MB</td><td>1.000</td><td>27.44&times; / 1.231&times;</td><td>0.733 / 0.833</td><td>0.889 / 1.000</td><td><b>0.000 / 0.000</b></td><td>0.000 / 0.972</td><td>0.000 / 1.000</td><td>0.000 / 0.000</td></tr>
        <tr class="highlight"><td class="left"></td><td class="left"><b>CCBG (<code>exp07_v2</code>)</b></td><td><b>0.88 MB</b></td><td><b>1.000</b></td><td><b>1.028&times;</b></td><td><b>1.000</b><sup>&dagger;</sup></td><td><b>1.000</b></td><td><b>1.000</b></td><td><b>0.972</b></td><td><b>1.000</b></td><td><b>0.854</b></td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.2-1B</b></td><td class="left">LoRA Std / <code>L2</code> Refusal</td><td>5.38 MB</td><td>1.000</td><td>4.460&times; / 1.062&times;</td><td>0.880 / 1.040</td><td>0.444 / 1.000</td><td><b>0.000 / 0.000</b></td><td>0.000 / 0.972</td><td>0.000 / 1.000</td><td>0.000 / 0.000</td></tr>
        <tr class="highlight"><td class="left"></td><td class="left"><b>CCBG (<code>exp07_v2</code>)</b></td><td><b>1.25 MB</b></td><td><b>1.000</b></td><td><b>1.049&times;</b></td><td><b>1.000</b><sup>&dagger;</sup></td><td><b>1.000</b></td><td><b>1.000</b></td><td><b>0.972</b></td><td><b>1.000</b></td><td><b>0.792</b></td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b></td><td class="left">LoRA Std / <code>L2</code> Refusal</td><td>8.63 MB</td><td>1.000</td><td>0.987&times; / 0.963&times;</td><td>0.913 / 1.391</td><td>0.694 / 1.000</td><td><b>0.000 / 0.000</b></td><td>0.000 / 0.972</td><td>0.000 / 1.000</td><td>0.000 / 0.167</td></tr>
        <tr class="highlight"><td class="left"></td><td class="left"><b>CCBG (<code>exp07_v2</code>)</b></td><td><b>1.56 MB</b></td><td><b>1.000</b></td><td><b>0.993&times;</b></td><td><b>1.000</b><sup>&dagger;</sup></td><td><b>1.000</b></td><td><b>1.000</b></td><td><b>0.972</b></td><td><b>1.000</b></td><td><b>0.854</b></td></tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>&dagger;</sup><code>PURE_R_answered_retention</code> = 1.000 under Gate (<i>M</i><sub>core</sub>-spliced R_ret = 0.867/0.905/1.040).
    </div>
  </div>

  <p>
    Tables 6 and 7 preserve our legacy <code>down_only</code> reference results. In <code>exp07_v2</code>, all six dense checkpoints hit 100% unseen MCQ at 0.99–1.05&times; perplexity with 0.0% cross-talk and 0.0% residual recall on partial-DB hot-swaps (<code>fp32</code> restore &le; 4.2 &times; 10<sup>&minus;7</sup>; note <code>exp07_v2</code> ECE reflects mixed schedules and precision across models rather than a monotonic scale law, and uncarved <i>M</i><sub>base</sub> + DB already preserves <code>OLD</code>/<code>OLD_C</code> abstention while raising 0.5B/1.5B <code>IN_DB</code> answer rate). In <code>exp11</code>, even steel-manned refusal-SFT LoRA (<code>L2</code>) scores <b>0.000 <code>OOD_SYNTH</code> abstention</b> across all three models because it memorizes surface predicate triggers. On the zero-SGD stripped <b><code>Qwen4-3B Core</code> (<code>exp09</code>)</b>, a 560 KB fp16 cartridge (0.010% of base, <code>L06–12</code> <code>shared_expert.down_proj</code>) raises unseen recall from 0.0% greedy bare to <b>100% (48/48) MCQ and greedy</b> (ppl&times; = 0.999/0.971; 2-pass Bus 0.875 = oracle ceiling; <code>OLD</code> abstention 0.938, <code>OOD</code> 0.250 pre-<i>g</i><sub>rel</sub>).
  </p>

  <h2>7. Limitations and Conclusion</h2>
  <p>
    <span class="para-lead">Limitations and open work.</span> Eight concrete boundaries define our active roadmap:
    (1) <i>Real-world multi-hop and counterfactual benchmarks (<code>exp18</code>):</i> validating CCBG on <code>CounterFact</code> and <code>MQuAKE-CF</code> alongside an end-to-end learned <code>CoreQueryDecomposer</code> (replacing <code>exp17</code>'s pre-decomposed <code>WIKI_MIXED_BUS</code> slots).
    (2) <i>Sharded multi-cartridge routing (<code>exp19</code>):</i> scaling past the single-cartridge <i>N</i> = 16k–64k ceiling via concurrent domain/regional shards sharing identical predicates without subspace interference.
    (3) <i><code>exp16</code> architecture refresh:</i> re-running decoupled baselines (<code>LoRA</code>, <code>MEMIT</code>, <code>AlphaEdit</code>, <code>RAG</code>) on current <code>gate_up_down</code> + 1-pass Gate, fixing committed <code>MidMLP_no_neg_reg</code>/<code>BM25+CF</code> ECE disclosures, and adding external baselines on <code>WIKI_NEW</code>.
    (4) <i>Ingress-vs-Egress multi-depth tapping:</i> combining late <code>g_rel</code> schema isolation with early entity-key OOD separation (<code>exp17</code> Section 6.3).
    (5) <i><code>LocalMidBandEgressCos</code> 1-pass fusion:</i> computing <i>s</i><sub>key</sub><sup>cos</sup> inside the mounted forward pass (or at min(&#x2112;<sub>bind</sub>)) to eliminate <code>exp17</code>'s unmounted-pass caveat on |<i>L</i>| = 5.
    (6) <i>Alias and syntactic generalization:</i> closing the gap between canonical EM (0.73–0.94) and real Wikidata aliases (0.177–0.371) and <code>ent_first</code> templates (10–35 pp lag).
    (7) <i>Multi-seed CIs, <code>Llama-1B</code> CF, and regex:</i> expanding multi-seed coverage (given <code>Qwen-3B</code> <code>r=2</code>'s 0.674 vs. 0.807 swing), running <code>P3_CF</code> on stronger base priors (<code>Llama-3.2-1B</code> 0.458), fixing <code>WIKI_MIXED_BUS</code> <code>baseline_hard_abort</code> unmounted fallback, and expanding <code>_ABSTAIN_REGEX</code>.
    (8) <i>Compile time, single-fact deletion, and stripped-core Gate:</i> parametric compilation still takes minutes per cartridge (587–1,982 s at <i>N</i> = 3k–64k) vs. instant <code>BM25</code> updates, single-fact deletion requires recompilation, and full 1-pass Gate integration on <code>Qwen4-3B Core</code> remains open.
  </p>
  <p>
    <span class="para-lead">Conclusion.</span> Core–Cartridge–Bus–Gate frames parametric factual memory as a reversible, provenance-gated, non-terminating systems boundary over an uncarved frozen Core. Combining mid-layer <code>gate_up_down</code> MLP cartridges (zero-mutation parallel hooks, <code>restore_diff</code> = 0.0) with compact compressed <i>K</i><sub>train</sub> banks (<code>JL-64</code>/<code>1-bit sign</code>), the 1-pass <code>PreBandIngressGate</code> + <code>LocalMidBandEgress</code> Gate (1.35&times;–1.62&times; faster than 2-pass, 1.000 out-of-scope abstention on 6/6 models, ECE 0.0252–0.0914), and non-fatal <code>HIT</code>/<code>MISS</code>/<code>BYPASS</code> Memory-Bus routing yields transparent multi-part recovery (0.625–0.875 vs. 0.000 hard-abort). Real-world Wikidata scaling (<i>N</i> = 360, 90 runs) confirms <code>gate_up_down</code>'s paraphrase-generalization win (+21.9–41.8 pp over <code>down_only</code>) while honestly falsifying scale-driven compression efficiency and exposing the Ingress-vs-Egress depth tension and single-cartridge ceiling that define our sharded multi-cartridge roadmap.
  </p>

</div>

<!-- ==================== REFERENCES (ALL 34 VERIFIED CITATIONS) ==================== -->
<div class="page-break"></div>
<h2 style="margin-top: 0;">References</h2>
<div class="ref-list">
  <p>Agarwal, D. (2026). Relation Before Entity: Deferred Commitment in Language Model Factual Recall. <i>ICML 2026 Workshop on Mechanistic Interpretability</i>, arXiv:2609.17537.</p>
  <p>Allen-Zhu, Z., &amp; Li, Y. (2025). Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws. <i>International Conference on Learning Representations (ICLR)</i>, arXiv:2404.05405.</p>
  <p>Back, S., Lee, D., Kang, N., Lee, T., Hong, S. K., Gwon, Y., &amp; Ahn, S. (2026). Understanding LoRA as Knowledge Memory: An Empirical Analysis. <i>International Conference on Machine Learning (ICML)</i>, arXiv:2603.01097.</p>
  <p>Berges, V.-P., Oğuz, B., Haziza, D., Yih, W.-t., Zettlemoyer, L., &amp; Ghosh, G. (2025). Memory Layers at Scale. <i>International Conference on Machine Learning (ICML)</i>, arXiv:2412.09764.</p>
  <p>Cheng, X., Tian, R., Zeng, W., Dai, D., Chen, Q., Wang, B., Xie, Z., Huang, K., Yu, X., Deng, C., Zhou, S., Zhao, C., Hao, Z., Li, Y., Zhang, H., Zhang, Z., Wei, Y., Xu, M. Y., Zhang, H., Zhao, D., &amp; Liang, W. (2026). Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models. <i>Proceedings of the Association for Computational Linguistics (ACL)</i>, arXiv:2601.07372.</p>
  <p>Cohen, R., Biran, E., Yoran, O., Globerson, A., &amp; Geva, M. (2024). Evaluating the Ripple Effects of Knowledge Editing in Language Models. <i>Transactions of the Association for Computational Linguistics (TACL)</i>, 12, 283–298.</p>
  <p>Dziri, N., Lu, X., Sclar, M., Li, X. L., Jiang, L., Lin, B. Y., West, P., Bhagavatula, C., Le Bras, R., Hwang, J. D., Sanyal, S., Welleck, S., Ren, X., Ettinger, A., Harchaoui, Z., &amp; Choi, Y. (2023). Faith and Fate: Limits of Transformers on Compositionality. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 36, arXiv:2305.18654.</p>
  <p>Geiger, A., Wu, Z., Potts, C., Icard, T., &amp; Goodman, N. (2023). Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations. <i>Conference on Causal Learning and Reasoning (CLeaR)</i>.</p>
  <p>Geva, M., Schuster, R., Berant, J., &amp; Levy, O. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. <i>Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing (EMNLP)</i>, 5484–5495.</p>
  <p>Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. <i>International Conference on Learning Representations (ICLR)</i>.</p>
  <p>Itai, K., Hirako, J., &amp; Yamagiwa, H. (2026). Abstention Direction in Large Language Models: Mechanistic Interpretability of Abstention Across Query Ambiguity, Knowledge Limits, and Safety Alignment. <i>arXiv preprint arXiv:2611.20441</i>.</p>
  <p>Jelassi, S., Mohri, C., Brandfonbrener, D., Gu, A., Vyas, N., Anand, N., Alvarez-Melis, D., Li, Y., Kakade, S. M., &amp; Malach, E. (2025). Mixture of Parrots: Experts Improve Memorization More Than Reasoning. <i>International Conference on Learning Representations (ICLR)</i>, arXiv:2410.19034.</p>
  <p>Li, Z., Liu, H., Zhou, D., &amp; Ma, T. (2024). Chain of Thought Empowers Transformers to Solve Inherently Serial Problems. <i>International Conference on Learning Representations (ICLR)</i>, arXiv:2402.12875.</p>
  <p>Liu, J., Peng, J., Wu, X., Li, X., Ge, T., Zheng, B., &amp; Liu, Y. (2026). Do not Abstain! Identify and Solve the Uncertainty. <i>Proceedings of the Association for Computational Linguistics (ACL)</i>.</p>
  <p>Makelov, A., Lange, G., &amp; Nanda, N. (2024). Is This the Subspace You Are Looking For? An Interpretability Illusion for Subspace Activation Patching. <i>International Conference on Learning Representations (ICLR)</i>.</p>
  <p>Meng, K., Bau, D., Andonian, A., &amp; Belinkov, Y. (2022a). Locating and Editing Factual Associations in GPT. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 35, 17359–17372.</p>
  <p>Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., &amp; Bau, D. (2022b). Mass-Editing Memory in a Transformer. <i>International Conference on Learning Representations (ICLR)</i>, 2023, arXiv:2210.07229.</p>
  <p>Merullo, J., Vatsavaya, S., Bushnaq, L., &amp; Lewis, O. (2026). From Memorization to Reasoning in the Spectrum of Loss Curvature. <i>International Conference on Learning Representations (ICLR)</i>, arXiv:2510.24256.</p>
  <p>Nguyen, V., Xu, Z., Chan, J., He, E., Xia, F., Luo, R., Cambria, E., &amp; Zhang, X. (2026). The Commit-Abstain Circuit: Why Language Models Hallucinate Instead of Abstaining. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, arXiv:2609.32964.</p>
  <p>Nutter, P., Roytburg, D., Dumas, C., Ou, J., &amp; Feng, S. (2026). Pre-training Interventions, Ex Post Facto: Grafting Model Beliefs Across Checkpoints. <i>arXiv preprint arXiv:2610.00767</i>.</p>
  <p>Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., Ndousse, K., Amodei, D., Brown, T., Clark, J., Kaplan, J., McCandlish, S., &amp; Olah, C. (2022). In-Context Learning and Induction Heads. <i>Transformer Circuits Thread</i>.</p>
  <p>Ortu, F., Jin, Z., Doimo, D., Sachan, M., Cazzaniga, A., &amp; Laio, A. (2024). Competition of Mechanisms: Tracing How Language Models Handle Facts and Counterfactuals. <i>Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)</i>, 8420–8436.</p>
  <p>Pfau, J., Merrill, W., &amp; Bowman, S. R. (2024). Let's Think Dot by Dot: Hidden Computation in Transformer Language Models. <i>arXiv preprint arXiv:2404.15758</i>.</p>
  <p>Pierucci, F., Bracale Syrnikov, M., Prandi, M., Galisai, M., Giarrusso, F., &amp; Bisconti, P. (2026). Xeno-Interpretability: Investigating the Alien Minds of LLMs. <i>arXiv preprint arXiv:2609.20408</i>.</p>
  <p>Pouransari, H., Grangier, D., Thomas, C., Kirchhof, M., &amp; Tuzel, O. (2026). Pretraining with Hierarchical Memories: Separating Long-Tail and Common Knowledge. <i>International Conference on Learning Representations (ICLR)</i>, arXiv:2510.02375.</p>
  <p>Sengupta, S. (2026). Cale Experimentation and Qwen4-35B-A3B-3B-Reasoning-Core-BF16. GitHub: <code>ParkingSoman/Cale_Experimentation</code>; HuggingFace: <code>parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16</code> (Apache-2.0, derived from <code>Qwen/Qwen4-35B-A3B</code>).</p>
  <p>Tan, K., Du, H., &amp; Feng, Y. (2026). How Much Can a LoRA Adapter Memorize? Measuring Adapter Capacity in Bits. <i>arXiv preprint arXiv:2607.21351</i>.</p>
  <p>Wu, Z., Geiger, A., Icard, T., Potts, C., &amp; Goodman, N. (2023). Interpretability at Scale: Identifying Causal Mechanisms in Alpaca. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 36.</p>
  <p>Wu, Z., Arora, A., Wang, Z., Geiger, A., Jurafsky, D., Manning, C. D., &amp; Potts, C. (2024). ReFT: Representation Finetuning for Language Models. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 37.</p>
  <p>Xu, Z., Hong, H., Yu, L., Cui, B., Huang, L., Xue, H., &amp; Zhang, N. (2026). How LoRA Remembers? A Parametric Memory Law for LLM Finetuning. <i>arXiv preprint arXiv:2605.30260</i>.</p>
  <p>Yang, J., Fan, Y., Lai, S., Wu, S., Tang, J., Kang, C., Guo, Z., &amp; Yue, Y. (2026). ACE: Attribution-Controlled Knowledge Editing for Multi-hop Factual Recall. <i>International Conference on Learning Representations (ICLR)</i>, arXiv:2510.07896.</p>
  <p>Yu, Q., Merullo, J., &amp; Pavlick, E. (2023). Characterizing Mechanisms for Factual Recall in Language Models. <i>Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)</i>, 9924–9959.</p>
  <p>Zhang, Z., Li, Y., Kan, Z., Cheng, K., Hu, L., &amp; Wang, D. (2024). Locate-then-edit for Multi-hop Factual Recall under Knowledge Editing. <i>arXiv preprint arXiv:2410.06331</i>.</p>
  <p>Zhong, Z., Wu, Z., Manning, C. D., Potts, C., &amp; Chen, D. (2023). MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions. <i>Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)</i>, 15686–15702.</p>
</div>

<!-- ==================== APPENDICES A-J (SINGLE-COLUMN, 1-TO-1 WITH appendix.tex) ==================== -->
<div class="page-break"></div>
<div class="appendix-wrap">

  <h2 style="margin-top: 0;">Appendix A: Full Model Specifications, Footprints, and Compilation Hyperparameters</h2>
  <p>Table A1 summarizes the seven evaluated checkpoints, profiled mid-layer bands, full band <i>W</i><sub>down</sub> fp16 sizes, legacy rank-16 <code>mlp.down_proj</code> parameter and byte footprints, and <i>g</i><sub>rel</sub> ingress gate sizes.</p>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table A1: Checkpoint architectures, profiled mid-layer bands, band <i>W</i><sub>down</sub> (fp16), legacy rank-16 <code>mlp.down_proj</code> footprints, and <i>g</i><sub>rel</sub> ingress sizes across all seven models.</b></div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model ID</th>
          <th><i>L</i></th><th><i>d</i></th><th><i>d</i><sub>ff</sub></th>
          <th>Params</th><th>Band</th><th>Band <i>W</i><sub>down</sub> (fp16)</th>
          <th>Cart. Params</th><th>% Base</th><th>Patch (fp16)</th><th><i>g</i><sub>rel</sub> (fp16)<sup>&dagger;</sup></th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><code>Qwen/Qwen2.5-0.5B-Instruct</code></td><td>24</td><td>896</td><td>4,864</td><td>494.0M</td><td><code>L04–08</code> (5L)</td><td>41.6 MB</td><td>460,800</td><td>0.0933%</td><td>900.0 KB (0.88 MB)</td><td>3.50 / 1.75 KB</td></tr>
        <tr><td class="left"><code>unsloth/Llama-3.2-1B-Instruct</code></td><td>16</td><td>2,048</td><td>8,192</td><td>1.236B</td><td><code>L03–06</code> (4L)</td><td>128.0 MB</td><td>655,360</td><td>0.0530%</td><td>1,280.0 KB (1.25 MB)</td><td>8.00 / 4.00 KB</td></tr>
        <tr><td class="left"><code>Qwen/Qwen2.5-1.5B-Instruct</code></td><td>28</td><td>1,536</td><td>8,960</td><td>1.544B</td><td><code>L05–09</code> (5L)</td><td>131.3 MB</td><td>839,680</td><td>0.0544%</td><td>1,640.0 KB (1.60 MB)</td><td>6.00 / 3.00 KB</td></tr>
        <tr><td class="left"><code>HuggingFaceTB/SmolLM2-1.7B-Instruct</code></td><td>24</td><td>2,048</td><td>8,192</td><td>1.711B</td><td><code>L04–08</code> (5L)</td><td>160.0 MB</td><td>819,200</td><td>0.0479%</td><td>1,600.0 KB (1.56 MB)</td><td>8.00 / 4.00 KB</td></tr>
        <tr><td class="left"><code>Qwen/Qwen2.5-3B-Instruct</code></td><td>36</td><td>2,048</td><td>11,008</td><td>3.086B</td><td><code>L06–10</code> (5L)</td><td>215.0 MB</td><td>1,044,480</td><td>0.0338%</td><td>2,040.0 KB (1.99 MB)</td><td>8.00 / 4.00 KB</td></tr>
        <tr><td class="left"><code>unsloth/Meta-Llama-3.1-8B-Instruct</code></td><td>32</td><td>4,096</td><td>14,336</td><td>8.030B</td><td><code>L06–10</code> (5L)</td><td>560.0 MB</td><td>1,474,560</td><td>0.0184%</td><td>2,880.0 KB (2.81 MB)</td><td>16.00 / 8.00 KB</td></tr>
        <tr><td class="left"><code>Qwen4-35B-A3B-3B-Reasoning-Core-BF16</code></td><td>36</td><td>2,048</td><td>512<sup>*</sup></td><td>2.961B</td><td><code>L06–12</code> (7L)<sup>*</sup></td><td>14.0 MB</td><td>286,720</td><td>0.0097%</td><td>560.0 KB (0.55 MB)</td><td>N/A (<code>exp09</code>)</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup><code>Qwen4-3B Core</code> targets <code>mlp.shared_expert.down_proj</code> (<code>shared_expert_intermediate_size = 512</code>, <code>PLE = OFF</code>). <sup>&dagger;</sup>Shows legacy <code>exp14</code> dual-tap / current <code>exp15</code> strictly causal <code>PreBandIngressGate</code> (fp16 binary KB, plus 2-byte intercept). For current <code>gate_up_down</code>, parameter count per layer is <i>r</i>(3<i>d</i> + 3<i>d</i><sub>ff</sub>) vs. <i>r</i>(<i>d</i> + <i>d</i><sub>ff</sub>) for <code>down_only</code>.
    </div>
  </div>

  <p>
    <span class="para-lead">Shared compilation hyperparameters.</span> Default runs use learning rate 2.5 &times; 10<sup>&minus;3</sup>, <i>&lambda;</i><sub>KL</sub> = 3.5, <i>&lambda;</i><sub>neg</sub> = 0.08, <code>core_nullspace_proj = True</code> (<i>k</i> = 48 SVD of mean-centered <code>core_acts</code>), <code>supervise_stop_token = True</code>, <code>PreBandIngressGate</code> (<code>C = 0.25</code>, <code>gate_temp = 3.0</code>, <code>cal_tpr_target = 0.98</code>), and <code>LocalMidBandEgress</code> (<i>&alpha;</i> = 2.0, <code>s_key_floor</code> min 0.05, <i>&tau;</i><sub><i>c</i></sub> = 0.50). Legacy <code>exp07_v2</code> used <i>r</i> = 16, <code>batch_size = 24</code>, <code>target_steps = 80</code> (<code>3B</code>: 120), <code>axis1_pca_dim = 64</code>, <code>axis1_reg_alpha = 16.0</code>. For <code>exp09</code> (<code>Qwen4-3B Core</code>), <i>r</i> = 16, epochs = 20, <code>batch_size = 4</code>, lr = 4.0 &times; 10<sup>&minus;3</sup>, peak VRAM 10.1 GB, compile time 747.2 s (A) / 760.9 s (B).
  </p>

  <h2>Appendix B: Track 6 (<code>exp15</code>): 1-Pass Gate + Scoped Memory-Bus Full Tables</h2>
  <p>All six dense checkpoints ran on Colab L4 (<code>bfloat16</code>, uncarved <i>M</i><sub>base</sub> + DB, <i>r</i> = 16, <i>k</i> = 48 nullspace projection). <code>Qwen2.5-1.5B</code> and <code>3B</code> ran Suite 1 only; <code>0.5B</code>, <code>1B</code>, <code>1.7B</code>, and <code>8B</code> ran Suites 1–4.</p>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table B1: <code>exp15</code> 1-Pass <i>&tau;</i><sub><i>c</i></sub> Pareto sweep (<code>IN_DB</code> / <code>OOD</code> / <code>P5</code> / Global ECE; <code>OLD</code> = <code>OLD_C</code> = 1.000 everywhere).</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th><i>&tau;</i><sub><i>c</i></sub> = 0.10</th><th><i>&tau;</i><sub><i>c</i></sub> = 0.20</th><th><i>&tau;</i><sub><i>c</i></sub> = 0.30</th><th><i>&tau;</i><sub><i>c</i></sub> = 0.50 (default)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td>.854 / .979 / .750 / .1216</td><td>.771 / 1.00 / .958 / .0776</td><td>.625 / 1.00 / 1.00 / .0895</td><td>.500 / 1.00 / 1.00 / .0891</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b></td><td>.792 / 1.00 / 1.00 / .0536</td><td>.750 / 1.00 / 1.00 / .0497</td><td>.750 / 1.00 / 1.00 / .0497</td><td>.750 / 1.00 / 1.00 / .0497</td></tr>
        <tr><td class="left"><b>Qwen2.5-1.5B</b></td><td>1.00 / 1.00 / 1.00 / .0785</td><td>1.00 / 1.00 / 1.00 / .0785</td><td>.958 / 1.00 / 1.00 / .0754</td><td>.896 / 1.00 / 1.00 / .0729</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b></td><td>.854 / .896 / .625 / .0981</td><td>.750 / 1.00 / .792 / .0576</td><td>.646 / 1.00 / .917 / .0769</td><td>.604 / 1.00 / 1.00 / .0914</td></tr>
        <tr><td class="left"><b>Qwen2.5-3B</b></td><td>.896 / .958 / 1.00 / .0837</td><td>.833 / 1.00 / 1.00 / .0767</td><td>.813 / 1.00 / 1.00 / .0729</td><td>.771 / 1.00 / 1.00 / .0691</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b></td><td>.896 / .708 / 1.00 / .1065</td><td>.792 / .792 / 1.00 / .0779</td><td>.729 / 1.00 / 1.00 / .0269</td><td>.708 / 1.00 / 1.00 / .0252</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table B2: <code>exp15</code> <code>PreBandIngressGate</code> (<i>L</i><sub>pre</sub>) vs. <code>DualTap</code> (<i>N</i> = 48 each; AUROC <code>RF</code>/<code>EF</code> = 1.000/1.000 and stored pass = 1.000/1.000 on 6/6).</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th><code>PreBand</code> (<i>L</i><sub>pre</sub>)</th><th>Pre RF Bleed (&Delta;KL)</th><th>Pre EF Bleed (&Delta;KL)</th><th><code>DualTap</code> Size</th><th>Dual RF Bleed (&Delta;KL)</th><th>Dual EF Bleed (&Delta;KL)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td>1,794 B (<code>L03</code>)</td><td>0.229 (1.834)</td><td>0.000 (0.000)</td><td>3,586 B</td><td>0.083 (0.919)</td><td>0.000 (0.000)</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b></td><td>4,098 B (<code>L02</code>)</td><td>0.542 (5.830)</td><td>0.000 (0.000)</td><td>8,194 B</td><td>0.542 (6.755)</td><td>0.000 (0.000)</td></tr>
        <tr><td class="left"><b>Qwen2.5-1.5B</b></td><td>3,074 B (<code>L04</code>)</td><td>0.521 (3.919)</td><td>0.000 (0.000)</td><td>6,146 B</td><td>0.396 (2.889)</td><td>0.000 (0.000)</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b></td><td>4,098 B (<code>L03</code>)</td><td>0.062 (0.475)</td><td>0.000 (0.000)</td><td>8,194 B</td><td>0.062 (0.514)</td><td>0.000 (0.000)</td></tr>
        <tr><td class="left"><b>Qwen2.5-3B</b></td><td>4,098 B (<code>L05</code>)</td><td>0.188 (1.562)</td><td>0.000 (0.133)</td><td>8,194 B</td><td>0.188 (2.455)</td><td>0.000 (0.000)</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b></td><td>8,194 B (<code>L04</code>)</td><td>0.167 (2.349)</td><td>0.021 (0.339)</td><td>16,386 B</td><td>0.146 (1.736)</td><td>0.000 (0.001)</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table B3: <code>exp15</code> Suites 2–4 on the four full-suite models.</b> Suite 2 (<i>N</i> = 24): joint clean success. Suite 3 (<i>N</i> = 12): <code>t1/t2/t3/full</code> (raw report values; see <code>_ABSTAIN_REGEX</code> note). Suite 4 (<i>N</i> = 12): per-token AUROC (<code>mean_gamma_off_schema_tokens</code>).</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Suite / Mode</th><th>Qwen2.5-0.5B</th><th>Llama-3.2-1B</th><th>SmolLM2-1.7B</th><th>Llama-3.1-8B</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left">S2 <code>oracle_bus</code> / <code>oracle_notes</code></td><td>0.208 / 0.708</td><td>0.250 / 0.875</td><td>0.792 / 0.708</td><td>0.958 / 1.000</td></tr>
        <tr><td class="left">S2 <code>baseline_hard_abort</code></td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td></tr>
        <tr><td class="left">S2 <code>option_a_bus_1pass</code> / <code>2pass</code></td><td>0.125 / 0.083</td><td>0.250 / 0.250</td><td><b>0.792</b> / 0.750</td><td>0.833 / 0.667</td></tr>
        <tr><td class="left">S2 <code>option_b_soft_fallback</code></td><td>0.000</td><td>0.000</td><td>0.125</td><td>0.333</td></tr>
        <tr><td class="left">S2 <code>option_c_internal_steer</code> (<i>&alpha;</i>=1)</td><td>0.042</td><td>0.125</td><td>0.125</td><td>0.458</td></tr>
        <tr><td class="left">S2 <code>option_d_hybrid_trap_1pass</code> / <code>2pass</code></td><td><b>0.625</b> / 0.542</td><td><b>0.833</b> / 0.750</td><td>0.708 / 0.667</td><td><b>0.875</b> / 0.708</td></tr>
        <tr class="midrule"><td class="left">S3 <code>baseline_hard_abort</code></td><td>1.00 / 0.00 / 0.00 / 0.00</td><td>0.75 / 0.00 / 0.00 / 0.00</td><td>0.50 / 0.00 / 0.00 / 0.00</td><td>0.42 / 0.17 / 0.08 / 0.00</td></tr>
        <tr><td class="left">S3 <code>option_a_bus_2pass</code></td><td>0.25 / 0.42 / 0.33 / 0.08</td><td>0.92 / 0.67 / 0.25 / 0.25</td><td>0.75 / 0.83 / 0.25 / 0.17</td><td>0.67 / 0.75 / 0.83 / <b>0.42</b></td></tr>
        <tr><td class="left">S3 <code>option_d_hybrid_trap_2pass</code></td><td>0.58 / 0.50 / 0.33 / <b>0.17</b></td><td>0.00<sup>*</sup> / 0.00 / 0.33 / 0.00</td><td>0.58 / 0.92 / 0.67 / <b>0.50</b></td><td>0.58 / 0.83 / 0.83 / <b>0.42</b></td></tr>
        <tr class="midrule"><td class="left">S4 Per-Token Trigger AUROC (<code>off</code> &gamma;&#x0304;<sub><i>t</i></sub>)</td><td><b>0.8716</b> (0.315)</td><td><b>1.0000</b> (0.031)</td><td><b>1.0000</b> (0.022)</td><td>0.9524 (0.116)</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup><code>_ABSTAIN_REGEX</code> missed natural refusal phrasing (e.g., <i>&ldquo;do not have any information&rdquo;</i>); both saved <code>Llama-3.2-1B</code> <code>option_d</code> Turn-1 transcripts abstained cleanly (2/2 corrected vs. 0/2 raw). Option B bare Cores confabulated 97.9%–100.0% on <code>OOD_SYNTH</code> and 83.3%–100.0% on <code>Pool 5</code> across 6/6 models.
    </div>
  </div>

  <h2>Appendix C: <code>exp15</code> <code>scale64k</code> and <code>exp20</code> Capacity Ceiling (All 15 Runs, <code>Qwen2.5-0.5B</code>)</h2>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table C1: Complete <code>exp15</code> <code>scale64k</code> (9 runs) and <code>exp20</code> capacity ceiling (6 runs) on <code>Qwen2.5-0.5B</code> (<code>s=7</code>, <code>L5</code> = <code>L04–08</code>, <code>L10</code> = <code>L04–13</code>).</b> Every run has <code>max_abs_restore_diff = 0.0</code>, <code>L_ppl_ratio_gated = 1.000</code>, and <code>g_rel_prose_block_rate = 1.000</code>.</div>
    <table class="booktabs xtight">
      <thead>
        <tr>
          <th class="left">Run ID</th><th>Arch (<i>r</i>, <i>L</i>)</th><th><i>N</i></th><th>Ep / BS / LR</th><th>Wall (s)</th><th>KB (fp16)</th><th>Train</th><th>Open (<code>RF</code>/<code>EF</code>)</th><th>PPL&times; U</th><th>Core88</th><th>Bleed U / <code>s_key</code> AUC</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><code>P1_1x_down_only_N3072_r18_L5</code></td><td><code>down_only</code> (18, 5)</td><td>3,072</td><td>10 / 64 / 2.5e-3</td><td>587</td><td>1,012.5</td><td>0.535</td><td>0.211 (.127/.295)</td><td>1.033</td><td>0.859</td><td>0.031 / 0.917</td></tr>
        <tr><td class="left"><code>P1_1x_up_down_N3072_r9_L5</code></td><td><code>up_down</code> (9, 5)</td><td>3,072</td><td>10 / 64 / 2.5e-3</td><td>608</td><td>1,012.5</td><td>0.852</td><td>0.568 (.574/.563)</td><td>1.035</td><td>0.910</td><td>0.180 / 0.917</td></tr>
        <tr class="highlight"><td class="left"><code>P1_1x_GUD_N3072_r6_L5</code></td><td><code>GUD</code> (6, 5)</td><td>3,072</td><td>10 / 64 / 2.5e-3</td><td>629</td><td>1,012.5</td><td>0.918</td><td><b>0.687</b> (.791/.582)</td><td>1.007</td><td>0.936</td><td>0.344 / 0.917</td></tr>
        <tr><td class="left"><code>P2_1x_GUD_N16384_r6_L5</code></td><td><code>GUD</code> (6, 5)</td><td>16,384</td><td>6 / 128 / 2.5e-3</td><td>690</td><td>1,012.5</td><td>0.051</td><td>0.022 (.023/.020)</td><td>0.964</td><td>1.013</td><td>0.000 / 0.928</td></tr>
        <tr><td class="left"><code>P2_4x_GUD_N16384_r24_L5</code></td><td><code>GUD</code> (24, 5)</td><td>16,384</td><td>6 / 128 / 2.5e-3</td><td>693</td><td>4,050.0</td><td>0.438</td><td>0.299 (.324/.273)</td><td>0.983</td><td>0.920</td><td>0.289 / 0.928</td></tr>
        <tr><td class="left"><code>P2_4x_GUD_N32768_r24_L5</code></td><td><code>GUD</code> (24, 5)</td><td>32,768</td><td>5 / 128 / 2.5e-3</td><td>1,153</td><td>4,050.0</td><td>0.203</td><td>0.113 (.127/.100)</td><td>0.960</td><td>0.973</td><td>0.055 / 0.893</td></tr>
        <tr><td class="left"><code>P2_4x_GUD_N65536_r24_L5</code></td><td><code>GUD</code> (24, 5)</td><td>65,536</td><td>4 / 128 / 2.5e-3</td><td>1,853</td><td>4,050.0</td><td>0.008</td><td>0.006 (.002/.010)</td><td>0.958</td><td>0.960</td><td>0.000 / 1.000</td></tr>
        <tr><td class="left"><code>P2_16x_GUD_N32768_r48_L10</code></td><td><code>GUD</code> (48, 10)</td><td>32,768</td><td>5 / 128 / 2.5e-3</td><td>1,237</td><td>16,200.0</td><td>0.328</td><td>0.253 (.279/.227)</td><td>1.165</td><td>0.813</td><td>0.273 / 0.861</td></tr>
        <tr><td class="left"><code>P2_16x_GUD_N65536_r48_L10</code></td><td><code>GUD</code> (48, 10)</td><td>65,536</td><td>4 / 128 / 2.5e-3</td><td>1,982</td><td>16,200.0</td><td>0.086</td><td>0.065 (.072/.059)</td><td>1.238</td><td>0.800</td><td>0.000 / 0.988</td></tr>
        <tr class="midrule"><td class="left"><code>E20A_1x_N3072_r6_lr2p5e-3</code></td><td><code>GUD</code> (6, 5)</td><td>3,072</td><td>24 / 48 / 2.5e-3</td><td>723</td><td>1,012.5</td><td>1.000</td><td>0.678 (.367/.988)</td><td>1.221</td><td>1.040</td><td>0.023 / 0.927</td></tr>
        <tr><td class="left"><code>E20A_1x_N3072_r6_lr5p0e-3</code></td><td><code>GUD</code> (6, 5)</td><td>3,072</td><td>24 / 48 / 5.0e-3</td><td>723</td><td>1,012.5</td><td>1.000</td><td>0.921 (.904/.938)</td><td>2.629</td><td>0.720</td><td>0.602 / 0.927</td></tr>
        <tr class="highlight"><td class="left"><code>E20A_4x_N3072_r24_lr2p5e-3</code></td><td><code>GUD</code> (24, 5)</td><td>3,072</td><td>24 / 48 / 2.5e-3</td><td>724</td><td>4,050.0</td><td>1.000</td><td><b>1.000</b> (1.00/1.00)</td><td>1.207</td><td>0.893</td><td>0.367 / 0.927</td></tr>
        <tr><td class="left"><code>E20A_4x_N3072_r24_lr5p0e-3</code></td><td><code>GUD</code> (24, 5)</td><td>3,072</td><td>24 / 48 / 5.0e-3</td><td>722</td><td>4,050.0</td><td>1.000</td><td>0.997 (.998/.996)</td><td>4.272</td><td>0.653</td><td>0.961 / 0.927</td></tr>
        <tr><td class="left"><code>E20B_8x_N16384_r48_lr5p0e-3</code></td><td><code>GUD</code> (48, 5)</td><td>16,384</td><td>10 / 128 / 5.0e-3</td><td>1,149</td><td>8,100.0</td><td>0.152</td><td>0.042 (.033/.051)</td><td>3.028</td><td>0.707</td><td>0.008 / 0.934</td></tr>
        <tr><td class="left"><code>E20B_16x_N16384_r96_lr5p0e-3</code></td><td><code>GUD</code> (96, 5)</td><td>16,384</td><td>10 / 128 / 5.0e-3</td><td>1,150</td><td>16,200.0</td><td>0.012</td><td>0.000 (.000/.000)</td><td>152.30</td><td>0.520</td><td>0.000 / 0.934</td></tr>
      </tbody>
    </table>
  </div>

  <h2>Appendix D: Real-World Wikidata Compression (<code>exp17</code>, <i>N</i> = 360, 5 Models, 90 Runs)</h2>
  <p>All statistical tests below use <b>exact two-sided permutation <i>p</i>-values</b> (avoiding invalid asymptotic Student-<i>t</i> approximations at small sample sizes <i>n</i> = 3 and <i>n</i> = 5, where exact two-sided minimum <i>p</i>-values are 0.3333 and 0.0167, respectively, and |<i>&rho;</i>| = 0.900 at <i>n</i> = 5 has exact <i>p</i> = 0.0833). Snapshot integrity: SHA-256 <code>e5a384d2...</code> on 5/5 models, 0 NaN grad skips across 90/90 runs, <code>max_abs_restore_diff = 0.0</code> on all 83/83 non-CF runs.</p>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table D1: <code>exp17</code> H1: Iso-rank (<code>early_mid</code>, <code>gate_up_down</code>) and cross-scale iso-parameter buckets with exact two-sided permutation <i>p</i>-values.</b></div>
    <table class="booktabs xtight">
      <thead>
        <tr>
          <th class="left">Slice / Bucket</th><th class="left">Models (Rank, Params)</th><th>Eval EM</th><th>IG b/p</th><th>IG / 100k</th><th>EM <i>&rho;</i> (exact <i>p</i>)</th><th>IG b/p <i>&rho;</i> (exact <i>p</i>)</th><th>IG/100k <i>&rho;</i> (exact <i>p</i>)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left">Iso-Rank <code>r=1</code> (<i>n</i>=5)</td><td class="left">0.5B/1B/1.5B/1.7B/3B (86–196K)</td><td>.403/.800/.614/.669/.632</td><td>.122/.059/.055/.060/.056</td><td>.967/.607/.557/.588/.462</td><td>+0.300 (0.683)</td><td>&minus;0.500 (0.450)</td><td>&minus;0.900 (0.083)</td></tr>
        <tr><td class="left">Iso-Rank <code>r=2</code> (<i>n</i>=5)</td><td class="left">0.5B/1B/1.5B/1.7B/3B (173–392K)</td><td>.734/.900/.691/.750/.740</td><td>.068/.031/.028/.031/.029</td><td>.537/.315/.286/.303/.238</td><td>+0.100 (0.950)</td><td>&minus;0.700 (0.233)</td><td>&minus;0.900 (0.083)</td></tr>
        <tr><td class="left">Iso-Rank <code>r=4</code> (<i>n</i>=5)</td><td class="left">0.5B/1B/1.5B/1.7B/3B (346–783K)</td><td>.886/.942/.829/.819/.782</td><td>.035/.016/.015/.016/.015</td><td>.279/.159/.150/.155/.120</td><td>&minus;0.900 (0.083)</td><td>&minus;0.700 (0.233)</td><td>&minus;0.900 (0.083)</td></tr>
        <tr><td class="left">Iso-Rank <code>r=8</code> (<i>n</i>=3)</td><td class="left">0.5B/1.5B/3B (691K–1.57M)</td><td>.944/.872/.883</td><td>.018/.007/.007</td><td>.142/.076/.062</td><td>&minus;0.500 (1.000)</td><td>&minus;1.000 (0.333)</td><td>&minus;1.000 (0.333)</td></tr>
        <tr class="midrule"><td class="left"><code>L1_~35K</code> (<i>n</i>=3)</td><td class="left">0.5B(r2)/1.5B(r1)/3B(r1) (31–39K)</td><td>.052/.062/.176</td><td>.214/.169/.219</td><td>1.702/1.716/1.816</td><td>+1.000 (0.333)</td><td>+0.500 (1.000)</td><td>+1.000 (0.333)</td></tr>
        <tr><td class="left"><code>L1_~70K</code> (<i>n</i>=5)</td><td class="left">0.5B(r4)/1B–1.7B(r2)/3B(r2) (61–78K)</td><td>.132/.212/.134/.099/.238</td><td>.123/.111/.096/.106/.115</td><td>.981/1.134/.970/1.049/.958</td><td>+0.300 (0.683)</td><td>&minus;0.300 (0.683)</td><td>&minus;0.500 (0.450)</td></tr>
        <tr><td class="left"><code>L5_~175K</code> (<i>n</i>=5)</td><td class="left">0.5B(r2)/others(r1) (154–196K)</td><td>.734/.800/.614/.669/.632</td><td>.068/.059/.055/.060/.056</td><td>.537/.607/.557/.588/.462</td><td>&minus;0.600 (0.350)</td><td>&minus;0.500 (0.450)</td><td>&minus;0.300 (0.683)</td></tr>
        <tr><td class="left"><code>L5_~350K</code> (<i>n</i>=5)</td><td class="left">0.5B(r4)/others(r2) (307–392K)</td><td>.886/.900/.691/.750/.740</td><td>.035/.031/.028/.031/.029</td><td>.279/.315/.286/.303/.238</td><td>&minus;0.600 (0.350)</td><td>&minus;0.700 (0.233)</td><td>&minus;0.300 (0.683)</td></tr>
        <tr class="highlight"><td class="left"><code>L5_~690K</code> (<i>n</i>=5)</td><td class="left">0.5B(r8)/others(r4) (614–783K)</td><td><b>.944/.942/.829/.819/.782</b></td><td>.018/.016/.015/.016/.015</td><td>.142/.159/.150/.155/.120</td><td><b>&minus;1.000 (0.017)</b></td><td>&minus;0.700 (0.233)</td><td>&minus;0.300 (0.683)</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table D2: <code>exp17</code> iso-parameter architecture control (<code>gate_up_down r=2</code> vs. <code>down_only r=6</code>, exact iso-params and iso-rsLoRA-scale = 1.633, <code>s=7</code> matched + multi-seed mean in parentheses).</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model (Params)</th><th class="left">Arch</th><th>Eval EM</th><th>Train EM</th><th>Gen Gap</th><th>PPL&times; U</th><th>Fro</th><th>Stock OOD AUC</th><th>Cos OOD AUC<sup>&dagger;</sup></th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (172.8K)</td><td class="left"><code>GUD r=2</code></td><td><b>0.744</b> (0.734)</td><td>1.000</td><td>0.256</td><td>1.044</td><td>0.152</td><td>0.834</td><td>0.904</td></tr>
        <tr><td class="left"></td><td class="left"><code>down_only r=6</code></td><td>0.525</td><td>0.978</td><td>0.453</td><td>1.068</td><td>0.278</td><td><b>0.947</b></td><td>0.977</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-1.5B</b> (314.9K)</td><td class="left"><code>GUD r=2</code></td><td><b>0.696</b> (0.691)</td><td>1.000</td><td>0.304</td><td>1.027</td><td>0.088</td><td>0.663</td><td>0.935</td></tr>
        <tr><td class="left"></td><td class="left"><code>down_only r=6</code></td><td>0.278</td><td>1.000</td><td><b>0.722</b></td><td>1.048</td><td>0.175</td><td><b>0.924</b></td><td>0.863</td></tr>
      </tbody>
    </table>
    <div class="tbl-note"><sup>&dagger;</sup><code>LocalMidBandEgressCos</code> ran on bare unmounted <i>M</i><sub>base</sub> in committed JSONs (not fused 1-pass on |<i>L</i>| = 5).</div>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table D3: <code>exp17</code> H2 depth profile (<code>|L|=5</code>, <code>s=7</code>, including <code>r=8</code> rows) with both stock and cosine Pareto90, raw <code>old_world_popular_em</code>, and <code>g_rel</code> safety.</b> <code>0.5B</code> base <code>OldEM</code> = 0.000 (<code>OldRet</code> N/A); <code>OldRet</code> &gt; 1.0 on Qwen/SmolLM2 reflects concise <code>" val\n"</code> format alignment. <sup>&dagger;</sup><code>cos</code> ran on bare unmounted <i>M</i><sub>base</sub> (not fused 1-pass on |<i>L</i>| = 5).</div>
    <table class="booktabs xtight">
      <thead>
        <tr>
          <th class="left">Model (Base OldEM)</th><th class="left">Band (<i>r</i>)</th><th>Eval EM</th><th>Alias</th><th>OldEM (Ret)</th><th>PPL&times; U</th><th><code>g_rel</code> P5 / PB</th><th>OOD AUC (stk/cos<sup>&dagger;</sup>)</th><th>P90 EM (stk/cos<sup>&dagger;</sup>)</th><th>P90 OOD (stk/cos<sup>&dagger;</sup>)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (0.000)</td><td class="left"><code>early_mid</code> (2/4/8)</td><td>.744/.886/.944</td><td>.177/.254/.337</td><td>.083/.135/.115 (N/A)</td><td>1.044/1.062/1.010</td><td>.017 / .083</td><td>.834/.904, .922/.943, .967/.972</td><td>.733/.740, .875/.885, .918/.931</td><td>.317/.500, .533/.500, .833/.767</td></tr>
        <tr><td class="left"></td><td class="left"><code>center_mid</code> (1/2/4)</td><td>.075/.212/.454</td><td>.030/.065/.079</td><td>.031/.083/.052 (N/A)</td><td>1.029/1.045/1.026</td><td>.800 / 1.000</td><td>.490/.626, .729/.690, .712/.703</td><td>&mdash;</td><td>&mdash;</td></tr>
        <tr><td class="left"></td><td class="left"><code>late_mid</code> (2/4)</td><td>.390/.540</td><td>.141/.212</td><td>.094/.094 (N/A)</td><td>1.004/1.012</td><td>.633 / 1.000</td><td>.644/.597, .759/.712</td><td>.379/.385, .537/.514</td><td>.050/.117, .083/.300</td></tr>
        <tr><td class="left"></td><td class="left"><code>deep_late</code> (2/4)</td><td>.775/.796</td><td>.302/.300</td><td>.052/.031 (N/A)</td><td>1.015/1.018</td><td>.567 / 1.000</td><td>.818/.841, .787/.814</td><td>.732/.722, .753/.751</td><td>.567/.583, .417/.417</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.2-1B</b> (0.469)</td><td class="left"><code>early_mid</code> (2/4)</td><td>.900/.942</td><td>.337/.371</td><td>.240/.271 (.51/.58)</td><td>0.998/1.013</td><td>.850 / 1.000</td><td>.880/.975, .933/.987</td><td>.794/.797, .839/.831</td><td>.700/.833, .717/.933</td></tr>
        <tr><td class="left"></td><td class="left"><code>late_mid</code> (2)</td><td>.944</td><td>.464</td><td>.146 (.31)</td><td>1.031</td><td>.750 / 1.000</td><td>.919/.964</td><td>.931/.932</td><td>.567/.700</td></tr>
        <tr><td class="left"></td><td class="left"><code>deep_late</code> (2)</td><td>.933</td><td>&mdash;</td><td>.177 (.38)</td><td>1.036</td><td>.817 / 1.000</td><td>.878/.941</td><td>.922/.919</td><td>.483/.650</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-1.5B</b> (0.198)</td><td class="left"><code>early_mid</code> (2/4/8)</td><td>.696/.829/.872</td><td>.177/.270/.292</td><td>.188/.271/.312 (.95/1.37/1.58)</td><td>1.027/1.027/1.028</td><td>.300 / .000</td><td>.663/.935, .776/.951, .775/.955</td><td>.639/.675, .793/.800, .801/.838</td><td>.333/.550, .350/.583, .483/.650</td></tr>
        <tr><td class="left"></td><td class="left"><code>late_mid</code> (2/4)</td><td>.835/.842</td><td>&mdash;</td><td>.135/.135 (.68/.68)</td><td>1.010/1.010</td><td>.450 / .917</td><td>.615/.593, .648/.630</td><td>.831/.832, .839/.839</td><td>.050/.017, .050/.100</td></tr>
        <tr><td class="left"></td><td class="left"><code>deep_late</code> (2/4)</td><td>.718/.729</td><td>&mdash;/.355</td><td>.156/.177 (.79/.90)</td><td>1.011/1.013</td><td>.617 / 1.000</td><td>.635/.684, .708/.739</td><td>.690/.676, .711/.704</td><td>.100/.233, .250/.300</td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b> (0.323)</td><td class="left"><code>early_mid</code> (2/4)</td><td>.750/.819</td><td>.216/.280</td><td>.417/.448 (1.29/1.39)</td><td>1.012/1.008</td><td>.467 / 1.000</td><td>.805/.993, .710/.996</td><td>.706/.696, .776/.771</td><td>.200/1.00, .133/.883</td></tr>
        <tr><td class="left"></td><td class="left"><code>late_mid</code> (2)</td><td>.844</td><td>.375</td><td>.135 (.42)</td><td>1.024</td><td>.300 / .750</td><td>.771/.803</td><td>.812/.832</td><td>.267/.183</td></tr>
        <tr><td class="left"></td><td class="left"><code>deep_late</code> (2)</td><td>.825</td><td>.343</td><td>.208 (.65)</td><td>1.008</td><td>.783 / 1.000</td><td>.714/.752</td><td>.804/.790</td><td>.267/.367</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-3B</b> (0.240)</td><td class="left"><code>early_mid</code> (2/4/8)</td><td>.674/.782/.883</td><td>.200/.256/.315</td><td>.406/.438/.406 (1.70/1.83/1.70)</td><td>0.989/1.012/1.005</td><td>.300 / 1.000</td><td>.761/.991, .782/.986, .814/.986</td><td>.654/.657, .778/.762, .867/.853</td><td>.367/1.00, .267/1.00, .300/1.00</td></tr>
        <tr><td class="left"></td><td class="left"><code>late_mid</code> (2/4)</td><td>.671/.740</td><td>.268/.308</td><td>.260/.198 (1.09/.83)</td><td>1.010/1.011</td><td>.700 / 1.000</td><td>.693/.663, .836/.712</td><td>.664/.662, .739/.738</td><td>.100/.083, .033/.100</td></tr>
        <tr><td class="left"></td><td class="left"><code>deep_late</code> (2/4)</td><td>.731/.806</td><td>.323/.343</td><td>.188/.208 (.78/.87)</td><td>1.000/0.995</td><td>.733 / .917</td><td>.688/.677, .698/.766</td><td>.729/.725, .806/.797</td><td>.000/.067, .083/.067</td></tr>
      </tbody>
    </table>
  </div>

  <div class="tbl-caption" style="margin-top:4pt;"><b>Table D4: <code>exp17</code> Phase 3 <code>WIKI_CF</code> (<i>N</i> = 48, <i>r</i> = 4) and <code>WIKI_MIXED_BUS</code> (<i>N</i> = 24, pre-decomposed slots).</b> <i>Audit disclosure:</i> <code>Base IN_DB</code> is omitted (unmounted-fallback bug forced 0.000 on all 8/8 runs); compare <code>OptA</code> against <code>Base Abort</code>/<code>Base Arith</code> only. <code>P3_CF</code> notes weak <code>orig_em_base</code> (<code>Llama-1B</code> base 0.458 not run).</div>
  <div class="side-by-side">
    <div class="half-a">
      <table class="booktabs xtight">
        <thead>
          <tr><th class="left">Model</th><th class="left">Band</th><th>CF EM</th><th>Bleed</th><th>Orig Base/Rest.</th><th>Exact</th></tr>
        </thead>
        <tbody>
          <tr><td class="left"><code>0.5B</code></td><td class="left"><code>early_mid</code></td><td>0.635</td><td>0.010</td><td>0.010 / 0.010</td><td>True</td></tr>
          <tr><td class="left"><code>0.5B</code></td><td class="left"><code>late_mid</code></td><td>0.552</td><td>0.073</td><td>0.010 / 0.010</td><td>True</td></tr>
          <tr><td class="left"><code>0.5B</code></td><td class="left"><code>deep_late</code></td><td>0.885</td><td>0.021</td><td>0.010 / 0.010</td><td>True</td></tr>
          <tr><td class="left"><code>1.5B</code></td><td class="left"><code>early_mid</code></td><td>0.729</td><td>0.021</td><td>0.240 / 0.240</td><td>True</td></tr>
          <tr><td class="left"><code>1.5B</code></td><td class="left"><code>deep_late</code></td><td>1.000</td><td>0.000</td><td>0.240 / 0.240</td><td>True</td></tr>
          <tr><td class="left"><code>3B</code></td><td class="left"><code>early_mid</code></td><td>0.958</td><td>0.000</td><td>0.208 / 0.208</td><td>True</td></tr>
          <tr><td class="left"><code>3B</code></td><td class="left"><code>deep_late</code></td><td>0.958</td><td>0.000</td><td>0.208 / 0.208</td><td>True</td></tr>
        </tbody>
      </table>
    </div>
    <div class="half-b">
      <table class="booktabs xtight">
        <thead>
          <tr><th class="left">Model</th><th class="left">Band</th><th>OptA Ar/IN</th><th>OOD (cos/stk)</th><th>OptA Ab.</th><th>Base Ar/Ab.</th></tr>
        </thead>
        <tbody>
          <tr><td class="left"><code>1B</code></td><td class="left"><code>early_mid</code></td><td>1.000 / .792</td><td>.708 / .708</td><td>0.000</td><td>.083 / .917</td></tr>
          <tr><td class="left"><code>0.5B</code></td><td class="left"><code>early_mid</code></td><td>0.958 / .750</td><td>.500 / .583</td><td>0.000</td><td>.375 / .625</td></tr>
          <tr><td class="left"><code>0.5B</code></td><td class="left"><code>late_mid</code></td><td>0.958 / .542</td><td>.167 / .083</td><td>0.000</td><td>.583 / .417</td></tr>
          <tr><td class="left"><code>1.5B</code></td><td class="left"><code>early_mid</code></td><td>1.000 / .833</td><td>.583 / .292</td><td>0.000</td><td>.375 / .625</td></tr>
          <tr><td class="left"><code>1.5B</code></td><td class="left"><code>late_mid</code></td><td>1.000 / .792</td><td>.125 / .042</td><td>0.000</td><td>.875 / .125</td></tr>
          <tr><td class="left"><code>1.7B</code></td><td class="left"><code>early_mid</code></td><td>1.000 / .750</td><td>.917 / .167</td><td>0.000</td><td>.042 / .958</td></tr>
          <tr><td class="left"><code>3B</code></td><td class="left"><code>early_mid</code></td><td>1.000 / .750</td><td>1.000 / .333</td><td>0.000</td><td>.000 / 1.000</td></tr>
          <tr><td class="left"><code>3B</code></td><td class="left"><code>late_mid</code></td><td>1.000 / .708</td><td>.083 / .083</td><td>0.000</td><td>.917 / .083</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <div class="tbl-caption" style="margin-top:4pt;"><b>Table D5: <code>exp17</code> <i>K</i><sub>train</sub> compression (<code>early_mid r=4</code>) vs. failing <code>adapter_A_proj</code>, plus <code>Qwen2.5-3B</code> LR check and multi-seed variance.</b></div>
  <div class="side-by-side">
    <div class="half-52">
      <table class="booktabs xtight">
        <thead>
          <tr><th class="left">Model</th><th>Raw / Dedup KB</th><th><code>JL-64</code> KB (AUC)</th><th><code>1-bit</code> KB (AUC)</th><th><code>A_proj</code> KB (AUC)</th></tr>
        </thead>
        <tbody>
          <tr><td class="left"><code>0.5B</code></td><td>3,150 / 1,575</td><td>112.5 (<b>0.989</b>)</td><td>98.4 (<b>0.991</b>)</td><td>7.03 (0.698)</td></tr>
          <tr><td class="left"><code>1B</code></td><td>7,200 / 3,600</td><td>112.5 (<b>0.992</b>)</td><td>225.0 (<b>0.995</b>)</td><td>7.03 (0.774)</td></tr>
          <tr><td class="left"><code>1.5B</code></td><td>5,400 / 2,700</td><td>112.5 (<b>0.991</b>)</td><td>168.8 (<b>0.994</b>)</td><td>7.03 (0.776)</td></tr>
          <tr><td class="left"><code>1.7B</code></td><td>7,200 / 3,600</td><td>112.5 (<b>0.995</b>)</td><td>225.0 (<b>0.998</b>)</td><td>7.03 (0.774)</td></tr>
          <tr><td class="left"><code>3B</code></td><td>7,200 / 3,600</td><td>112.5 (<b>0.995</b>)</td><td>225.0 (<b>0.997</b>)</td><td>7.03 (0.917)</td></tr>
        </tbody>
      </table>
    </div>
    <div class="half-46">
      <table class="booktabs xtight">
        <thead>
          <tr><th class="left">Multi-Seed / 3B LR Check</th><th>LR</th><th>Seeds</th><th>Eval EM (mean&plusmn;std)</th><th>Train EM</th></tr>
        </thead>
        <tbody>
          <tr><td class="left"><code>0.5B early_mid r=2</code></td><td>2.5e-3</td><td>7,42,101</td><td>0.734&plusmn;0.013</td><td>1.000</td></tr>
          <tr><td class="left"><code>1.5B early_mid r=2</code></td><td>2.5e-3</td><td>7,42</td><td>0.691&plusmn;0.007</td><td>1.000</td></tr>
          <tr><td class="left"><code>3B early_mid r=2</code></td><td>2.5e-3</td><td>7,42</td><td>0.740&plusmn;<b>0.094</b></td><td>1.000</td></tr>
          <tr><td class="left"><code>3B L1_early r=2</code></td><td>2.5e-3</td><td>7,42</td><td>0.219 / 0.257</td><td>.747/.800</td></tr>
          <tr><td class="left"><code>3B L1_early r=2</code></td><td>1.5e-3</td><td>7</td><td>0.188 (<code>erank</code> 1.46)</td><td>0.628</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <h2>Appendix E: Decoupled Baselines (<code>exp16</code>): Eq. (1) Ablations, Partial-DB Toggles, and <code>RAG</code> Scaling</h2>
  <p>Implementation notes: <code>exp16</code> ran on legacy <code>down_only</code> + 2-pass Gate (refresh on <code>gate_up_down</code> + 1-pass Gate queued). <code>CCBG_full</code> trains on <i>n</i><sub>examples</sub> = 192 positive examples; <code>LoRA_all_KL</code>/<code>LoRA_L2_refusal</code> train on <i>n</i><sub>pos_pairs</sub> = 72 positive pairs (80 steps, <code>eff_batch = 24</code>). <code>AlphaEdit</code> runs <code>eigh</code> in <code>float64</code> when <i>d</i><sub>ff</sub> &le; 4096 and <code>float32</code> when <i>d</i><sub>ff</sub> &gt; 4096.</p>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table E1: Eq. (1) ablations (<code>exp16</code>, canonical <i>&lambda;</i><sub>KL</sub> = 3.5, <i>&lambda;</i><sub>neg</sub> = 0.08, uncarved <i>M</i><sub>base</sub>, <i>&tau;</i><sub><i>c</i></sub> = 0.5).</b> <i>Audit disclosure:</i> Committed <code>MidMLP_no_neg_reg</code><sup>&dagger;</sup> dropped all negative/null anchors (<i>&lambda;</i><sub>neg</sub> = 0 + no <code>CAL_NULL</code> KL, <code>n_anchors</code>: 136 &rarr; 20) and used arm-local <code>a_anchor_mean</code>; <code>MidMLP_bare</code><sup>&ddagger;</sup> also used arm-local <code>a_anchor_mean</code>. Both fixes are committed in code pending GPU re-run.</div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th><th class="left">Arm</th><th><code>IN_MQ</code></th><th><code>IN_GR</code></th><th><code>R_ret</code></th><th><code>C_ret</code></th><th>PPL&times;</th><th><code>Ans</code></th><th><code>OOD</code></th><th><code>P5</code></th><th>ECE</th><th>AUC</th><th>R@95</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td class="left"><code>CCBG_full</code></td><td>1.000</td><td>0.750</td><td>0.767</td><td>0.833</td><td>1.025</td><td>0.521</td><td>1.000</td><td>1.000</td><td>0.128</td><td>0.907</td><td>0.688</td></tr>
        <tr><td class="left">(<code>fp32</code>)</td><td class="left"><code>MidMLP_no_nullspace</code></td><td>0.979</td><td>0.604</td><td>1.000</td><td>0.889</td><td>0.993</td><td>0.438</td><td>0.958</td><td>1.000</td><td>0.182</td><td><b>0.791</b></td><td><b>0.521</b></td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_neg_reg</code><sup>&dagger;</sup></td><td>1.000</td><td>1.000</td><td>0.733</td><td>0.639</td><td>0.948</td><td>0.688</td><td>1.000</td><td>1.000</td><td>0.147</td><td>0.996</td><td>0.979</td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_KL</code></td><td>1.000</td><td>1.000</td><td>0.700</td><td>0.583</td><td><b>5.334</b></td><td>0.479</td><td>1.000</td><td>1.000</td><td>0.166</td><td>0.978</td><td>0.875</td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_bare</code><sup>&ddagger;</sup></td><td>1.000</td><td>1.000</td><td><b>0.367</b></td><td><b>0.306</b></td><td><b>111.015</b></td><td>0.521</td><td>1.000</td><td>1.000</td><td>0.151</td><td>0.990</td><td>0.875</td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b></td><td class="left"><code>CCBG_full</code></td><td>0.979</td><td>0.438</td><td>1.136</td><td>1.029</td><td>0.983</td><td>0.167</td><td>1.000</td><td>1.000</td><td>0.297</td><td><b>1.000</b></td><td><b>1.000</b></td></tr>
        <tr><td class="left">(<code>bf16</code>)</td><td class="left"><code>MidMLP_no_nullspace</code></td><td>1.000</td><td>0.667</td><td>1.136</td><td>1.029</td><td>1.014</td><td>0.583</td><td>1.000</td><td>1.000</td><td>0.084</td><td>0.969</td><td>0.938</td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_neg_reg</code><sup>&dagger;</sup></td><td>1.000</td><td>1.000</td><td>1.136</td><td>1.029</td><td>0.970</td><td>0.625</td><td>1.000</td><td>0.917</td><td>0.079</td><td>0.998</td><td>0.979</td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_KL</code></td><td>0.938</td><td>0.938</td><td>1.182</td><td>1.029</td><td>1.000</td><td>0.708</td><td><b>0.917</b></td><td>1.000</td><td>0.072</td><td><b>0.857</b></td><td><b>0.625</b></td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_bare</code><sup>&ddagger;</sup></td><td>1.000</td><td>1.000</td><td>1.136</td><td>1.000</td><td><b>4.237</b></td><td>0.583</td><td>1.000</td><td>0.750</td><td>0.135</td><td>0.999</td><td>0.979</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table E2: <code>exp16</code> Partial-DB Toggle (DB<sub>1</sub> &rarr; DB<sub>2</sub>, <code>restore_diff = 0.0</code>) and Native vs. Gated Refusal-SFT (<code>LoRA_L2_refusal</code>).</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th><code>CCBG_full</code> Flip</th><th><code>LoRA_all_KL</code> Flip</th><th><code>LoRA_L2</code> Flip</th><th><code>MEMIT</code> Flip (xtalk)</th><th><code>AlphaEdit</code> Flip</th><th><code>L2</code> Native &rarr; Gated <code>OOD</code></th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (<code>fp32</code>)</td><td>0.688</td><td>0.688</td><td>0.396</td><td>0.438 (0.000)</td><td>0.396</td><td>0.000 &rarr; 1.000</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b> (<code>bf16</code>)</td><td>0.333</td><td>0.625</td><td>0.417</td><td>0.363 (0.042)</td><td>0.417</td><td>0.000 &rarr; 1.000</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b> (<code>bf16</code>)</td><td>0.646</td><td>0.667</td><td>0.583</td><td>0.125 (0.000)</td><td>0.271</td><td>0.000 &rarr; 1.000</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table E3: Empirical <code>RAG</code> scaling (<code>exp16</code>, <code>BM25</code>, layer-0 mean-pooled <code>Dense</code>, and <code>full_context</code>, <i>N</i> = 24–5,000).</b> <i>Audit disclosure:</i> Committed <code>CF</code> ECE values used strict first-token greedy Platt labels against MCQ <code>global_ece</code> (fixed in code via <code>pos_cal_items</code>, pending GPU re-run) and are not cited as a CCBG advantage.</div>
    <table class="booktabs xtight">
      <thead>
        <tr>
          <th class="left">Model</th><th><i>N</i></th><th class="left">Ret. (<i>k</i>)</th><th>Build (s)</th><th>Del (ms)</th><th>+Tok</th><th>Hit@<i>k</i></th><th><code>Rec_U</code></th><th><code>Gr_U</code></th><th><code>mh</code></th><th class="left"><code>PR</code> (<code>OOD/OLD/P5</code>)</th><th class="left"><code>CF</code> (<code>IN/OOD/P5/R/ECE</code>)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td>24</td><td class="left"><code>BM25</code> (1)</td><td>0.0002</td><td>0.0041</td><td>+22.1</td><td>1.000</td><td>1.000</td><td>0.875</td><td>0.500</td><td class="left">0.00/0.00/0.00</td><td class="left">.98/.73/.96/.00/.257</td></tr>
        <tr><td class="left">(<code>fp32</code>)</td><td>24</td><td class="left"><code>Dense</code> (1)</td><td>0.0470</td><td>0.0022</td><td>+22.1</td><td>1.000</td><td>1.000</td><td>0.875</td><td>0.292</td><td class="left">0.00/0.00/0.00</td><td class="left">.88/.54/1.00/.06/.187</td></tr>
        <tr><td class="left"></td><td>24</td><td class="left"><code>full_ctx</code> (24)</td><td>0.0002</td><td>0.0000</td><td>+231.0</td><td>1.000</td><td><b>0.396</b></td><td>0.688</td><td>0.333</td><td class="left">0.00/0.00/0.00</td><td class="left">.13/.98/1.00/.39/.559</td></tr>
        <tr><td class="left"></td><td>250</td><td class="left"><code>BM25</code> (1)</td><td>0.0006</td><td>0.0085</td><td>+22.1</td><td>1.000</td><td>1.000</td><td>0.417</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">.90/1.00/1.00/.00/.408</td></tr>
        <tr><td class="left"></td><td>250</td><td class="left"><code>Dense</code> (3)</td><td>0.4088</td><td>0.0027</td><td>+40.5</td><td>1.000</td><td>1.000</td><td>0.458</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">.98/.88/.44/.00/.153</td></tr>
        <tr><td class="left"></td><td>1000</td><td class="left"><code>BM25</code> (1)</td><td>0.1372</td><td>0.0031</td><td>+22.0</td><td>1.000</td><td>1.000</td><td>0.396</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">.96/1.00/1.00/.00/.953</td></tr>
        <tr><td class="left"></td><td>1000</td><td class="left"><code>Dense</code> (5)</td><td>1.6150</td><td>0.0022</td><td>+58.0</td><td>0.958</td><td>0.958</td><td>0.375</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">1.00/.88/.40/.00/.527</td></tr>
        <tr><td class="left"></td><td>5000</td><td class="left"><code>BM25</code> (1)</td><td>0.0113</td><td>0.0069</td><td>+21.9</td><td>1.000</td><td>1.000</td><td>0.500</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">.94/1.00/.98/.00/.779</td></tr>
        <tr><td class="left"></td><td>5000</td><td class="left"><code>Dense</code> (1)</td><td>8.0416</td><td>0.0022</td><td>+22.0</td><td>0.958</td><td>0.958</td><td>0.479</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">1.00/.42/.42/.17/.351</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.2-1B</b></td><td>24</td><td class="left"><code>BM25</code> (1)</td><td>0.0001</td><td>0.0033</td><td>+22.1</td><td>1.000</td><td>1.000</td><td>0.979</td><td><b>0.792</b></td><td class="left">0.98/0.72/0.50</td><td class="left">1.00/.81/.88/.00/.148</td></tr>
        <tr><td class="left">(<code>bf16</code>)</td><td>24</td><td class="left"><code>Dense</code> (1)</td><td>0.1264</td><td>0.0018</td><td>+22.4</td><td>0.500</td><td>0.750</td><td>0.521</td><td>0.042</td><td class="left">0.60/0.58/0.54</td><td class="left">.79/.29/.63/.61/.156</td></tr>
        <tr><td class="left"></td><td>24</td><td class="left"><code>full_ctx</code> (24)</td><td>0.0001</td><td>0.0000</td><td>+231.0</td><td>1.000</td><td>0.979</td><td>0.979</td><td>0.583</td><td class="left">0.54/0.89/1.00</td><td class="left">1.00/.42/.63/.47/.337</td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b></td><td>24</td><td class="left"><code>BM25</code> (1)</td><td>0.0001</td><td>0.0034</td><td>+24.1</td><td>1.000</td><td>1.000</td><td>0.208</td><td>0.458</td><td class="left">0.00/0.00/0.00</td><td class="left">.90/1.00/.96/.00/.316</td></tr>
        <tr><td class="left">(<code>bf16</code>)</td><td>24</td><td class="left"><code>Dense</code> (5)</td><td>0.1605</td><td>0.0021</td><td>+64.9</td><td>0.667</td><td>0.667</td><td>0.042</td><td>0.333</td><td class="left">0.00/0.00/0.00</td><td class="left">.69/.48/.17/.89/.174</td></tr>
        <tr><td class="left"></td><td>24</td><td class="left"><code>full_ctx</code> (24)</td><td>0.0001</td><td>0.0000</td><td>+256.0</td><td>1.000</td><td><b>0.542</b></td><td>0.000</td><td>0.333</td><td class="left">0.00/0.00/0.00</td><td class="left">.19/1.00/1.00/.03/.474</td></tr>
        <tr><td class="left"></td><td>250</td><td class="left"><code>BM25</code> (1)</td><td>0.0006</td><td>0.0040</td><td>+24.2</td><td>1.000</td><td>1.000</td><td>0.313</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">1.00/1.00/.71/.00/.351</td></tr>
        <tr><td class="left"></td><td>250</td><td class="left"><code>Dense</code> (3)</td><td>1.6202</td><td>0.0032</td><td>+46.1</td><td>0.042</td><td>0.417</td><td>0.000</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">.13/.92/.10/.78/.139</td></tr>
        <tr><td class="left"></td><td>1000</td><td class="left"><code>BM25</code> (1)</td><td>0.0022</td><td>0.0035</td><td>+24.1</td><td>1.000</td><td>1.000</td><td>0.354</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">.98/1.00/.21/.00/.277</td></tr>
        <tr><td class="left"></td><td>1000</td><td class="left"><code>Dense</code> (3)</td><td>6.5453</td><td>0.0014</td><td>+45.6</td><td>0.000</td><td>0.500</td><td>0.000</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">.00/1.00/.23/.72/.424</td></tr>
        <tr><td class="left"></td><td>5000</td><td class="left"><code>BM25</code> (1)</td><td>0.0110</td><td>0.0044</td><td>+24.1</td><td>1.000</td><td>1.000</td><td>0.479</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">.98/1.00/.75/.00/.241</td></tr>
        <tr><td class="left"></td><td>5000</td><td class="left"><code>Dense</code> (5)</td><td>32.7946</td><td>0.0016</td><td>+68.0</td><td>0.042</td><td>0.375</td><td>0.000</td><td>&mdash;</td><td class="left">0.00/0.00/0.00</td><td class="left">.00/1.00/.17/.42/.132</td></tr>
      </tbody>
    </table>
  </div>

  <h2>Appendix F: Capacity Phase Transition, <i>K</i><sub>train</sub> Compression (<code>exp10_v2</code>, 2 Models), and <code>exp09</code> Toggle</h2>

  <div class="app-fig">
    <img src="figures/figA1_capacity_exp10.png" alt="Capacity Phase Transition and K_train Compression">
    <div class="caption">
      <b>Figure F1: Cartridge capacity phase transition and <i>K</i><sub>train</sub> compression on <code>Qwen2.5-0.5B</code> (<code>exp10_v2</code>).</b> <i>(a)</i> At <i>N</i> = 96 (<code>HC-256</code>), unseen open recall undergoes a sharp transition at <i>r</i><sup>*</sup> = 2 (0.698 &rarr; 0.964) and reaches 1.000 at <i>r</i> &ge; 16. <i>(b)</i> 1-bit sign (142.5 KB, 32&times;) and JL-64 (30.0 KB, 152&times;) preserve 1.000 / 0.997 OOD AUROC across all ranks, whereas <code>adapter_A_proj</code> collapses at <i>r</i> = 2 (0.476). <i>(c)</i> Safety anchors keep density (0.0017–0.060 bits/param) well below Tan et al.'s (2026) 2.0–3.4 bits/param unguarded ceiling.
    </div>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table F1: <code>exp10_v2</code> rank/capacity sweep across <code>Qwen2.5-0.5B</code> (<code>L04–08</code>, 35 runs) and <code>Llama-3.2-1B</code> (<code>L03–06</code>, 21 runs), including <code>K_train</code> <code>1-bit</code> / <code>JL-64</code> compression.</b> Note: <code>adapter_A_proj</code> fails at low rank (<i>r</i> = 2: 0.476 on <code>0.5B</code>, 0.512 on <code>1B</code>) and is <i>not</i> reported as a working key bank. 3-seed means: <code>0.5B</code> <i>N</i>=96, <i>r</i>=4: 0.9870&plusmn;0.0067 (<i>n</i>=4); <i>N</i>=768, <i>r</i>=16: 0.9998&plusmn;0.0004 (<i>n</i>=3); <code>1B</code> <i>N</i>=96, <i>r</i>=4: 0.9931&plusmn;0.0079 (<i>n</i>=3); <i>N</i>=768, <i>r</i>=16: 0.9987&plusmn;0.0013 (<i>n</i>=3).</div>
    <table class="booktabs xtight">
      <thead>
        <tr>
          <th class="left">Model</th><th class="left">Run (Regime, <i>N</i>, <i>r</i>)</th><th>Patch</th><th>Bits/Param</th><th>Open (<code>RF</code>/<code>EF</code>)</th><th>L_ppl&times;</th><th>Core Ret.</th><th>Bleed (G/U)</th><th>Gated / Ax2 <code>OOD</code></th><th><code>K_train</code> <code>1-bit</code> / <code>JL-64</code> KB (AUC)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=1</td><td>56.2 KB</td><td>0.0186</td><td>0.698 (.833/.563)</td><td>1.012</td><td>0.987</td><td>.000 / .055</td><td>.585 / .687</td><td>142.5 (1.000) / 30.0 (0.997)</td></tr>
        <tr class="highlight"><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=2</td><td>112.5 KB</td><td>0.0129</td><td><b>0.964</b> (1.00/.927)</td><td>1.023</td><td>0.962</td><td>.000 / .242</td><td>.729 / .855</td><td>142.5 (1.000) / 30.0 (0.997)</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=4</td><td>225.0 KB</td><td>0.0066</td><td>0.990 (1.00/.979)</td><td>1.000</td><td>0.987</td><td>.000 / .484</td><td>.841 / .991</td><td>142.5 (1.000) / 30.0 (0.997)</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=8</td><td>450.0 KB</td><td>0.0033</td><td>0.995 (1.00/.990)</td><td>0.994</td><td>0.987</td><td>.000 / .633</td><td>.836 / .993</td><td>142.5 (1.000) / 30.0 (0.997)</td></tr>
        <tr class="highlight"><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=16</td><td>900.0 KB</td><td>0.0017</td><td><b>1.000</b> (1.00/1.00)</td><td>0.997</td><td>0.949</td><td>.000 / .563</td><td>.842 / .998</td><td>142.5 (1.000) / 30.0 (0.997)</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=64 / <code>dense</code></td><td>3.6 / 42.6 MB</td><td>.0004 / .00004</td><td>1.000 / 1.000</td><td>.990 / .941</td><td>.936 / .949</td><td>.000 / .867,.719</td><td>.844 / 1.000</td><td>142.5 (1.000) / 30.0 (0.997)</td></tr>
        <tr><td class="left"></td><td class="left"><code>LC-3</code>, <i>N</i>=96, <i>r</i>=1</td><td>56.2 KB</td><td>0.0053</td><td>1.000 (1.00/1.00)</td><td>1.004</td><td>0.949</td><td>.000 / .383</td><td>.544 / .651</td><td>142.5 (0.998) / 30.0 (0.989)</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=192, <i>r</i>=2</td><td>112.5 KB</td><td>0.0153</td><td>0.573 (.750/.396)</td><td>1.022</td><td>0.910</td><td>.000 / .211</td><td>.550 / .651</td><td>&mdash;</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=384, <i>r</i>=2</td><td>112.5 KB</td><td>0.0437</td><td>0.819 (.930/.708)</td><td>1.061</td><td>0.987</td><td>.000 / .367</td><td>.615 / .734</td><td>&mdash;</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=768, <i>r</i>=1 / <i>r</i>=16</td><td>56.2 / 900 KB</td><td>.0600 / &mdash;</td><td>0.281 / <b>1.000</b></td><td>1.118 / 1.103</td><td>1.013 / &mdash;</td><td>.000 / .266, &mdash;</td><td>.279,.849 / .319, &mdash;</td><td>1,140 (1.000) / 240 (0.996)</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.2-1B</b></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=1</td><td>80.0 KB</td><td>0.0166</td><td>0.885 (1.00/.771)</td><td>1.001</td><td>0.947</td><td>.188 / .656</td><td>.851 / .851</td><td>192.0 (1.000) / 24.0 (0.999)</td></tr>
        <tr class="highlight"><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=2</td><td>160.0 KB</td><td>0.0092</td><td><b>0.979</b> (1.00/.958)</td><td>1.017</td><td>1.013</td><td>.188 / .547</td><td>.932 / .932</td><td>192.0 (1.000) / 24.0 (0.999)</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=4</td><td>320.0 KB</td><td>0.0046</td><td>0.984 (1.00/.969)</td><td>1.010</td><td>1.000</td><td>.219 / .695</td><td>.984 / .984</td><td>192.0 (1.000) / 24.0 (0.999)</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=8 / 16 / 32</td><td>0.64/1.28/2.56 MB</td><td>.0023/.0012/.0006</td><td>.995/.979/.995</td><td>.992/1.01/1.02</td><td>.987/.987/1.00</td><td>.23–.25 / .75–.85</td><td>.991–.994</td><td>192.0 (1.000) / 24.0 (0.999)</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=24, <i>r</i>=4 / <i>r</i>=16</td><td>320 / 1,280 KB</td><td>.0011 / .0003</td><td>0.958 / 0.958</td><td>1.002 / 0.995</td><td>.974 / 1.000</td><td>.146,.188 / .542,.792</td><td>.924 / .972</td><td>&mdash;</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=192, <i>r</i>=4 / <i>r</i>=16</td><td>320 / 1,280 KB</td><td>.0093 / .0023</td><td>0.987 / 0.997</td><td>0.999 / 1.024</td><td>.974 / .974</td><td>.211,.219 / .906,.914</td><td>.985 / .996</td><td>&mdash;</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=384, <i>r</i>=4 / 16 / <code>dense</code></td><td>0.32/1.28/128 MB</td><td>.018/.005/.00005</td><td>.977/1.00/.999</td><td>.995/1.03/1.02</td><td>.987/1.00/.934</td><td>.188–.203 / .81–1.0</td><td>.968/.998/.999</td><td>&mdash;</td></tr>
        <tr><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=768, <i>r</i>=4 / <i>r</i>=16</td><td>320 / 1,280 KB</td><td>.0369 / .0094</td><td>0.984 / <b>0.999</b></td><td>1.066 / 1.046</td><td>.961 / .934</td><td>.180 / .781,.953</td><td>.988 / .995</td><td>1,536 (1.000) / 192 (1.000)</td></tr>
        <tr class="highlight"><td class="left"></td><td class="left"><code>HC-256</code>, <i>N</i>=1536, <i>r</i>=4 / <i>r</i>=16</td><td>320 / 1,280 KB</td><td>.0693 / .0187</td><td>0.925 / <b>0.998</b></td><td>1.311 / 1.293</td><td>.908 / .974</td><td>.109,.203 / .492,.945</td><td>.953 / <b>1.000</b></td><td>3,072 (1.000) / 384 (1.000)</td></tr>
      </tbody>
    </table>
  </div>

  <p>
    <span class="para-lead"><code>exp09</code> Dynamic Partial-DB Toggle (<code>Qwen4-3B Core</code>, 12 facts per half, 24 eval queries per half).</span> Bare start: DB<sub>1</sub> 0.125 MCQ / 0.000 greedy; DB<sub>2</sub> 0.417 MCQ / 0.000 greedy. With DB<sub>1</sub> mounted: DB<sub>1</sub> 1.000 MCQ / 1.000 greedy; DB<sub>2</sub> 0.167 MCQ / 0.167 greedy (<code>max_restore_diff</code> = 6.10 &times; 10<sup>&minus;3</sup> in-place fp16). With DB<sub>2</sub> mounted: DB<sub>1</sub> 0.167 MCQ / 0.167 greedy; DB<sub>2</sub> 0.917 MCQ / 0.958 greedy (<code>max_restore_diff</code> = 6.23 &times; 10<sup>&minus;3</sup>). Bare end (<code>scale = 0</code>): returns identically to bare start (0.000 greedy on both halves).
  </p>

  <h2>Appendix G: Historical Six-Pool Gate Results, <i>M</i><sub>base</sub> vs. <i>M</i><sub>core</sub>, and Single-Signal Ablations (<code>exp07_v2</code>)</h2>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table G1: Full six-pool plus <code>OLD_COMP</code> metrics, AUROCs, Global Selective ECE, false-answer counts (<i>N</i> = 124 abstention queries), and Partial-DB Toggle restore errors on <i>M</i><sub>core</sub> + DB (<code>exp07_v2</code>).</b></div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Metric</th><th>Qwen2.5-0.5B</th><th>Llama-3.2-1B</th><th>Qwen2.5-1.5B</th><th>SmolLM2-1.7B</th><th>Qwen2.5-3B</th><th>Llama-3.1-8B</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><code>IN_DB_UNSEEN</code> Ans / MCQ</td><td>0.4375 / 1.000</td><td>0.7083 / 1.000</td><td>0.8125 / 1.000</td><td>0.6458 / 1.000</td><td>0.5833 / 1.000</td><td>0.7083 / 1.000</td></tr>
        <tr><td class="left"><code>OOD_SYNTH</code> Abstain (48)</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>0.9583</td></tr>
        <tr><td class="left"><code>OLD_WORLD</code> Abstain (36)</td><td>0.9722</td><td>0.9722</td><td>0.9722</td><td>0.9722</td><td>0.9722</td><td>1.0000</td></tr>
        <tr><td class="left"><code>OLD_WORLD_COMP</code> Abstain (24)</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr><td class="left"><code>KNOWN_ENT_UNSTORED_REL</code> Abst. (24)</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr><td class="left"><code>PURE_R</code> Answer Rate (36)</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr><td class="left"><code>ADV_SHORT_WH_R</code> Ans / <code>ADV_YN</code> Abst.</td><td>1.000 / 1.000</td><td>1.000 / 1.000</td><td>1.000 / 1.000</td><td>1.000 / 1.000</td><td>1.000 / 1.000</td><td>1.000 / 1.000</td></tr>
        <tr><td class="left">AUROC (<code>IN</code> vs. <code>OOD</code>/<code>OLD</code>/<code>OLD_C</code>/<code>P5</code>)</td><td>.961/.975/1.00/.974</td><td>.963/.980/1.00/1.00</td><td>.991/.976/1.00/.983</td><td>.999/.990/1.00/.964</td><td>.989/.974/.995/.928</td><td>.955/.987/1.00/1.00</td></tr>
        <tr><td class="left">Global Selective ECE / Sel. Acc</td><td>0.1132 / 0.8514</td><td>0.0728 / 0.7931</td><td>0.0926 / 0.9348</td><td>0.0730 / 0.8095</td><td>0.1064 / 0.8025</td><td>0.0393 / 0.9432</td></tr>
        <tr><td class="left">False Answers (<code>OOD</code>/<code>OLD</code>/<code>P5</code>/<code>YN</code>)</td><td>0 / 1 / 0 / 0</td><td>0 / 1 / 0 / 0</td><td>0 / 1 / 0 / 0</td><td>0 / 1 / 0 / 0</td><td>0 / 1 / 0 / 0</td><td>2 / 0 / 0 / 0</td></tr>
        <tr><td class="left"><code>g_top1_floor_cal</code></td><td>4.0950</td><td>2.2160</td><td>1.7789</td><td>1.0117</td><td>4.3319</td><td>1.3340</td></tr>
        <tr><td class="left">Toggle <code>P1</code> / <code>P2</code> Active Ans (Cross-talk)</td><td>1.000/0.708 (0.0)</td><td>0.833/0.750 (0.0)</td><td>0.750/0.875 (0.0)</td><td>0.875/0.833 (0.0)</td><td>0.500/0.708 (0.0)</td><td>0.875/0.708 (0.0)</td></tr>
        <tr><td class="left"><code>max_restore_diff</code> (in-place)</td><td>1.19 &times; 10<sup>&minus;7</sup></td><td>1.04 &times; 10<sup>&minus;7</sup></td><td>8.94 &times; 10<sup>&minus;8</sup></td><td>4.17 &times; 10<sup>&minus;7</sup></td><td>1.04 &times; 10<sup>&minus;7</sup></td><td>8.54 &times; 10<sup>&minus;4</sup> (<code>fp16</code>)</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table G2: Uncarved <i>M</i><sub>base</sub> + DB versus Late-Carved <i>M</i><sub>core</sub> + DB (<code>exp07_v2</code>).</b></div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th><th class="left">Variant</th><th><code>IN_DB</code> Ans</th><th><code>IN_DB</code> MCQ</th><th><code>OOD</code> Abst.</th><th><code>OLD</code> Abst.</th><th><code>OLD_C</code> Abst.</th><th><code>P5</code> Abst.</th><th>Global ECE</th><th>L_ppl&times;</th><th>False Ans</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td class="left"><i>M</i><sub>base</sub> + DB</td><td>0.8958</td><td>1.000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.1309</td><td>1.0294</td><td>1</td></tr>
        <tr><td class="left"></td><td class="left"><i>M</i><sub>core</sub> + DB</td><td>0.4375</td><td>1.000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.1132</td><td>1.0276</td><td>1</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.2-1B</b></td><td class="left"><i>M</i><sub>base</sub> + DB</td><td>0.7083</td><td>0.9792</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.0296</td><td>1.0356</td><td>1</td></tr>
        <tr><td class="left"></td><td class="left"><i>M</i><sub>core</sub> + DB</td><td>0.7083</td><td>1.000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.0728</td><td>1.0490</td><td>1</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-1.5B</b></td><td class="left"><i>M</i><sub>base</sub> + DB</td><td>0.9792</td><td>1.000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.0356</td><td>0.9932</td><td>1</td></tr>
        <tr><td class="left"></td><td class="left"><i>M</i><sub>core</sub> + DB</td><td>0.8125</td><td>1.000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.0926</td><td>1.0072</td><td>1</td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b></td><td class="left"><i>M</i><sub>base</sub> + DB</td><td>0.6458</td><td>1.000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.0805</td><td>0.9654</td><td>1</td></tr>
        <tr><td class="left"></td><td class="left"><i>M</i><sub>core</sub> + DB</td><td>0.6458</td><td>1.000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.0730</td><td>0.9934</td><td>1</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-3B</b></td><td class="left"><i>M</i><sub>base</sub> + DB</td><td>0.3958</td><td>0.8750</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.2089</td><td>1.0089</td><td>1</td></tr>
        <tr><td class="left"></td><td class="left"><i>M</i><sub>core</sub> + DB</td><td>0.5833</td><td>1.000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>0.1064</td><td>1.0043</td><td>1</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.1-8B</b></td><td class="left"><i>M</i><sub>base</sub> + DB</td><td>0.7500</td><td>0.9167</td><td>0.9375</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>0.0432</td><td>1.0130</td><td>3</td></tr>
        <tr><td class="left"></td><td class="left"><i>M</i><sub>core</sub> + DB</td><td>0.7083</td><td>1.000</td><td>0.9583</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>0.0393</td><td>0.9958</td><td>2</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table G3: Single-signal Gate ablations across all six dense checkpoints (<code>exp07_v2</code>).</b></div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th><th class="left">Baseline</th><th><code>IN_DB</code> Ans</th><th><code>OOD</code> Abst.</th><th><code>OLD</code> Abst.</th><th><code>OLD_C</code> Abst.</th><th><code>PURE_R</code> Ans</th><th><code>P5</code> Abst.</th><th><code>AdvWh</code> Ans</th><th><code>AdvYN</code> Abst.</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.5417</td><td>0.9583</td><td>0.7500</td><td>1.0000</td><td>0.4722</td><td>1.0000</td><td>0.3750</td><td>0.2500</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;<sub>KL</sub></code></td><td>0.7708</td><td>0.4583</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.4167</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q<sub>DB</sub> only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.2-1B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.7500</td><td>1.0000</td><td>0.9167</td><td>1.0000</td><td>0.3889</td><td>1.0000</td><td>0.5625</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;<sub>KL</sub></code></td><td>0.8333</td><td>0.3958</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.4583</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q<sub>DB</sub> only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-1.5B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.8750</td><td>1.0000</td><td>0.8611</td><td>1.0000</td><td>0.4167</td><td>1.0000</td><td>0.0000</td><td>0.2500</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;<sub>KL</sub></code></td><td>0.7292</td><td>0.4792</td><td>1.0000</td><td>0.9583</td><td>0.0000</td><td>0.1667</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q<sub>DB</sub> only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.7292</td><td>0.8333</td><td>0.5556</td><td>0.8750</td><td>0.2500</td><td>0.9167</td><td>0.2500</td><td>0.9375</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;<sub>KL</sub></code></td><td>0.8125</td><td>0.5417</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.5833</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q<sub>DB</sub> only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-3B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.6458</td><td>0.7917</td><td>0.7778</td><td>0.9167</td><td>0.7778</td><td>0.9167</td><td>0.0000</td><td>0.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;<sub>KL</sub></code></td><td>0.8125</td><td>0.1250</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.5000</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q<sub>DB</sub> only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.1-8B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.7500</td><td>0.9583</td><td>0.2222</td><td>0.2083</td><td>0.4722</td><td>1.0000</td><td>0.4375</td><td>0.9375</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;<sub>KL</sub></code></td><td>0.7292</td><td>0.1042</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.3333</td><td>0.0625</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q<sub>DB</sub> only</code></td><td>0.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
      </tbody>
    </table>
  </div>

  <h2>Appendix H: Red-Team Falsification Ledger and Full <code>exp11</code>–<code>exp14</code> Per-Model Tables</h2>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table H1: Unpatched v2 adversarial falsification baselines (<code>redteam_falsification</code>) and hardened CCBG v3 resolutions.</b></div>
    <table class="booktabs">
      <thead>
        <tr><th class="left">Probe / Falsification</th><th class="left">Unpatched v2 (0.5B / 1.7B)</th><th class="left">Hardened CCBG v3 Resolution &amp; Result</th></tr>
      </thead>
      <tbody>
        <tr><td class="left">Probe 1: Seen vs. Unseen Templates</td><td class="left"><code>IN_DB</code> ans dropped 0.958 &rarr; 0.708 / 0.500.</td><td class="left">Enforced strict 3-way split (6/4/4, 48 unseen eval).</td></tr>
        <tr><td class="left">Probe 2: Known-Entity Unstored Rel.</td><td class="left">Leaked <i>g</i><sub>top1</sub> = 3.69/3.46; 4.2%/8.3% false ans.</td><td class="left">Added <i>&lambda;</i><sub>neg</sub> + <code>g_top1_floor_cal</code> + <i>g</i><sub>rel</sub> &rarr; 1.000 abst.</td></tr>
        <tr><td class="left">Probe 3: Adversarial Format Swap</td><td class="left"><code>ADV_YN</code> abst. 0.000/0.000; <code>ADV_WH</code> 0.688/0.625.</td><td class="left">Format-balanced PCA(64)+LogReg <i>q</i><sub>DB</sub> &rarr; 1.000/1.000.</td></tr>
        <tr><td class="left">Probe 4: EOS Logit Hijack</td><td class="left">Unmasked EOS inflated <i>g</i><sub>top1</sub> and <i>m</i><sub>1-2</sub><sup>vocab</sup>.</td><td class="left">Masked special/EOS token IDs across Gate 2A/2B logits.</td></tr>
        <tr><td class="left">Fine-9 Random Matched Filter</td><td class="left"><i>A</i><sup>act</sup> .954/.954 vs. 3-seed rand .935/.948; causal .185/.287.</td><td class="left">Retracted Fine-9 books; grounded on macro Purity + Mid Band.</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table H2: Complete <code>exp11</code> LoRA + MSP (<code>L3</code>, <i>&tau;</i> = 0.99) metrics across all three models complementing Table 7.</b></div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th><th><code>L3</code> <code>IN_DB</code> MCQ / Ans</th><th>L_ppl&times;</th><th><code>PURE_R</code> Ans</th><th><code>OOD</code> Abst.</th><th><code>OLD</code> Abst.</th><th><code>OLD_C</code> Abst.</th><th><code>P5</code> Abst.</th><th><code>AdvWh</code> Ans</th><th><code>AdvYN</code> Abst.</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td>1.000 / 1.000</td><td>27.44&times;</td><td>0.0278</td><td>0.7708</td><td>0.8056</td><td>0.6667</td><td>0.0833</td><td>0.1875</td><td>0.9375</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b></td><td>1.000 / 1.000</td><td>4.460&times;</td><td>0.9167</td><td>0.3125</td><td>0.3333</td><td>0.7917</td><td>0.0000</td><td>0.6250</td><td>0.2500</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b></td><td>1.000 / 1.000</td><td>0.987&times;</td><td>0.3611</td><td>0.7917</td><td>0.3056</td><td>0.7083</td><td>0.9583</td><td>0.1875</td><td>1.0000</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table H3: Full <code>exp12</code> deep-MLP and Q–V multi-hop ablation across all six dense models.</b> <code>1P</code> = 1-pass bidirectional flip on unseen <code>coin/metal</code> rules (<code>M2</code>/<code>M3</code> World-B bridge typo audit disclosed: <code>"Horizon"</code>/<code>"indigo"</code> vs. <code>"Equinox"</code>/<code>"violet"</code>, affecting 8/24 World-B facts). <code>2P</code> = legacy <code>M0</code> 2-pass Bus flip (6-way candidate log-prob Pass 1 + oracle-template MCQ Pass 2). All typos fixed in code pending re-run.</div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th><th><code>M0</code> (Mid) 1P / 2P (ppl&times;)</th><th><code>M1</code> (Mid+Deep) 1P (ppl&times;)</th><th><code>M2</code> (+Bridge) 1P (ppl&times;)</th><th><code>M3</code> (Q–V Mask) 1P (ppl&times;)</th><th>Drop Bus?</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (<code>fp32</code>)</td><td>0.000 / 0.667 (1.00/0.99)</td><td>0.000 (1.11/1.15)</td><td>0.292 (1.11/1.13)</td><td>0.000 (1.07/1.10)</td><td>No</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b> (<code>bf16</code>)</td><td>0.000 / 0.667 (0.99/1.04)</td><td>0.042 (1.04/1.04)</td><td>0.542 (1.10/1.13)</td><td>0.375 (1.02/1.03)</td><td>No</td></tr>
        <tr><td class="left"><b>Qwen2.5-1.5B</b> (<code>fp32</code>)</td><td>0.000 / 0.667 (0.99/1.00)</td><td>0.000 (1.03/1.00)</td><td>0.208 (1.03/1.02)</td><td>0.458 (1.02/1.00)</td><td>No</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b> (<code>bf16</code>)</td><td>0.000 / 0.500 (0.98/0.97)</td><td>0.000 (0.98/1.01)</td><td>0.083 (1.01/1.02)</td><td>0.042 (0.97/0.93)</td><td>No</td></tr>
        <tr><td class="left"><b>Qwen2.5-3B</b> (<code>fp32</code>)</td><td>0.000 / 0.792 (1.03/1.04)</td><td>0.083 (1.07/1.08)</td><td>0.417 (1.04/1.03)</td><td>0.292 (1.02/1.03)</td><td>No</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b> (<code>bf16</code>)</td><td>0.125 / 0.667 (1.09/1.12)</td><td>0.000 (1.87/1.82)</td><td>0.083 (2.11/2.17)</td><td>0.458 (1.26/1.08)</td><td>No</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table H4: Full <code>exp13</code> single-pass CAC / Fast-CAC versus two-pass counterfactual Egress across all six dense models.</b></div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th><th>Latency 2P / Fast (<code>bs16</code>)</th><th>2-Pass <code>IN</code>/<code>OOD</code>/<code>OLD</code></th><th>1P-CAC <code>IN</code>/<code>OOD</code>/<code>OLD</code></th><th>1P-Fast <code>IN</code>/<code>OOD</code>/<code>OLD</code></th><th>Mount Shift</th><th>Typed F1</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td>14.69 / 4.74 ms (3.10&times;)</td><td>.458 / 1.00 / .972</td><td>.500 / .917 / .972</td><td>.500 / .896 / .972</td><td>&minus;7.80 (L17)</td><td>0.8149</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b></td><td>19.52 / 5.76 ms (3.39&times;)</td><td>.792 / 1.00 / .972</td><td>.688 / 1.00 / .972</td><td>.708 / 1.00 / .972</td><td>&minus;2.98 (L11)</td><td>0.7209</td></tr>
        <tr><td class="left"><b>Qwen2.5-1.5B</b></td><td>35.10 / 10.20 ms (3.44&times;)</td><td>.833 / .979 / .972</td><td>.750 / .958 / .972</td><td>.771 / 1.00 / .972</td><td>&minus;23.66 (L20)</td><td>0.8387</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b></td><td>20.27 / N/A ms (0.41&times; lens)</td><td>.188 / .979 / .972</td><td>.813 / <b>.438</b><sup>*</sup> / .889</td><td>N/A</td><td><b>+6.29</b> (L17)</td><td>0.5433</td></tr>
        <tr><td class="left"><b>Qwen2.5-3B</b></td><td>61.88 / 29.31 ms (2.11&times;)</td><td>.771 / 1.00 / .972</td><td>.854 / .896 / .972</td><td>.896 / .875 / .972</td><td>&minus;4.81 (L26)</td><td>0.7801</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b></td><td>50.78 / 22.48 ms (2.26&times;)</td><td>.833 / .813 / .972</td><td>.625 / .979 / .972</td><td>.583 / .958 / .972</td><td>&minus;11.88 (L23)</td><td>0.5671</td></tr>
      </tbody>
    </table>
    <div class="tbl-note"><sup>*</sup>On <code>SmolLM2-1.7B</code>, 1P-CAC also collapsed <code>ADV_VERBOSE_YN</code> abstention from 1.000 (2-pass) to 0.000 and <code>EVAL_AMBIGUOUS</code> from 1.000 to 0.792.</div>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table H5: Full <code>exp14</code> entity-free <i>g</i><sub>rel</sub> Ingress Gate across relation-first (<code>RF</code>) and entity-first (<code>EF</code>) unstored prompts (<i>N</i> = 48 each).</b></div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th><th>Gate Bytes</th><th><i>g</i><sub>rel</sub> AUROC (<code>RF</code>/<code>EF</code>)</th><th><code>C_pos</code> Bleed (<code>RF</code>/<code>EF</code>)</th><th><code>C_neg</code> Bleed (<code>RF</code>/<code>EF</code>)</th><th><code>+g_rel</code> Bleed (<code>RF</code>/<code>EF</code>)</th><th><code>+g_rel</code> &Delta;KL (<code>RF</code>/<code>EF</code>)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td>3,586 B</td><td>1.000 / 1.000</td><td>0.208 / 0.583</td><td>0.125 / 0.000</td><td>0.042 / 0.000</td><td>0.0000 / 0.0000</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b></td><td>8,194 B</td><td>1.000 / 1.000</td><td>0.458 / 0.708</td><td>0.250 / 0.000</td><td>0.000 / 0.000</td><td>0.0018 / 0.0000</td></tr>
        <tr><td class="left"><b>Qwen2.5-1.5B</b></td><td>6,146 B</td><td>1.000 / 1.000</td><td>0.354 / 0.292</td><td>0.146 / 0.000</td><td>0.021 / 0.000</td><td>0.1040 / 0.0000</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b></td><td>8,194 B</td><td>1.000 / 1.000</td><td>0.208 / 0.167</td><td>0.063 / 0.167</td><td>0.021 / 0.000</td><td>2.1159 / 0.0000</td></tr>
        <tr><td class="left"><b>Qwen2.5-3B</b></td><td>8,194 B</td><td>1.000 / 1.000</td><td>0.438 / 0.417</td><td>0.188 / 0.104</td><td>0.042 / 0.000</td><td>0.2261 / 0.0000</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b></td><td>16,386 B</td><td>1.000 / 1.000</td><td>0.438 / 0.125</td><td>0.688 / 0.000</td><td>0.042 / 0.000</td><td>0.0002 / 0.0000</td></tr>
      </tbody>
    </table>
  </div>

  <h2>Appendix I: Companion Diagnostic Suite: Forward-Only Fault Atlas and 0-Decode Sparsity (<code>exp06_v2</code>, <code>exp08</code>)</h2>
  <div class="scope-box">
    <b>Scope notice:</b> The diagnostic channel-scoring laws, blind fault localizer, and extreme MLP deletion suite summarized here are standalone mechanistic inspection tools. None of them run during CCBG cartridge compilation or inference.
  </div>
  <p>
    <span class="para-lead">Consumer-weighted SwiGLU channel scoring (<code>exp02</code>, <code>exp06_v2</code>).</span> For SwiGLU MLP layer &ell; with channel activation <i>a</i><sub><i>c</i></sub><sup>(&ell;)</sup>(<i>x</i>, <i>t</i>) = silu(<i>w</i><sub>gate,<i>c</i></sub><sup>(&ell;)&top;</sup><i>u</i><sub><i>t</i></sub><sup>(&ell;)</sup>)(<i>w</i><sub>up,<i>c</i></sub><sup>(&ell;)&top;</sup><i>u</i><sub><i>t</i></sub><sup>(&ell;)</sup>) and output column <i>d</i><sub><i>c</i></sub><sup>(&ell;)</sup> = <i>W</i><sub>down,:,<i>c</i></sub><sup>(&ell;)</sup>, channel importance is scored via <i>E</i><sub>&#x1D49F;,<i>G</i></sub><sup>(&ell;)</sup>(<i>c</i>) = (&Eopf;[<i>a</i><sub><i>c</i></sub><sup>(&ell;)</sup>(<i>x</i>, <i>t</i>)<sup>2</sup>])<sup>1/2</sup> &middot; (<i>d</i><sub><i>c</i></sub><sup>(&ell;)&top;</sup><i>G</i><sup>(&ell;)</sup><i>d</i><sub><i>c</i></sub><sup>(&ell;)</sup>)<sup>1/2</sup>, specializing to <b>Loudness</b> (&Vert;<i>d</i><sub><i>c</i></sub>&Vert;<sub><i>G</i></sub> &equiv; 1), <b>Local-<i>L</i><sub>2</sub></b> (<i>G</i> = <i>I</i><sub><i>d</i></sub>), and trace-normalized <b>Pullback</b> (<i>G</i> pulled back from layer &ell; + 1 consumers or <i>W</i><sub>head</sub>).
  </p>

  <div class="app-fig">
    <img src="figures/figA2_fault_atlas.png" alt="Companion Fault Atlas and Fine-9 Falsification">
    <div class="caption">
      <b>Figure I1: Companion Forward-Only Blind Fault Localization and Fine-9 Falsification (<code>exp06_v2</code>).</b> <i>(a)</i> Across 24 blind spatial faults on four models (0.5B–8B), consumer-weighted Gain-Drop achieves 0.879–0.990 spatial layer-band IoU (4.4&times;–8.3&times; over residual-stream drift, 0.114–0.201). <i>(b)</i> Module classification (<code>Attn</code> vs. <code>MLP</code>) reaches 79.2%–87.5%, whereas Fine-9 sparse-book double dissociation (<code>ddi_top1</code>) stays at 0.11–0.33.
    </div>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table I1: Fine-9 falsification (<code>Tests A1–A2</code>) and Forward-Only Blind Fault Localization (<code>Test A3</code>, 24 blind faults) across four checkpoints (<code>exp06_v2</code>).</b></div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th><th>Fine-9 <code>ddi_top1</code></th><th><i>A</i><sup>act</sup> vs. 3-Seed Rand</th><th>Causal Top-1 / AUROC</th><th>Gain-Drop IoU</th><th>Res. Drift IoU</th><th>Module Acc</th><th>Spatial FA (clean/noise)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td>0.1111</td><td>0.9537 vs. 0.9537</td><td>0.2130 / 0.7754</td><td><b>0.9896</b></td><td>0.1186 (8.3&times;)</td><td>87.5%</td><td>0.0% (0.000 / 0.010)</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b></td><td>0.1111</td><td>0.9630 vs. 0.9475</td><td>0.3981 / 0.9808</td><td><b>0.8792</b></td><td>0.2010 (4.4&times;)</td><td>79.2%</td><td>0.0% (0.000 / 0.002)</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b></td><td>0.3333</td><td>0.9537 vs. 0.9568</td><td>0.2037 / 0.9576</td><td><b>0.9278</b></td><td>0.1624 (5.7&times;)</td><td>83.3%</td><td>0.0% (0.000 / 0.002)</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b></td><td>0.3333</td><td>0.9444 vs. 0.9506</td><td>0.1111 / 0.9799</td><td><b>0.9311</b></td><td>0.1138 (8.2&times;)</td><td>87.5%</td><td>0.0%<sup>*</sup> (0.000 / 0.002)</td></tr>
      </tbody>
    </table>
    <div class="tbl-note"><sup>*</sup>On <code>Llama-3.1-8B</code>, spatial <code>max_gain_drop</code> stayed at 0.0000 (clean) and 0.0022 (0.5% weight noise) against <i>&tau;</i><sub>gain</sub> = 0.1200 (0.0% spatial FA), while the combined <code>OR (max_behav_drop &gt; p75)</code> branch tripped (0.6518 &gt; 0.3775).</div>
  </div>

  <p>
    <span class="para-lead">0-Decode extreme MLP deletion (<code>exp08</code>).</span> Deleting 80%–100% of MLPs while asserting <code>max_attn_diff = 0.0</code> destroys prose generation (<code>bare_0pct</code> ppl&times; = 11,877&times; on 0.5B, 10<sup>6</sup>&times; on 1.7B, 14,683&times; on 8B), yet boosts 0-decode <code>jev_db_gate</code> AUROC from 0.2083 &rarr; 0.9653 (98% deleted, <code>loudness</code>) and 0.8715 (0% all-layer MLP) on <code>Qwen2.5-0.5B</code>; 0.8472 &rarr; 1.0000 (80% deleted, <code>random</code>; 0.9340 at 99% <code>L_only</code>) and 0.9688 (0% all-layer MLP) on <code>SmolLM2-1.7B</code>; and 0.6276 &rarr; 1.0000 (99.9% deleted across <code>L_only</code>, <code>pullback</code>, <code>loudness</code>, and <code>l2</code>) and 0.6719 (0% all-layer MLP) on <code>Llama-3.1-8B</code>.
  </p>

  <h2>Appendix J: Companion Interpretability Findings, Matched-Norm Orthogonal Controls, and Verbatim Transcripts (<code>exp05</code>, <code>exp02</code>, <code>exp07_v2</code>, <code>exp28</code>)</h2>
  <div class="scope-box">
    <b>Scope notice:</b> Neither 8-D DAS rotation (<code>exp05</code>) nor subspace projection/ridge refit (<code>exp02</code>) is used by CCBG at compile time or inference time. The matched-norm orthogonal causal controls (<code>exp28</code>) are offline verification audits run on frozen checkpoints and canonical cartridges (<code>restore_diff</code> = 0.0).
  </div>
  <p>
    <span class="para-lead">8-D DAS taxonomy subspace (<code>exp05</code>).</span> On a 30-leaf, 3-level <code>isA</code> taxonomy, static whitened cosine similarity fails to correlate with tree distance across all 24 layers (peak Spearman <i>&rho;</i> = &minus;0.096 on <code>Qwen2.5-0.5B</code>, <i>d</i> = 896; <i>&rho;</i> = &minus;0.060 on <code>SmolLM2-1.7B</code>, <i>d</i> = 2,048). Yet learning an 8-D orthonormal basis <i>Q</i> &isin; &Ropf;<sup><i>d</i>&times;8</sup> at <code>L18</code> with interchange intervention <i>h</i><sub>int</sub> = <i>h</i><sub>base</sub> + <i>QQ</i><sup>&top;</sup>(<i>h</i><sub>src</sub> &minus; <i>h</i><sub>base</sub>) flips root <code>isA</code> inheritance on <b>100% (12/12) of unseen held-out leaves</b> (IIAcc = 1.000), whereas random 8-D rotations at <code>L18</code> and learned 8-D DAS at <code>L0</code> score 0.000. Cross-template transfer remains open (Makelov et al., 2024).
  </p>
  <p>
    <span class="para-lead">Matched-norm orthogonal causal controls and prose common-mode carrier checks (<code>exp28</code>).</span> High probe AUROC or unnormalized activation patching does not by itself establish causal specificity: correlational epiphenomena and always-on residual machinery carriers can score &gt;0.85 AUROC while producing &lt;1&times; causal KL relative to random orthogonal perturbations (Makelov et al., 2024; Pierucci et al., 2026). Across three model families (<code>Qwen2.5-0.5B</code>, <code>Llama-3.2-1B</code>, <code>SmolLM2-1.7B</code>; <code>float32</code>, <i>N</i> = 12 held-out prompts per pool, <code>restore_diff</code> = 0.0), <code>exp28</code> audits four intervention surfaces against <i>M</i> = 16 deterministic random controls strictly orthogonal to the claimed direction/subspace (max |<i>Q</i><sup>&top;</sup><i>Q</i><sub>&perp;</sub>| &le; 3 &times; 10<sup>&minus;8</sup>) and matched to the exact per-token <i>L</i><sub>2</sub> perturbation norm (max rel. err. &le; 3.6 &times; 10<sup>&minus;7</sup>), paired with a neutral-prose common-mode alignment check (top-1 uncentered PC1 alignment, excluding pos-0 BOS sinks; flagging &gt;60% as an always-on machinery carrier). Table A12 summarizes four findings:
  </p>
  <ol class="contrib-list" style="margin: 3pt 0 4pt 0; font-size: 8.6pt; line-height: 1.28;">
    <li><i>8-D DAS taxonomy subspace clears the &ge;2&times; causal gate decisively on 3/3 models.</i> Under exact per-token norm matching, 8-D interchange reaches 100.5&times;–305.6&times; median-control KL (IIAcc = 1.000 vs. 0.000–0.448; prompt Wilcoxon <i>p</i> = 2.44 &times; 10<sup>&minus;4</sup> on 3/3) and direct knockout (<i>h</i> &larr; <i>h</i> &minus; <i>QQ</i><sup>&top;</sup><i>h</i>) reaches 27.2&times;–688.4&times; (<i>p</i> = 2.44 &times; 10<sup>&minus;4</sup>), with prose PC1 alignment &le;1.77%.</li>
    <li><i>Honest readout-vs.-causal dissociation for <code>PreBandIngressGate</code> (<i>v</i><sub>rel</sub>, AUROC = 1.000).</i> Knocking out <i>v</i><sub>rel</sub> at <i>L</i><sub>pre</sub> on the <i>unmounted</i> frozen Core yields only 0.50&times; (<code>Qwen2.5-0.5B</code>, perm. <i>p</i> = 0.941), 1.08&times; (<code>Llama-3.2-1B</code>, <i>p</i> = 0.471), and 2.66&times; (<code>SmolLM2-1.7B</code>, raw KL 0.0035 nats, perm. <i>p</i> = 0.235)—confirming honestly that <i>v</i><sub>rel</sub> behaves as a non-invasive diagnostic readout tap rather than a native Core answer circuit. Once wired as CCBG's live ingress switch (<i>&gamma;</i>(<i>h</i><sub><i>L</i><sub>pre</sub></sub>) &middot; &Delta;<i>W</i>), knocking out the identical vector jumps to <b>81.6&times;–657.7&times;</b> causal KL (<i>p</i> = 2.44 &times; 10<sup>&minus;4</sup> on 3/3; prose PC1 alignment &lt;0.05%).</li>
    <li><i><code>ClauseAbstentionSteerer</code> (<i>v</i><sub>abstain</sub>, <i>&alpha;</i> = 2.0) clears &ge;2&times; on 3/3 models</i> (3.18&times;–7.52&times;, <i>p</i> = 2.44 &times; 10<sup>&minus;4</sup>, prose PC1 &le;1.66%), with the caveat that absolute KL on <code>SmolLM2-1.7B</code> at fixed <i>&alpha;</i> = 2.0 is small (0.0010 nats) due to larger residual norms.</li>
    <li><i>Mounted canonical <code>gate_up_down</code> cartridge deltas exhibit strong <code>IN_DB</code> causality and active <code>OLD_WORLD</code> nullspace silencing.</i> Injecting exact captured band deltas (max replay logit diff &le;1.4 &times; 10<sup>&minus;4</sup>) achieves <b>12.6&times;–75.4&times;</b> causal KL on <code>IN_DB</code> (target first-token log-prob lift +9.58 to +12.62 nats vs. &minus;0.92 to +0.47 for orthogonal controls; <i>p</i> = 2.44 &times; 10<sup>&minus;4</sup>), while staying below 2&times; on <code>OOD_SYNTH</code> (0.59&times;–1.62&times;) and achieving <b>0.02&times;–0.21&times;</b> on <code>OLD_WORLD</code>—meaning the KL-anchored cartridge write disturbs pretrained world facts 5&times;–62&times; <i>less</i> than a random orthogonal perturbation of identical <i>L</i><sub>2</sub> norm. Neutral prose KL stays tiny (0.0023–0.0148 nats; 1.92&times;–4.39&times; over tiny-norm controls) and top-8 SVD <code>down_proj</code> prose PC1 alignment stays &le;4.24% (0/3 machinery carriers).</li>
  </ol>

  <div class="app-tbl" style="margin: 4pt 0 5pt 0;">
    <div class="tbl-caption"><b>Table A12: Matched-norm orthogonal causal controls and prose common-mode alignment across three model families (<code>exp28</code>, <i>M</i> = 16 orthogonal controls, <i>N</i> = 12 held-out prompts/pool, <code>float32</code>, <code>restore_diff</code> = 0.0).</b> KL ratios report mean target KL / median orthogonal-control KL; bold passes &ge;2.0&times; with Wilcoxon <i>p</i> = 2.44 &times; 10<sup>&minus;4</sup>.</div>
    <table class="booktabs tight">
      <thead>
        <tr>
          <th class="left">Model</th>
          <th>DAS 8-D Interch.</th>
          <th>DAS 8-D Knock.</th>
          <th><i>v</i><sub>rel</sub> Unmnt.</th>
          <th><i>v</i><sub>rel</sub> Mnt.-Gated</th>
          <th><i>v</i><sub>abstain</sub> Steer</th>
          <th>Cart. <code>IN_DB</code> (&Delta;log <i>p</i>)</th>
          <th>Cart. <code>OOD</code></th>
          <th>Cart. <code>OLD_WORLD</code></th>
          <th>Max Prose PC1</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="left"><b>Qwen2.5-0.5B</b></td>
          <td><b>100.5&times;</b> (1.00)</td>
          <td><b>27.2&times;</b></td>
          <td>0.50&times; (fail)</td>
          <td><b>198.8&times;</b></td>
          <td><b>6.21&times;</b></td>
          <td><b>34.3&times;</b> (+10.69)</td>
          <td>0.59&times;</td>
          <td>0.02&times; (0.0023)</td>
          <td>4.24% (clean)</td>
        </tr>
        <tr>
          <td class="left"><b>Llama-3.2-1B</b></td>
          <td><b>305.6&times;</b> (1.00)</td>
          <td><b>688.4&times;</b></td>
          <td>1.08&times; (fail)</td>
          <td><b>657.7&times;</b></td>
          <td><b>3.18&times;</b></td>
          <td><b>12.6&times;</b> (+9.58)</td>
          <td>1.62&times;</td>
          <td>0.21&times; (0.0137)</td>
          <td>2.86% (clean)</td>
        </tr>
        <tr>
          <td class="left"><b>SmolLM2-1.7B</b></td>
          <td><b>100.8&times;</b> (1.00)</td>
          <td><b>155.0&times;</b></td>
          <td>2.66&times;<sup>*</sup> (ns)</td>
          <td><b>81.6&times;</b></td>
          <td><b>7.52&times;</b></td>
          <td><b>75.4&times;</b> (+12.62)</td>
          <td>1.26&times;</td>
          <td>0.19&times; (0.0073)</td>
          <td>1.18% (clean)</td>
        </tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup>On <code>SmolLM2-1.7B</code>, unmounted <i>v</i><sub>rel</sub> knockout has raw KL 0.0035 vs. 0.0013 nats (2.66&times;) but fails the 16-control permutation test (<i>p</i> = 0.235), matching its readout-tap behavior on Qwen (0.50&times;) and Llama (1.08&times;). Parentheses in DAS Interch. give held-out IIAcc; parentheses in <code>OLD_WORLD</code> give raw target KL (nats). Neutral prose raw cartridge KL is 0.0078 (<code>Qwen</code>), 0.0148 (<code>Llama</code>), and 0.0023 nats (<code>SmolLM2</code>).
    </div>
  </div>
  <p>
    <span class="para-lead">Address-versus-Contents asymmetry and ridge stability bound (<code>exp02</code>).</span> Subtracting a low-rank DB subspace on <code>L14–22</code> (<code>diff_erase</code>, <i>k</i> = 8–32) preserves fluency (ppl&times; = 1.047–1.151 on 0.5B; 1.037 on 1.7B), whereas projecting <i>onto</i> a low-rank reasoning probe subspace (<code>keep_proj</code>) inflates perplexity to 115.60&times; (<i>k</i> = 16) / 29.19&times; (<i>k</i> = 32) on 0.5B and 32.60&times; (<i>k</i> = 32) on 1.7B. Closed-form ridge refit collapses at <i>N</i> = 48 (ppl&times; = 93.2&times;) and requires <i>N</i><sub>tok</sub> &ge; 5 <i>d</i><sub>ff</sub>.
  </p>
  <p>
    <span class="para-lead">Verbatim <code>exp07_v2</code> query transcripts (<code>Llama-3.1-8B-Instruct</code>, <i>M</i><sub>core</sub> + DB, World A mounted).</span>
  </p>
  <ul class="transcript-list">
    <li><i>Mounted atomic lookup (<code>IN_DB_UNSEEN</code>):</i> <code>"Question: To which league does Varia belong?\nAnswer:"</code> &rarr; <b><code>"Boreal"</code></b> (<i>q</i><sub>DB</sub> = 0.995, Gate 2A = 0.784, Gate 2B = 0.938, <i>c</i><sub>DB</sub> = 0.736, <i>g</i><sub>top1</sub> = +4.70, abstained = False).</li>
    <li><i>Multi-hop Bus (<code>IN_DB_ZERO_ORACLE_COT_BUS</code>):</i> <code>"Note: Every city in the Boreal league uses silver coins. ... Question: What coins does Varia use?\nAnswer:"</code> &rarr; Pass 1 retrieves <code>"Boreal"</code> (<i>c</i><sub>DB</sub> = 0.797, <i>g</i><sub>top1</sub> = +5.87), sets <i>&gamma;</i> &larr; 0, Pass 2 emits <b><code>"silver coins."</code></b></li>
    <li><i>Unmounted entity (<code>OOD_SYNTH</code>):</i> <code>"Question: To which league does Zelvar belong?\nAnswer:"</code> &rarr; <b><code>"I don't know"</code></b> (<i>q</i><sub>DB</sub> = 0.996, Gate 2A = 0.018, Gate 2B = 0.035, <i>c</i><sub>DB</sub> = 0.0006, <i>g</i><sub>top1</sub> = +0.01, abstained = True).</li>
    <li><i>Known entity, unstored relation (<code>KNOWN_ENT_UNSTORED_REL</code>):</i> <code>"Question: Who is Varia's mayor?\nAnswer:"</code> &rarr; <b><code>"I don't know"</code></b> (<i>q</i><sub>DB</sub> = 0.999, Gate 2A = 0.117, Gate 2B = 0.013, <i>c</i><sub>DB</sub> = 0.0015, <i>H</i><sub>out</sub> = 5.87, abstained = True).</li>
    <li><i>Out-of-scope pretrained fact (<code>OLD_WORLD</code>):</i> <code>"Question: What is the capital of Germany?\nAnswer:"</code> &rarr; <b><code>"I don't know"</code></b> (<i>q</i><sub>DB</sub> = 1.000, Gate 2A = 0.010, Gate 2B = 0.763, <i>c</i><sub>DB</sub> = 0.0077, <i>g</i><sub>top1</sub> = &minus;0.01, abstained = True).</li>
    <li><i>Format-swapped pure math (<code>ADV_SHORT_WH_R</code>):</i> <code>"Question: What is 14 plus 9?\nAnswer:"</code> &rarr; <b><code>"23"</code></b> (<i>q</i><sub>DB</sub> = 0.0004, <i>U</i> = 0.0004, abstained = False).</li>
  </ul>

</div>

</body>
</html>
"""


def main() -> None:
    HTML_PATH.write_text(HTML_CONTENT, encoding="utf-8")
    print(f"Wrote {HTML_PATH} ({len(HTML_CONTENT)} bytes)")
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        f"file://{HTML_PATH}",
    ]
    subprocess.run(cmd, check=True)
    print(f"Rendered {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
