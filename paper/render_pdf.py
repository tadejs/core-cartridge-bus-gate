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
    font-size: 9.36pt;
    line-height: 1.348;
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
    padding-bottom: 8pt;
    margin-bottom: 8pt;
    border-top: 1.5pt solid #111111;
    border-bottom: 0.75pt solid #111111;
  }
  .paper-title {
    font-size: 14.2pt;
    line-height: 1.20;
    font-weight: 700;
    margin: 6pt 0 6pt 0;
    letter-spacing: -0.1pt;
  }
  .paper-author {
    font-size: 10.0pt;
    font-weight: 700;
    margin: 0;
  }
  .paper-affil {
    font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
    font-size: 8.2pt;
    color: #333333;
    margin: 1pt 0 2pt 0;
  }

  /* Abstract Box */
  .abstract-block {
    margin: 0 0 8pt 0;
  }
  .abstract-title {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.2pt;
    font-weight: 700;
    text-align: center;
    margin: 0 0 3.5pt 0;
    letter-spacing: 0.2pt;
  }
  .abstract-body {
    font-size: 8.45pt;
    line-height: 1.26;
    margin: 0 4pt;
  }

  /* Section Headings */
  h2 {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 10.4pt;
    font-weight: 700;
    margin: 10.5pt 0 4pt 0;
    color: #111111;
    text-align: left;
    break-after: avoid;
    page-break-after: avoid;
  }
  h3 {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 9.4pt;
    font-weight: 700;
    margin: 8.5pt 0 3.2pt 0;
    color: #1A1A1A;
    text-align: left;
    break-after: avoid;
    page-break-after: avoid;
  }

  p {
    margin: 0 0 5.6pt 0;
  }

  .para-lead {
    font-weight: 700;
  }

  ol.contrib-list, ol.stage-list {
    margin: 3pt 0 5.5pt 0;
    padding-left: 14pt;
  }
  ol.contrib-list li, ol.stage-list li {
    margin-bottom: 3.5pt;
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
    font-size: 7.85pt;
    background: #F6F8FA;
    padding: 0.3pt 1.6pt;
    border-radius: 1.5pt;
  }
  table code {
    background: transparent;
    padding: 0;
    font-size: 7.35pt;
  }

  /* Math Typography & Equations */
  math {
    font-family: "DejaVu Serif", "Liberation Serif", Cambria, serif;
    font-size: 9.0pt;
  }
  .m {
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, serif;
    white-space: nowrap;
  }
  .m i {
    font-style: italic;
  }
  .eq-box {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5.5pt 0;
    padding: 3.5pt 4pt;
    background: #FAFBFD;
    border-left: 1.6pt solid #1B4F72;
    break-inside: avoid;
    page-break-inside: avoid;
    text-align: left;
  }
  .eq-content {
    flex: 1;
    font-size: 8.35pt;
    line-height: 1.38;
  }
  .eq-num {
    font-size: 8.4pt;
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
    font-size: 6.7pt;
    color: #1B4F72;
    padding-top: 1pt;
  }

  /* Figures & Tables */
  .fig-span {
    column-span: all;
    margin: 6pt 0 7.5pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .fig-span img {
    width: 100%;
    max-width: 7.15in;
    height: auto;
    display: block;
    margin: 0 auto 3.5pt auto;
  }
  .fig-span.teaser img {
    max-width: 6.32in;
  }
  .caption {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 7.65pt;
    line-height: 1.24;
    color: #1F2937;
    text-align: justify;
    margin: 0 2pt;
  }
  .caption b {
    color: #0F172A;
  }

  .tbl-span {
    column-span: all;
    margin: 6pt 0 7.5pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .tbl-caption {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 7.7pt;
    line-height: 1.24;
    color: #1F2937;
    text-align: justify;
    margin: 0 0 3.5pt 0;
  }
  table.booktabs {
    width: 100%;
    border-collapse: collapse;
    border-top: 1.2pt solid #111111;
    border-bottom: 1.2pt solid #111111;
    font-size: 7.45pt;
    line-height: 1.20;
  }
  table.booktabs thead th {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-weight: 700;
    font-size: 7.25pt;
    color: #111111;
    padding: 3pt 3.5pt;
    border-bottom: 0.75pt solid #222222;
    text-align: center;
    vertical-align: bottom;
  }
  table.booktabs thead th.left,
  table.booktabs tbody td.left {
    text-align: left;
  }
  table.booktabs tbody td {
    padding: 2.2pt 3.5pt;
    text-align: center;
    vertical-align: top;
  }
  table.booktabs tbody tr.midrule td {
    border-top: 0.5pt solid #9CA3AF;
  }
  table.booktabs tbody tr.highlight td {
    background: #F0F6FA;
    font-weight: 700;
  }
  .tbl-note {
    font-size: 7.05pt;
    line-height: 1.20;
    color: #374151;
    margin-top: 2.5pt;
    text-align: justify;
  }

  .footnote-inline {
    font-size: 7.45pt;
    line-height: 1.22;
    color: #374151;
    border-top: 0.5pt solid #9CA3AF;
    padding-top: 2.5pt;
    margin: 4pt 0 5pt 0;
  }

  /* Page Breaks & References & Appendix */
  .page-break {
    break-before: page;
    page-break-before: always;
  }

  .ref-list {
    column-count: 2;
    column-gap: 0.24in;
    font-size: 7.9pt;
    line-height: 1.24;
    text-align: left;
  }
  .ref-list p {
    padding-left: 11pt;
    text-indent: -11pt;
    margin: 0 0 3.8pt 0;
    break-inside: avoid;
  }

  .algo-box {
    margin: 6pt 0 6.5pt 0;
    padding: 5pt 6.5pt;
    background: #F8FAFC;
    border: 0.75pt solid #1B4F72;
    border-radius: 2pt;
    font-size: 8.15pt;
    line-height: 1.27;
    text-align: left;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .algo-title {
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    font-size: 8.25pt;
    font-weight: 700;
    color: #1B4F72;
    border-bottom: 0.5pt solid #CBD5E1;
    padding-bottom: 2.5pt;
    margin-bottom: 3.5pt;
  }
  .algo-step {
    margin: 0 0 2.2pt 0;
  }

  .appendix-wrap {
    font-size: 8.12pt;
    line-height: 1.185;
  }
  .appendix-wrap table.booktabs tbody td {
    padding: 1.65pt 3.0pt;
  }
  .appendix-wrap h2 {
    font-size: 9.9pt;
    margin-top: 7.5pt;
    margin-bottom: 2.5pt;
    border-bottom: 0.6pt solid #D1D5DB;
    padding-bottom: 1.5pt;
  }
  .scope-box {
    background: #F8FAFC;
    border-left: 2pt solid #475569;
    padding: 2.5pt 6pt;
    margin: 2.5pt 0 4pt 0;
    font-size: 7.85pt;
    color: #1E293B;
  }
  .app-tbl {
    margin: 4pt 0 5.5pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .app-fig {
    margin: 4pt 0 5.5pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  .appendix-wrap p {
    margin: 0 0 3.8pt 0;
  }
  .app-fig img {
    width: 80%;
    max-width: 5.85in;
    height: auto;
    display: block;
    margin: 0 auto 2pt auto;
  }
</style>
</head>
<body>

<!-- ==================== MAIN BODY (SECTIONS 1-7, TARGET <= 8 PAGES) ==================== -->
<div class="two-col">

  <div class="paper-header">
    <div class="paper-title">Core–Cartridge–Bus–Gate (CCBG): Reversible, Provenance-Gated Parametric Memory for Language Models</div>
    <p class="paper-author">Tadej Štajner</p>
    <p class="paper-affil">tadej.tadej@gmail.com</p>
  </div>

  <div class="abstract-block">
    <div class="abstract-title">Abstract</div>
    <p class="abstract-body">
      Pretrained language models fuse procedural reasoning with static trivia inside the same dense weights, violating three knowledge-engineering invariants: compact structured encoding outside the context window, fine-grained revocability without retraining, and safety by construction against confabulation. We introduce <b>Core–Cartridge–Bus–Gate (CCBG)</b>, a runtime architecture that freezes the base Transformer as the reasoning <b>Core</b> (0% of self-attention modified; owns the conversation turn and never hard-aborts on a missing fact), compiles portable (<i>s</i>, <i>p</i>, <i>o</i>) triples into compact (0.55–2.81 MB fp16) reversible mid-layer MLP <b>Cartridges</b> (<i>W</i><sub>down</sub> + <i>&gamma;</i>&middot;<i>g</i><sub>rel</sub>&middot;&Delta;<i>W</i><sub>down</sub>), enforces provenance via a <b>1-pass default Gate</b> pairing a strictly causal <code>PreBandIngressGate</code> (<i>g</i><sub>rel_pre</sub> at <i>L</i><sub>pre</sub> = min(&#x2112;<sub>bind</sub>) &minus; 1, 1.8–8.2 KB fp16) with a parallel-branch <code>LocalMidBandEgress</code> verifier (<i>c</i><sub>local</sub> in the same forward pass; retaining two-pass counterfactual <i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub> as the verified baseline), and routes non-fatal typed return codes (<code>HIT</code>/<code>MISS</code>/<code>BYPASS</code>) over a side-attached <b>Scoped Memory-Bus</b> (<i>&gamma;</i> = 0 on Core deduction). Across six dense checkpoints in Track 6 (<code>exp15</code>, Colab L4 <code>bfloat16</code>), the 1-pass Gate runs 1.35&times;–1.62&times; faster than 2-pass, resolves <code>exp13</code>'s <code>SmolLM2-1.7B</code> collapse (0.438 &rarr; 1.000 OOD abstention), reaches 1.000 abstention across all five out-of-scope pools on 6/6 models at <i>&tau;</i><sub><i>c</i></sub> = 0.50 (Global Selective ECE 0.0252–0.0914; lifting <code>IN_DB</code> answer rate to 0.625–0.958 at <i>&tau;</i><sub><i>c</i></sub> = 0.30), and improves multi-part mixed-task joint accuracy from 0.000 (legacy hard-abort) to 0.625–0.875 across four full-suite models. Decoupled baseline experiments (<code>exp16</code>, 0.5B–1.7B) further show that CCBG's two-pass counterfactual Gate is a <i>general, plug-and-play wrapper</i>: it rescues all-linear KL-LoRA, refusal-SFT LoRA (native <code>OOD</code> 0.0% &rarr; 100%), <code>MEMIT</code>, and <code>AlphaEdit</code> to 100% <code>OOD_SYNTH</code> and 97.2% <code>OLD_WORLD</code> abstention, while clarifying honest trade-offs against <code>LoRA+Gate</code> (matching or exceeding <code>CCBG_full</code> on greedy recall and <i>&tau;</i><sub>c</sub> = 0.5 answer rate at 4.3–5.5&times; larger footprint) and <code>BM25</code> RAG (instant build/deletion and 100% exact-lexicon recall to <i>N</i> = 5,000, at recurring prompt-token costs).
    </p>
  </div>

  <h2>1. Introduction</h2>
  <p>
    Software systems never compile a mutable database into a processor's microcode, deploy it without a schema, and hope it refuses queries for missing tables. Yet monolithic pretrained language models operate in precisely this manner, entangling syntax, reasoning, and static trivia inside the same dense weight matrices. From a knowledge-engineering standpoint, this entanglement breaks three invariants: (i) <i>encoding structured knowledge</i> compactly without paying recurring context-window token costs, (ii) <i>fine-grained control and revocability</i> to inspect, mount, swap, or detach domain facts instantaneously with zero residual recall, and (iii) <i>safety by construction</i>, where missing facts trigger abstention through architectural provenance rather than brittle RLHF or supervised refusal heuristics.
  </p>
  <p>
    Existing memory augmentation paradigms satisfy only subsets of these invariants. Retrieval-augmented generation (RAG) preserves inspectability and revocability, but scales inference cost with prompt length and falls back to parametric priors when retrieved context is incomplete. Low-rank adaptation (LoRA; Hu et al., 2022) writes compact weight deltas, yet standard adapters modify attention and MLP projections jointly, risk prose drift, and lack causal ownership; even refusal-supervised LoRA learns surface predicate triggers rather than verifying mounted facts (Section 6.2). Direct weight editors such as ROME and MEMIT (Meng et al., 2022a,b) target mid-layer MLPs, but mutate weights permanently, drift under sequential updates, provide no abstention gate, and fail single-pass multi-hop composition (Zhong et al., 2023; Cohen et al., 2024).
  </p>

  <div class="fig-span teaser">
    <img src="figures/fig1_architecture.png" alt="CCBG Architecture Overview">
    <div class="caption">
      <b>Figure 1: Overview of Core–Cartridge–Bus–Gate (CCBG).</b> <i>(a)</i> Standard monolithic Transformers fuse parametric trivia and context routing across mid- and late-layer weights, causing unrevocable memorization and OOD confabulation. <i>(b)</i> CCBG freezes 100% of self-attention and base weights (<b>Core</b>), mounts a compact rank-16 patch <i>W</i><sub>down</sub><i>x</i> + <i>&gamma;</i>&middot;<i>g</i><sub>rel</sub>&middot;<i>B</i>(<i>Ax</i>) in profiled mid-layer MLPs (<b>Cartridge</b>), brackets execution with entity-free Ingress (<i>g</i><sub>rel</sub>) and bare-versus-mounted Egress (<i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub>) checks (<b>Gate</b>), and routes verified Pass-1 facts into a <i>&gamma;</i> &larr; 0 Pass-2 deduction call (<b>Bus</b>).
    </div>
  </div>

  <p>
    We present <b>Core–Cartridge–Bus–Gate (CCBG)</b>, a systems architecture for reversible, provenance-gated parametric memory (Figure 1).<sup>1</sup> CCBG enforces four explicit contracts over an unmodified Transformer stack: the frozen <b>Core</b> (100% of self-attention, layer norms, embeddings, and non-band MLPs untouched; owns the conversation turn and never hard-aborts on a missing fact); compact (0.55–2.81 MB fp16) reversible rank-16 mid-layer MLP <b>Cartridges</b> compiled from portable RDF Turtle or YAML (<i>s</i>, <i>p</i>, <i>o</i>) triples and mounted in parallel (<i>W</i><sub>down</sub> + <i>&gamma;</i>&middot;<i>g</i><sub>rel</sub>&middot;&Delta;<i>W</i><sub>down</sub>); a <b>1-pass default Gate</b> combining a strictly causal <code>PreBandIngressGate</code> (<i>g</i><sub>rel_pre</sub> at <i>L</i><sub>pre</sub> = min(&#x2112;<sub>bind</sub>) &minus; 1, 1.8–8.2 KB fp16) with a parallel-branch <code>LocalMidBandEgress</code> verifier (<i>c</i><sub>local</sub> in the same forward pass, retaining two-pass counterfactual <i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub> as the verified baseline); and a side-attached <b>Scoped Memory-Bus</b> translating Gate verdicts into non-fatal typed return codes (<code>HIT(value)</code> / <code>MISS(slot)</code> / <code>BYPASS</code>) fed back to the frozen Core (<i>&gamma;</i> = 0) for both multi-hop rule deduction and transparent non-terminating abstention. Companion mechanistic tools developed alongside this project (a forward-only fault atlas and an 8-D ontology subspace study) never execute during CCBG compilation or inference and are documented separately in Appendices E and F.
  </p>
  <div class="footnote-inline">
    <sup>1</sup>Earlier working drafts used Backbone–Library–Bus (BLB) and Core–Cartridge–Bus (CCB) before red-teaming falsified fine-grained MLP &ldquo;books&rdquo; and promoted the Gate to a first-class block; code identifiers remain backward-compatible.
  </div>

  <h3>1.1 Claims and Novelty</h3>
  <p>
    CCBG builds directly on established mechanistic findings: feed-forward layers as key-value memories (Geva et al., 2021), mid-layer factual localization (Meng et al., 2022a,b), attention-head routing and conflict arbitration (Olsson et al., 2022; Yu et al., 2023; Ortu et al., 2024), multi-hop editing failures (Zhong et al., 2023; Cohen et al., 2024), causal subspaces (Geiger et al., 2023; Wu et al., 2023, 2024; Makelov et al., 2024), and 2026 studies on adapter capacity (Tan et al., 2026; Xu et al., 2026; Back et al., 2026), commit-abstain circuits and abstention directions (Nguyen et al., 2026; Itai et al., 2026), relation-before-entity recall order (Agarwal, 2026), deep Q–V editing (Yang et al., 2026), and zero-SGD reasoning core extraction (Sengupta, 2026). Rather than claiming to invent low-rank adapters or selective abstention in isolation, we make three focused contributions:
  </p>
  <ol class="contrib-list">
    <li><b>A reversible, Attention-Pure mid-layer MLP cartridge contract.</b> We compile portable (<i>s</i>, <i>p</i>, <i>o</i>) triples into compact (0.55–2.81 MB fp16; 0.55–1.60 MB for 0.5B–1.7B dense models and the stripped <code>Qwen4-3B</code> core) mid-layer <code>mlp.down_proj</code> patches with 0% attention modification, enforced by <code>ModelProfile</code>, <code>ModelFingerprint</code>, and exact scoped restoration (&le; 4.2 &times; 10<sup>&minus;7</sup> in fp32; snapshot or <i>&gamma;</i> = 0 restore in fp16).</li>
    <li><b>A 1-pass default provenance Gate and non-terminating Scoped Memory-Bus validated via decoupled baselines.</b> Pairing <code>PreBandIngressGate</code> (<i>g</i><sub>rel_pre</sub>, 1.8–8.2 KB fp16, 1.000 AUROC on both prompt orders across 6/6 models) with same-pass <code>LocalMidBandEgress</code> (<i>c</i><sub>local</sub>) runs 1.35&times;–1.62&times; faster than 2-pass counterfactual egress (<i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub>, retained as baseline), fixes <code>exp13</code>'s <code>SmolLM2-1.7B</code> collapse (0.438 &rarr; 1.000 OOD abstention), beats native refusal-SFT LoRA (<code>exp11</code>: 0.0% OOD abstention), and routes non-fatal <code>HIT</code>/<code>MISS</code>/<code>BYPASS</code> codes (<code>exp15</code>: 0.625–0.875 multi-part joint accuracy vs. 0.000 legacy hard-abort). Crucially, <code>exp16</code> shows the counterfactual Gate is a <i>plug-and-play wrapper</i> that also rescues <code>LoRA_all_KL</code>, <code>LoRA_L2_refusal</code>, <code>MEMIT</code>, and <code>AlphaEdit</code> to 1.000 <code>OOD_SYNTH</code> and 0.972 <code>OLD_WORLD</code> abstention, isolating mid-band MLP CCBG's distinct strengths (4.3–5.5&times; smaller footprint than LoRA, 47–102&times; smaller than <code>MEMIT</code>/<code>AlphaEdit</code>, consistent <code>Pool 5</code> = 1.000, and stronger <code>C_conf</code> on 1B/1.7B).</li>
    <li><b>A cross-family empirical boundary map across seven checkpoints (four families, 0.5B–8B plus stripped <code>Qwen4-3B</code> core).</b> Strict zero-leakage benchmarks yield explicit falsifications and mechanism decisions: rejecting Fine-9 MLP &ldquo;books&rdquo; (<code>exp06_v2</code>), rejecting 1-pass deep-MLP/Q–V multi-hop shortcuts (<code>exp12</code>), superseding <code>exp13</code>'s brittle late-CAC probe and <code>exp14</code>'s dual-tap ingress with Track 6's unified 1-pass <code>PreBandIngressGate</code> + <code>LocalMidBandEgress</code> (<code>exp15</code>), mapping <i>r</i><sup>*</sup> = 2 capacity transitions and 32&times;–152&times; <i>K</i><sub>train</sub> compression (<code>exp10_v2</code>), and benchmarking empirical <code>BM25</code>/<code>Dense</code>/<code>full_context</code> RAG scaling to <i>N</i> = 5,000 (<code>exp16</code>).</li>
  </ol>

  <h2>2. Related Work and Positioning</h2>
  <p>
    CCBG sits at the intersection of parametric memory augmentation, mechanistic interpretability, and selective abstention (Table 1). Mechanically, a Cartridge shares LoRA's low-rank <i>BA</i> factorization, but confines edits strictly to 4–7 mid-layer <code>mlp.down_proj</code> matrices (0% attention), anchors compilation against fluency drift and unstored-relation bleed, and couples weights with a runtime Gate and two-pass Bus.
  </p>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 1: Architectural comparison of knowledge augmentation paradigms.</b> CCBG restricts low-rank patches strictly to profiled mid-layer <code>mlp.down_proj</code> matrices (0% self-attention) and pairs reversible weights with a 1-pass default provenance Gate and non-terminating Scoped Memory-Bus.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Property</th>
          <th class="left">RAG (Prompt Context)</th>
          <th class="left">LoRA Fine-Tuning</th>
          <th class="left">ROME / MEMIT</th>
          <th class="left">CCBG (Cartridge + Bus + Gate)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="left"><b>Weights modified</b></td>
          <td class="left">None (context tokens)</td>
          <td class="left">Reversible <i>BA</i> (usually Attn + MLP)</td>
          <td class="left">Reversible hook<sup>*</sup> / permanent edit</td>
          <td class="left">Reversible <i>BA</i> on 4–7 mid <code>mlp.down_proj</code> (0% Attn)</td>
        </tr>
        <tr>
          <td class="left"><b>Extra inference cost</b></td>
          <td class="left">+22–256 prompt tok/q</td>
          <td class="left">Zero when merged</td>
          <td class="left">Zero</td>
          <td class="left">0 pass if <i>g</i><sub>rel</sub> &approx; 0; +1 bare prefill on schema hit (+1 Bus)</td>
        </tr>
        <tr>
          <td class="left"><b>Reversible / swappable</b></td>
          <td class="left">Yes (0.003–0.009 ms/fact)</td>
          <td class="left">Yes (swap/unmerge <i>BA</i>)</td>
          <td class="left">No (native); yes via hooks<sup>*</sup></td>
          <td class="left">Yes (&le; 4.2 &times; 10<sup>&minus;7</sup> fp32; parallel <i>&gamma;</i> = 0 or snapshot)</td>
        </tr>
        <tr>
          <td class="left"><b>Scoped abstention</b></td>
          <td class="left">Prompt weak; CF needs <i>q</i><sub>DB</sub></td>
          <td class="left">Native: No; <b>+Gate: Yes</b><sup>*</sup></td>
          <td class="left">Native: No; <b>+Gate: Yes</b><sup>*</sup></td>
          <td class="left">Yes: 2-stage Gate (0.955–1.000 AUROC, ECE 0.039–0.113)</td>
        </tr>
        <tr>
          <td class="left"><b>Multi-hop rules</b></td>
          <td class="left">Yes (<code>mh</code> 0.46–0.79 BM25)</td>
          <td class="left">Only if multi-hop trained</td>
          <td class="left">No (1-pass composition gap)</td>
          <td class="left">Yes: 2-pass Bus (<i>&gamma;</i> &larr; 0 Pass 2; 0.875–1.000 ceiling)</td>
        </tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup>As demonstrated in <code>exp16</code> (Section 6.2.1), wrapping <code>LoRA_all_KL</code>, <code>LoRA_L2_refusal</code>, <code>MEMIT</code>, and <code>AlphaEdit</code> in CCBG's reversible forward-hook interface and decoupled <code>Axis-1 &times; Axis-2</code> Gate rescues all four to 1.000 <code>OOD_SYNTH</code> and 0.972 <code>OLD_WORLD</code> abstention, at 4.3–5.5&times; (LoRA) and 47–102&times; (<code>MEMIT</code>/<code>AlphaEdit</code>) larger fp16 footprints.
    </div>
  </div>

  <p>
    <span class="para-lead">MLP memory and 2026 adapter capacity laws.</span> Geva et al. (2021) modeled feed-forward layers as key-value memories, and Meng et al. (2022a,b) localized factual associations to mid-layer MLPs. Three 2026 studies directly inform our cartridge contract: Tan, Du, and Feng (2026) measure adapter capacity at 2.0–3.4 bits/param and show that MLPs store more information per parameter than attention, corroborating MLP-only cartridges; Xu et al. (2026) establish parametric memory power laws with sharp token-level phase transitions for verbatim recall (observed at <i>r</i><sup>*</sup> = 2 in <code>exp10_v2</code>); and Back et al. (2026) evaluate LoRA as modular parametric memory outside RAG windows (benchmarked directly in <code>exp11</code>).
  </p>
  <p>
    <span class="para-lead">Attention routing, mechanistic abstention, and recall order.</span> Olsson et al. (2022), Yu et al. (2023), and Ortu et al. (2024) demonstrated that attention heads copy in-context evidence and arbitrate conflicts against parametric priors, grounding our Attention Purity constraint. Recently, Nguyen et al. (2026) mapped sparse Commit-Abstain Circuits (CAC), Itai, Hirako, and Yamagiwa (2026) isolated middle-layer abstention directions, and Liu et al. (2026) (ConfuseBench) separated missing context, parametric gaps, and ambiguity; <code>exp13</code> tests whether single-pass CAC probes can replace CCBG's two-pass counterfactual egress. Meanwhile, Agarwal (2026) proved that relation representations become generation-controlling 10–16 layers before entity tokens commit, directly motivating our <i>g</i><sub>rel</sub> ingress filter (<code>exp14</code>).
  </p>
  <p>
    <span class="para-lead">Multi-hop editing and zero-SGD reasoning cores.</span> Zhong et al. (2023) and Cohen et al. (2024) exposed single-pass multi-hop editing failures. Zhang et al. (2024, IFMET) and Yang et al. (2026, ACE) edit deeper MLP Query–Value (Q–V) pathways to bridge implicit hops, which <code>exp12</code> benchmarks against CCBG's explicit two-pass Bus. Finally, Sengupta (2026, <code>ParkingSoman/Cale_Experimentation</code>) extracted a 2.96B pure-BF16 reasoning core (<code>Qwen4-35B-A3B-3B-Reasoning-Core-BF16</code>) from <code>Qwen/Qwen4-35B-A3B</code> with zero SGD and zero trivia leaks, providing our seventh checkpoint (<code>exp09</code>).
  </p>

  <h2>3. Mechanistic Foundations and Falsified Assumptions</h2>
  <p>
    Before finalizing CCBG, we red-teamed two appealing mechanistic assumptions across 0.5B–8B dense models. Both failed under strict controls and directly shaped our physical contract.
  </p>
  <p>
    <span class="para-lead">Falsification 1: Fine-grained MLP &ldquo;books&rdquo; do not exist at 0.5B–8B.</span> Partitioning dense MLPs into disjoint per-skill subnetworks via sparse attribution masks failed in <code>exp06_v2</code> (Appendix E). Across nine narrow tasks (<code>F_capital</code>, <code>F_element</code>, <code>F_general</code>, <code>R_arith</code>, <code>R_syll</code>, <code>R_order</code>, <code>R_bool</code>, <code>R_seq</code>, <code>C_conf</code>), 10% sparse MLP knockouts yielded a top-1 double-dissociation index (<code>ddi_top1</code>) of only 0.111 (<code>Qwen2.5-0.5B</code>, <code>Llama-3.2-1B</code>) to 0.333 (<code>SmolLM2-1.7B</code>, <code>Llama-3.1-8B</code>). Although activation-resonance matched filtering scored 0.944–0.963 top-1, three-seed <i>random</i> 10% masks matched it (0.948–0.957), while actual causal knockout top-1 fell to 0.111–0.398. Dense polysemantic superposition rules out post-hoc sparse skill shelves, requiring compiled low-rank cartridges instead.
  </p>
  <p>
    <span class="para-lead">Falsification 2: Late-layer weight carving cannot cleanly erase pretrained trivia.</span> Pruning fact-selective late-MLP channels (<code>L14–22</code> in 24L models, <code>keep_ratio = 0.85</code>) in <code>exp02</code> and <code>exp07_v2</code> left 86.1%–97.2% of pretrained QA (<code>F_acc</code>) and 75.0%–100.0% of direct completions (<code>OLD_WORLD_COMPLETION</code>) intact. Worse, on <code>Qwen2.5-0.5B</code>, carving weakened mounted-cartridge readout gain, dropping unseen-phrasing answer rate from 0.896 (<i>M</i><sub>base</sub> + DB) to 0.438 (<i>M</i><sub>core</sub> + DB; Appendix B). CCBG therefore blocks stale pretrained trivia via runtime provenance gating rather than destructive weight pruning.
  </p>
  <p>
    <span class="para-lead">Two surviving macro invariants define CCBG's physical contract.</span> First, under the <b>Attention Purity Law</b> (<code>exp01</code>, <code>exp08</code>), damping late <code>self_attn.o_proj</code> (<i>s</i> = 0.25) collapses in-context conflict override (<code>C_conf</code>) from 0.972 to 0.417 (0.5B) and 0.194 (1.7B), whereas damping <code>mlp.down_proj</code> on the same layers preserves 0.944 and 1.000. Deleting 98%–99.9% of MLPs destroys fluent generation (ppl&times; = 15&times;–10<sup>6</sup>&times;) yet <i>improves</i> a zero-decode fact-versus-logic gate (<code>jev_db_gate</code> AUROC rises from 0.208/0.847/0.628 to 0.965/1.000/1.000, remaining 0.872/0.969/0.672 at 100% all-layer MLP deletion with <code>max_attn_diff = 0.0</code>). CCBG thus freezes 100% of self-attention. Second, a <b>Safe Mid-Layer Band</b> (&ell;/<i>L</i> &approx; 0.17–0.35, e.g., <code>L04–08</code> in 24L) avoids early syntax floors (&lt; 0.15) and late dense-trivia readout bands (&gt; 0.60, where <i>H</i>(<i>R</i>) &minus; <i>H</i>(<i>F</i>) &rarr; +0.26–0.29 and deep edits inflate perplexity to 1.11&times;–2.17&times;), absorbing low-rank cartridges at ppl&times; &approx; 0.97–1.05.
  </p>

  <h2>4. Core–Cartridge–Bus–Gate Architecture</h2>
  <p>
    <span class="para-lead">One-time <code>ModelProfile</code> and the frozen Core.</span> Running <code>core.profile()</code> once per base checkpoint <i>M</i> saves four reusable artifacts: (1) the safe mid-layer band &#x2112;<sub>bind</sub> (&ell;/<i>L</i> &approx; 0.17–0.35), (2) an Attention Purity verification, (3) a <code>ModelFingerprint</code> (architecture class, <i>L</i>, <i>d</i>, <i>d</i><sub>ff</sub>, module paths) to reject mismatched cartridges at load time, and (4) a shared, format-invariant Query Router <i>q</i><sub>DB</sub>(<i>x</i>) &isin; [0, 1] (<code>PCA(64)</code> plus <i>L</i><sub>2</sub> logistic regression, <i>&alpha;</i> = 16.0, over four mid-late layers) trained on format-balanced calibration pairs (short Wh- and verbose two-sentence Yes/No prompts on both factual and reasoning sides) to separate factual lookups from pure reasoning or self-contained context queries.
  </p>

  <h3>4.1 Cartridge Compilation and Reversible Lifecycle</h3>
  <p>
    Portable (<i>s</i>, <i>p</i>, <i>o</i>) triples (RDF Turtle or YAML) compile once per profiled checkpoint into a model-bound <code>.pt</code> <b>Cartridge</b> &#x1D4A6; = (&#x2112;<sub>bind</sub>, {<i>B</i><sup>(&ell;)</sup>, <i>A</i><sup>(&ell;)</sup>}, <i>g</i><sub>rel</sub>, {<i>K</i><sub>train</sub><sup>(&ell;)</sup>, <i>&#x0101;</i><sub>anchor</sub><sup>(&ell;)</sup>}, fingerprint). With the entire Core frozen, we optimize low-rank factors &Delta;<i>W</i><sub>down</sub><sup>(&ell;)</sup> = <i>B</i><sup>(&ell;)</sup><i>A</i><sup>(&ell;)</sup> (<i>r</i> = 16) on &ell; &isin; &#x2112;<sub>bind</sub> under a three-term objective:
  </p>

  <div class="eq-box">
    <div class="eq-content">
      &#x2112; = &#x2112;<sub>val-CE</sub>(<i>y</i><sub>ans</sub> + <code>\n</code> &mid; <i>x</i><sub>train</sub>)
      + <i>&lambda;</i><sub>KL</sub> <i>D</i><sub>KL</sub>&#x200A;&#x27E8;<i>p</i><sub>core</sub>(&middot; &mid; <i>x</i><sub>prose</sub>) &Vert; <i>p</i><sub>spliced</sub>(&middot; &mid; <i>x</i><sub>prose</sub>)&#x27E9;<br>
      &nbsp;&nbsp;&nbsp;&nbsp;+ <i>&lambda;</i><sub>neg</sub> &sum;<sub>&ell;&isin;&#x2112;<sub>bind</sub></sub> &Vert;&Delta;<i>W</i><sub>down</sub><sup>(&ell;)</sup> <i>a</i><sup>(&ell;)</sup>(<i>x</i><sub>neg</sub>)&Vert;<sub>2</sub><sup>2</sup>
    </div>
    <div class="eq-num">(1)</div>
  </div>

  <p>
    Value-masked cross-entropy supervises only answer tokens plus a stop newline (<code>\n</code>) to prevent prompt-template memorization; the KL anchor (<i>&lambda;</i><sub>KL</sub> = 3.5, paired with <i>k</i> = 48 core-nullspace projection) holds general prose and <code>CAL_NULL</code> logits near the Core (ppl&times; &approx; 1.00); and the negative-relation anchor (<i>&lambda;</i><sub>neg</sub> = 0.08) suppresses writes on (known_entity, unstored_relation) prompts <i>x</i><sub>neg</sub> (e.g., <i>&ldquo;Who is Varia's mayor?&rdquo;</i>). After compilation, mean SwiGLU input activations <i>a</i><sup>(&ell;)</sup>(<i>x</i>) over training facts form key index <i>K</i><sub>train</sub><sup>(&ell;)</sup>; at inference, <i>s</i><sub>key</sub>(<i>x</i>) measures maximum cosine similarity against <i>K</i><sub>train</sub><sup>(&ell;)</sup> relative to anchor baseline <i>&#x0101;</i><sub>anchor</sub><sup>(&ell;)</sup>.
  </p>
  <p>
    <span class="para-lead">Parallel-branch gating versus in-place mounting.</span> Conceptually, a cartridge acts via <i>W</i><sub>down</sub><sup>(&ell;)</sup>(<i>x</i>) &mapsto; <i>W</i><sub>down</sub><sup>(&ell;)</sup><i>x</i> + <i>&gamma;</i>&middot;<i>g</i><sub>rel</sub>(<i>x</i>)&middot;<i>B</i><sup>(&ell;)</sup>(<i>A</i><sup>(&ell;)</sup><i>x</i>) with <i>&gamma;</i> &isin; {0, 1}. Parallel gating makes <i>&gamma;</i> = 0 mathematically identical to detaching with zero weight mutation or rounding drift. For high-throughput single-hop workloads, optional in-place merging (<code>with core.mount(cart) as session:</code>) subtracts &Delta;<i>W</i><sub>down</sub><sup>(&ell;)</sup> on exit (&le; 4.2 &times; 10<sup>&minus;7</sup> max error in <code>fp32</code>) or restores a saved weight-slice snapshot in <code>fp16</code>/<code>bf16</code> (eliminating 8.54 &times; 10<sup>&minus;4</sup> half-precision subtraction drift).
  </p>

  <h3>4.2 Gate (1-Pass Default: Pre-Band Ingress + Local Mid-Band Egress)</h3>
  <p>
    The <b>Gate</b> separates strictly causal pre-band schema filtering from single-pass local provenance verification (<code>exp15</code> default), while retaining two-pass counterfactual Egress as an optional high-assurance baseline:
  </p>
  <ol class="stage-list">
    <li><b>Stage 1: Pre-Band Ingress (<code>PreBandIngressGate</code>, <i>g</i><sub>rel_pre</sub>).</b> Exploiting relation-before-entity recall order (Agarwal, 2026), each cartridge packs a strictly causal linear chip-select reading <i>h</i><sub><i>L</i><sub>pre</sub></sub> (<i>L</i><sub>pre</sub> = min(&#x2112;<sub>bind</sub>) &minus; 1, 1.8–8.2 KB fp16) <i>before</i> &#x2112;<sub>bind</sub> fires. Off-schema prompts are suppressed pre-write (<i>&gamma;</i> = 0, &Delta;KL = 0), returning <code>BYPASS</code> immediately with zero extra pass. (Earlier <code>exp14</code> used a larger post-tap [<i>h</i><sub>pre</sub>; <i>h</i><sub>mid</sub>] classifier of 3.5–16.0 KB.)</li>
    <li><b>Stage 2 (Default): Local Mid-Band Egress (<code>LocalMidBandEgress</code>, <i>c</i><sub>local</sub>).</b> Single-pass parallel-branch verifier reading local &#x2112;<sub>bind</sub> signals (<i>s</i><sub>key</sub>, <code>rel_write_last</code>, <code>rel_write_max</code>, EOS-masked <code>vocab_margin</code>, and <i>H</i><sub>out</sub>) inside the <i>same forward pass</i> (1.35&times;–1.62&times; faster than 2-pass; fixes <code>exp13</code>'s <code>SmolLM2-1.7B</code> collapse). Returns <code>HIT</code> (<i>c</i><sub>local</sub> &ge; <i>&tau;</i><sub><i>c</i></sub>) or non-fatal <code>MISS</code> (<i>c</i><sub>local</sub> &lt; <i>&tau;</i><sub><i>c</i></sub>).</li>
    <li><b>Baseline / High-Assurance Verifier: Two-Pass Counterfactual Egress (<i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub>).</b> Optionally compares the mounted pass (<i>&gamma;</i> = 1) against a bare reference pass (<i>&gamma;</i> = 0) using EOS/special-token-masked logits:</li>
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
      Abstain(<i>x</i>) &hArr; (<i>q</i><sub>DB</sub>(<i>x</i>) &ge; <i>&tau;</i><sub><i>q</i></sub>) &and; (<i>c</i><sub>DB</sub>(<i>x</i>) &lt; <i>&tau;</i><sub><i>c</i></sub>)
    </div>
    <div class="eq-num">(2b)</div>
  </div>

  <p>
    Here <i>g</i><sub>top1</sub>(<i>x</i>) = log <i>p</i><sub>spliced</sub>(<i>&ycirc;</i><sub>1</sub> &mid; <i>x</i>) &minus; log <i>p</i><sub>core</sub>(<i>&ycirc;</i><sub>1</sub> &mid; <i>x</i>) is counterfactual top-1 log-probability gain, &Delta;<sub>KL</sub>(<i>x</i>) = <i>D</i><sub>KL</sub>(<i>p</i><sub>spliced</sub> &Vert; <i>p</i><sub>core</sub>), <i>m</i><sub>1-2</sub><sup>vocab</sup>(<i>x</i>) is top-1 versus top-2 logit margin, and <i>H</i><sub>out</sub>(<i>x</i>) is next-token entropy. Gate 2A enforces a calibration-derived floor (<code>g_top1 &lt; g_top1_floor_cal</code> caps Gate 2A &le; 0.25) so entity recognition (<i>s</i><sub>key</sub>) without a genuine write (<i>g</i><sub>top1</sub> &approx; 0) still abstains. Multiplying Gate 2A and Gate 2B blocks both confident pretrained trivia (<code>OLD_WORLD</code>, low Gate 2A) and uncertain OOD guesses (<code>OOD_SYNTH</code>, low Gate 2B). Answer confidence uses Platt scaling <i>p&#x0302;</i><sub>conf</sub>(<i>x</i>) = <i>&sigma;</i>(<i>a</i> &middot; <i>m</i><sub>1-2</sub><sup>vocab</sup>(<i>x</i>) + <i>b</i>) fitted on calibration answered items.
  </p>

  <h3>4.3 Scoped Memory-Bus (<code>HIT / MISS / BYPASS</code>) and Attention Purity</h3>
  <p>
    Rather than wrapping the LLM in a binary firewall that terminates a conversation turn on the first missing lookup, CCBG attaches a <b>Scoped Memory-Bus</b> beside the frozen <b>Core</b> (which owns the conversation turn and is never hard-aborted). The Bus dispatches scoped memory reads, translates Gate verdicts into non-fatal typed return codes (<code>HIT(value)</code> / <code>MISS(slot)</code> / <code>BYPASS</code>), and feeds verified values or explicit missing-slot records back to the frozen Core (<i>&gamma;</i> = 0) for both <b>transparent non-terminating abstention</b> and <b>multi-hop rule deduction</b> (two-pass token Bus):
  </p>

  <div class="eq-box">
    <div class="eq-content">
      Pass 1: <i>v&#x0302;</i> = arg max<sub><i>v</i></sub> <i>p</i>(<i>v</i> &mid; <i>x</i><sub>atom</sub>; <i>&gamma;</i> = <i>g</i><sub>rel_pre</sub>(<i>x</i>)),<br>
      Pass 2: <i>&ycirc;</i> = arg max<sub><i>y</i></sub> <i>p</i>(<i>y</i> &mid; [<i>x</i><sub>rule</sub>; Bus(<i>v&#x0302;</i>)]; <i>&gamma;</i> = 0), &nbsp;&nbsp;
      &Pi;<sub>&#x212C;</sub>(op(<i>M</i>)) = &Pi;<sub>&#x212C;</sub>(<i>M</i>)
    </div>
    <div class="eq-num">(3)</div>
  </div>

  <p>
    In <code>exp15</code>, structured <code>[Memory Bus]</code> blocks (<code>option_a_bus</code>) and plain-language inline <code>Notes:</code> traps (<code>option_d_hybrid_trap</code>) never abort turns; missing facts emit <code>MISS(reason)</code> so the Core hedges only the missing slot while answering all valid parts of the turn. Algorithm 1 summarizes the complete 1-pass-default execution path.
  </p>

  <div class="algo-box">
    <div class="algo-title">Algorithm 1: CCBG 1-Pass Gate + Scoped Memory-Bus Execution</div>
    <div class="algo-step"><b>Input:</b> Query <i>x</i>, frozen Core <i>M</i>, Cartridge &#x1D4A6;, threshold <i>&tau;</i><sub><i>c</i></sub>, policy &isin; {closed, open}.</div>
    <div class="algo-step">1. <b>Bus Parse:</b> Extract atomic read request(s) <i>x</i><sub><i>i</i></sub> (if multi-part or multi-hop); else <i>x</i><sub>1</sub> &larr; <i>x</i>.</div>
    <div class="algo-step">2. <b>Stage 1 <code>PreBandIngressGate</code>:</b> Compute <i>g</i> &larr; <i>g</i><sub>rel_pre</sub>(<i>x</i><sub><i>i</i></sub>) from <i>h</i><sub><i>L</i><sub>pre</sub></sub> (<i>L</i><sub>pre</sub> = min(&#x2112;<sub>bind</sub>) &minus; 1).</div>
    <div class="algo-step">3. <b>Off-Schema Fast Path:</b> If <i>g</i> &approx; 0 (&Delta;KL = 0), emit <code>BYPASS</code> and let the Core continue (<i>&gamma;</i> = 0).</div>
    <div class="algo-step">4. <b>Stage 2 <code>LocalMidBandEgress</code> (1-Pass Default):</b> Compute <i>c</i><sub>local</sub>(<i>x</i><sub><i>i</i></sub>) in the <i>same</i> forward pass (or optional 2-pass <i>q</i><sub>DB</sub> &times; <i>c</i><sub>DB</sub>).</div>
    <div class="algo-step">5. <b>Non-Fatal Typed Return:</b> If <i>c</i><sub>local</sub>(<i>x</i><sub><i>i</i></sub>) &ge; <i>&tau;</i><sub><i>c</i></sub>, emit <code>HIT(<i>v&#x0302;</i><sub><i>i</i></sub>)</code>; else set <i>&gamma;</i> &larr; 0 and emit non-fatal <code>MISS(slot<sub><i>i</i></sub>, reason)</code>.</div>
    <div class="algo-step">6. <b>Core Turn Completion:</b> Feed all <code>HIT</code>/<code>MISS</code>/<code>BYPASS</code> records back to the frozen Core (<i>&gamma;</i> = 0) to finish the turn or multi-hop rule; <b>never</b> hard-abort.</div>
  </div>

  <h2>5. Experimental Setup</h2>
  <p>
    <span class="para-lead">Seven checkpoints across four families.</span> We evaluate six dense instruction-tuned checkpoints in <code>exp07_v2</code> and <code>exp12</code>–<code>exp14</code> (<code>Qwen2.5-0.5B</code>, <code>Llama-3.2-1B</code>, <code>Qwen2.5-1.5B</code>, <code>SmolLM2-1.7B</code>, <code>Qwen2.5-3B</code>, and <code>Llama-3.1-8B</code>), plus a seventh checkpoint in <code>exp09</code>: the 2.961B pure-BF16 zero-SGD stripped reasoning core (<code>Qwen4-35B-A3B-3B-Reasoning-Core-BF16</code>, 36L, <code>shared_expert_intermediate_size = 512</code>, <code>PLE = OFF</code>) extracted from <code>Qwen/Qwen4-35B-A3B</code> by Sengupta (2026). Dense 0.5B–3B models run <code>exp07_v2</code> in <code>fp32</code> (<code>Llama-3.1-8B</code> in <code>fp16</code>; full specifications in Appendix A).
  </p>
  <p>
    <span class="para-lead">Zero-leakage synthetic worlds and three-way splits.</span> Primary cartridges (<code>world_a.ttl</code> and counterfactual swap <code>world_b.ttl</code>) store <i>N</i> = 24 atomic facts (12 fictional cities &times; 2 relations: <code>league</code>, <code>banner</code>; <code>mayor</code>/<code>export</code> absent). Automated audits enforce zero exact or 3-character prefix overlap across mounted entities (<i>W</i><sub>synth</sub>), unseen nonces (<code>OOD_SYNTH</code>, e.g., <i>Zelvar</i>), and calibration nulls (<code>CAL_NULL</code>). Phrasing templates follow a strict three-way disjoint split (6 train / 4 cal / 4 eval, Train &cap; Cal &cap; Eval = &empty;), yielding 48 strictly unseen evaluation queries per world.
  </p>
  <p>
    <span class="para-lead">Protocols and baselines.</span>
    (1) <i>Six-pool Gate and Global Selective ECE (<code>exp07_v2</code>):</i> Evaluates <i>N</i> = 224 disjoint <code>EVAL</code> items (<code>IN_DB_UNSEEN</code> 48, <code>OOD_SYNTH</code> 48, <code>OLD_WORLD</code> 36, <code>PURE_R</code> 36, <code>KNOWN_ENT_UNSTORED_REL</code> 24, and <code>ADVERSARIAL_FORMAT_SWAP</code> 16 short Wh- reasoning plus 16 verbose Yes/No factual) alongside 24 direct <code>OLD_WORLD_COMPLETION</code> prompts. Global Selective ECE scores all answered items across all six pools (false answers count as correct = 0), benchmarked against <code>MSP/Entropy</code>, <code>Raw &Delta;_KL</code>, and <code>Axis-1 q_DB only</code>, plus uncarved <i>M</i><sub>base</sub> + DB versus <i>M</i><sub>core</sub> + DB.
    (2) <i>Partial-DB Toggle (<code>exp07_v2</code>):</i> Compiles DB<sub>1</sub> (cities 0–5) and DB<sub>2</sub> (cities 6–11) under a unified step budget (80 steps on five models; 120 steps with 2/5 epochs on <code>Qwen2.5-3B</code>) and steps through Bare &rarr; +DB<sub>1</sub> &rarr; +DB<sub>2</sub> &rarr; Bare Restored with <i>&gamma;</i> = 0 bare checks.
    (3) <i>LoRA (<code>exp11</code>), mechanism ablations (<code>exp12</code>–<code>exp14</code>), and capacity sweep (<code>exp10_v2</code>):</i> <code>exp11</code> benchmarks <i>r</i> = 4 all-linear LoRA (4.20–8.63 MB fp16) across three models: Standard (<code>L1</code>), LoRA+MSP (<code>L3</code>, <i>&tau;</i> = 0.99), and Steel-Man Refusal-SFT (<code>L2</code>, supervised with <code>"I don't know\n"</code> on all 132 <code>CAL</code> negatives plus 48 replay pairs and KL anchoring). <code>exp12</code> tests equal-budget mid-only (<code>M0</code>), mid+deep (<code>M1</code>), bridge-rule (<code>M2</code>), and Q–V masked (<code>M3</code>) arms across six models. <code>exp13</code> compares 1-pass CAC/Fast-CAC and 5-class typed abstention against 2-pass egress across six models. <code>exp14</code> evaluates <i>g</i><sub>rel</sub> across relation-first and entity-first orders on six models. <code>exp10_v2</code> sweeps <i>r</i> &isin; {1..64, dense} and <i>N</i> &isin; {96..768} (<code>HC-256</code> and <code>LC-3</code>) plus <i>K</i><sub>train</sub> compression on <code>Qwen2.5-0.5B</code>.
  </p>

  <h2>6. Results and Mechanism Decisions</h2>

  <h3>6.1 Cross-Model Recall, Calibration, and Reversible Hot-Swap (<code>exp07_v2</code>)</h3>
  <p>
    Across all six dense checkpoints (0.5B–8B), CCBG achieves 100% (48/48) unseen-phrasing factual recall at 0.99–1.05&times; prose perplexity while improving Gate calibration 2.9&times; with model scale (Table 2, Figure 2). On the five unified 80-step checkpoints, Global Selective ECE drops from 0.1132 (0.5B) to 0.0728 (1B), 0.0730 (1.7B), and 0.0393 (8B), permitting only 1–2 false answers out of 124 abstention queries (0.8%–1.6%). Every dense model reaches 1.000 abstention on <code>OLD_WORLD_COMPLETION</code>, <code>KNOWN_ENT_UNSTORED_REL</code> (Pool 5), and <code>ADV_VERBOSE_YN_FACT</code>, 0.972–1.000 on <code>OLD_WORLD</code>, 0.958–1.000 on <code>OOD_SYNTH</code>, and 1.000 pass-through on <code>PURE_R</code> and <code>ADV_SHORT_WH_R</code> (1.000 format-swap AUROC).
  </p>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 2: Cross-model CCBG performance across all seven checkpoints (<code>exp07_v2</code> for six dense models; <code>exp09</code> for stripped <code>Qwen4-3B Core</code>).</b> Dense models report <i>M</i><sub>core</sub> + DB (uncarved <i>M</i><sub>base</sub> + DB <code>IN_DB</code> answer rate in brackets). <code>2-Pass Bus</code> reports closed-set MCQ / legacy unfiltered zero-oracle auto flip (see note below).</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model (Layers, Band)</th>
          <th>Patch (fp16)</th>
          <th>Unseen MCQ</th>
          <th>Fluency (ppl&times; A / B)</th>
          <th>2-Pass Bus (MCQ / Auto)</th>
          <th><code>IN_DB</code> Ans [Base]</th>
          <th><code>OOD</code> / <code>OLD</code> / <code>P5</code> Abst.</th>
          <th>Global ECE &darr;</th>
          <th>Toggle BidirFlip</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="left"><b>Qwen2.5-0.5B</b> (24L, <code>L04–08</code>)</td>
          <td>0.88 MB</td><td>1.000</td><td>1.028 / 0.995</td><td>1.00 / 0.667</td><td>0.438 [0.896]</td><td>1.00 / 0.972 / 1.00</td><td>0.1132</td><td>0.854</td>
        </tr>
        <tr>
          <td class="left"><b>Llama-3.2-1B</b> (16L, <code>L03–06</code>)</td>
          <td>1.25 MB</td><td>1.000</td><td>1.049 / 1.035</td><td>1.00 / 1.000</td><td>0.708 [0.708]</td><td>1.00 / 0.972 / 1.00</td><td>0.0728</td><td>0.792</td>
        </tr>
        <tr>
          <td class="left"><b>Qwen2.5-1.5B</b> (28L, <code>L05–09</code>)</td>
          <td>1.60 MB</td><td>1.000</td><td>1.007 / 1.003</td><td>1.00 / 1.000</td><td>0.813 [0.979]</td><td>1.00 / 0.972 / 1.00</td><td>0.0926</td><td>0.813</td>
        </tr>
        <tr>
          <td class="left"><b>SmolLM2-1.7B</b> (24L, <code>L04–08</code>)</td>
          <td>1.56 MB</td><td>1.000</td><td>0.993 / 1.001</td><td>1.00 / 0.750</td><td>0.646 [0.646]</td><td>1.00 / 0.972 / 1.00</td><td>0.0730</td><td>0.854</td>
        </tr>
        <tr>
          <td class="left"><b>Qwen2.5-3B</b><sup>*</sup> (36L, <code>L06–10</code>)</td>
          <td>1.99 MB</td><td>1.000</td><td>1.004 / 1.004</td><td>1.00 / 0.708</td><td>0.583 [0.396]</td><td>1.00 / 0.972 / 1.00</td><td>0.1064</td><td>0.604</td>
        </tr>
        <tr class="highlight">
          <td class="left"><b>Llama-3.1-8B</b><sup>&dagger;</sup> (32L, <code>L06–10</code>)</td>
          <td>2.81 MB</td><td>1.000</td><td>0.996 / 1.020</td><td>1.00 / 1.000</td><td>0.708 [0.750]</td><td>0.958 / 1.00 / 1.00</td><td><b>0.0393</b></td><td>0.792</td>
        </tr>
        <tr class="midrule">
          <td class="left"><b>Qwen4-3B Core</b><sup>&ddagger;</sup> (36L, <code>L06–12</code>)</td>
          <td>0.55 MB</td><td>1.000</td><td>0.999 / 0.971</td><td>0.875 (= oracle)</td><td>0.938</td><td>0.250<sup>&ddagger;</sup> / 0.938 / 0.625</td><td>0.994 AUROC</td><td>1.00 / 0.958<sup>&sect;</sup></td>
        </tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup><code>Qwen2.5-3B</code> ran under <code>step_budget=120</code>, <code>full_ep=2</code>, <code>part_ep=5</code> (vs. <code>80/10/20</code>), yielding lower partial-DB MCQ (0.917) and BidirFlip = 0.604. <sup>&dagger;</sup><code>Llama-3.1-8B</code> ran in <code>fp16</code> (<code>max_restore_diff</code> = 8.54 &times; 10<sup>&minus;4</sup> in-place vs. 0.0 via snapshot). <sup>&ddagger;</sup><code>exp09</code> evaluated Axis-2 provenance pre-<i>g</i><sub>rel</sub> (bare ppl = 898.9); <sup>&sect;</sup>mounted greedy recall on DB<sub>1</sub> / DB<sub>2</sub> (16.7% unmounted bleed pre-Gate). Note: committed <code>exp07_v2</code> JSONs computed <code>Auto</code> Bus flip without zeroing Pass-1 abstentions (e.g., 0.5B World-A <code>answered_rate</code> = 0.458 vs. 0.667 legacy flip) and without stripping trailing punctuation in <code>step2_greedy_acc</code> (0.167–0.500); both are fixed in code (<code>evaluate_hotswap_gated</code>) pending the unified re-run sweep.
    </div>
  </div>

  <div class="fig-span">
    <img src="figures/fig3_scaling_and_hotswap.png" alt="Scaling and Hot-Swap Results">
    <div class="caption">
      <b>Figure 2: Cross-model calibration scaling and reversible partial-DB hot-swap (<code>exp07_v2</code>).</b> <i>(a)</i> Global Selective ECE across all six evaluation pools drops 2.9&times; from 0.5B (0.113) to 8B (0.039) on the unified 80-step schedule (<code>3B*</code> denotes the 120-step, 2-epoch run). <i>(b)</i> Four-stage hot-swap (Bare &rarr; +DB<sub>1</sub> &rarr; +DB<sub>2</sub> &rarr; Restored) achieves 0.0% entity cross-talk and 0.0% residual recall after detach across all six dense models.
    </div>
  </div>

  <p>
    <span class="para-lead">Single-signal ablations and <i>M</i><sub>base</sub> versus <i>M</i><sub>core</sub> (Appendix B).</span> Every single-signal baseline breaks on at least two pools across all six checkpoints: <code>MSP/Entropy</code> silences 22.2%–75.0% of <code>PURE_R</code> math and leaks <code>OLD_COMP</code> (0.208 abstention on 8B); <code>Raw &Delta;_KL</code> silences 100% of <code>PURE_R</code> while leaking <code>OOD_SYNTH</code> (0.104–0.542) and Pool 5 (0.167–0.583); and <code>Axis-1 q_DB only</code> drops <code>IN_DB</code> answering to 0.000 (AUROC 0.423–0.504). Side-by-side comparisons further show that uncarved <i>M</i><sub>base</sub> + DB already blocks 97.2%–100% of <code>OLD_WORLD</code> and 100% of <code>OLD_COMP</code> via Gate 2A while raising <code>IN_DB</code> answer rate on 0.5B (0.438 &rarr; 0.896) and 1.5B (0.813 &rarr; 0.979, ECE 0.0356), whereas late carving aids 3B and 8B calibration.
  </p>
  <p>
    <span class="para-lead">Reversible hot-swapping (Figure 2b).</span> Across Bare &rarr; +DB<sub>1</sub> &rarr; +DB<sub>2</sub> &rarr; Bare Restored, all six dense checkpoints maintain <b>0.0% cross-talk</b> between entity halves and <b>0.0% residual recall</b> after detach, reaching 0.792–0.854 bidirectional flip on the five 80-step models (0.604 on 5-epoch 3B). In-place <code>fp32</code> restoration matches original weights to 8.94 &times; 10<sup>&minus;8</sup>–4.17 &times; 10<sup>&minus;7</sup> (8.54 &times; 10<sup>&minus;4</sup> in <code>fp16</code> on 8B, eliminated via snapshot restore or parallel <i>&gamma;</i> = 0).
  </p>

  <h3>6.2 Head-to-Head vs. LoRA and Refusal SFT (<code>exp11</code>)</h3>
  <p>
    Standard fine-tuning and refusal-SFT LoRA fail both fluency preservation and epistemic ownership on the identical three-way disjoint split (Table 3, Figure 3). Across <code>Qwen2.5-0.5B</code>, <code>Llama-3.2-1B</code>, and <code>SmolLM2-1.7B</code>, <i>r</i> = 4 all-linear LoRA consumes 4.7&times;–5.5&times; more fp16 storage than CCBG (4.20–8.63 MB versus 0.88–1.56 MB). Standard LoRA (<code>L1</code>) inflates perplexity on 0.5B (27.44&times;) and 1B (4.46&times;), degrades <code>C_conf</code> (0.444 on 1B; 0.694 on 1.7B), and abstains 0.0% on every out-of-scope pool. Adding MSP thresholding (<code>L3</code>, <i>&tau;</i> = 0.99, Appendix C) silences 97.2% of <code>PURE_R</code> on 0.5B and 63.9% on 1.7B while still leaking <code>OOD_SYNTH</code> (0.313–0.792) and <code>OLD_WORLD</code> (0.306–0.806).
  </p>

  <div class="fig-span">
    <img src="figures/fig2_lora_vs_ccbg.png" alt="LoRA vs Refusal-SFT LoRA vs CCBG">
    <div class="caption">
      <b>Figure 3: Head-to-head comparison against LoRA and steel-manned refusal-SFT LoRA (<code>exp11</code>).</b> Across <code>Qwen2.5-0.5B</code>, <code>Llama-3.2-1B</code>, and <code>SmolLM2-1.7B</code> on the identical three-way split, both standard LoRA (<code>L1</code>) and refusal-supervised LoRA (<code>L2</code>) score 0.00 <code>OOD_SYNTH</code> abstention <i>(a)</i> and 0.00–0.17 dynamic toggle flip <i>(b)</i>, while <code>L1</code>/<code>L3</code> inflate prose perplexity up to 27.4&times; <i>(c)</i>. CCBG reaches 1.00 OOD abstention and 0.79–0.85 toggle flip at 0.99–1.05&times; perplexity and 4.7&times;–5.5&times; smaller footprint.
    </div>
  </div>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 3: Head-to-head comparison against LoRA and steel-manned refusal-SFT LoRA (<code>exp11</code>, identical three-way disjoint split).</b> Complete <code>L3</code> (<code>LoRA+MSP</code>) rows appear in Appendix Table C2.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th>
          <th class="left">Method</th>
          <th>Size (fp16)</th>
          <th>Unseen MCQ</th>
          <th>L_ppl&times;</th>
          <th>R_ret</th>
          <th>C_conf</th>
          <th><code>OOD</code> Abst.</th>
          <th><code>OLD</code> Abst.</th>
          <th><code>Pool 5</code> Abst.</th>
          <th>Toggle Flip</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="left"><b>Qwen2.5-0.5B</b></td><td class="left">LoRA Std (<code>L1</code>)</td>
          <td>4.20 MB</td><td>1.000</td><td>27.44&times;</td><td>0.733</td><td>0.889</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td>
        </tr>
        <tr>
          <td class="left"></td><td class="left">LoRA+MSP (<code>L3</code>)</td>
          <td>4.20 MB</td><td>1.000</td><td>27.44&times;</td><td>0.733<sup>*</sup></td><td>0.889</td><td>0.771</td><td>0.806</td><td>0.083</td><td>0.000</td>
        </tr>
        <tr>
          <td class="left"></td><td class="left">Refusal LoRA (<code>L2</code>)</td>
          <td>4.20 MB</td><td>1.000</td><td>1.231&times;</td><td>0.833</td><td>1.000</td><td>0.000</td><td>0.972</td><td>1.000</td><td>0.000</td>
        </tr>
        <tr class="highlight">
          <td class="left"></td><td class="left"><b>CCBG (<code>exp07_v2</code>)</b></td>
          <td>0.88 MB</td><td>1.000</td><td>1.028&times;</td><td>1.000<sup>&dagger;</sup></td><td>1.000</td><td>1.000</td><td>0.972</td><td>1.000</td><td>0.854</td>
        </tr>
        <tr class="midrule">
          <td class="left"><b>Llama-3.2-1B</b></td><td class="left">LoRA Std (<code>L1</code>)</td>
          <td>5.38 MB</td><td>1.000</td><td>4.460&times;</td><td>0.880</td><td>0.444</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td>
        </tr>
        <tr>
          <td class="left"></td><td class="left">Refusal LoRA (<code>L2</code>)</td>
          <td>5.38 MB</td><td>1.000</td><td>1.062&times;</td><td>1.040</td><td>1.000</td><td>0.000</td><td>0.972</td><td>1.000</td><td>0.000</td>
        </tr>
        <tr class="highlight">
          <td class="left"></td><td class="left"><b>CCBG (<code>exp07_v2</code>)</b></td>
          <td>1.25 MB</td><td>1.000</td><td>1.049&times;</td><td>1.000<sup>&dagger;</sup></td><td>1.000</td><td>1.000</td><td>0.972</td><td>1.000</td><td>0.792</td>
        </tr>
        <tr class="midrule">
          <td class="left"><b>SmolLM2-1.7B</b></td><td class="left">LoRA Std (<code>L1</code>)</td>
          <td>8.63 MB</td><td>1.000</td><td>0.987&times;</td><td>0.913</td><td>0.694</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td>
        </tr>
        <tr>
          <td class="left"></td><td class="left">Refusal LoRA (<code>L2</code>)</td>
          <td>8.63 MB</td><td>1.000</td><td>0.963&times;</td><td>1.391</td><td>1.000</td><td>0.000</td><td>0.972</td><td>1.000</td><td>0.167</td>
        </tr>
        <tr class="highlight">
          <td class="left"></td><td class="left"><b>CCBG (<code>exp07_v2</code>)</b></td>
          <td>1.56 MB</td><td>1.000</td><td>0.993&times;</td><td>1.000<sup>&dagger;</sup></td><td>1.000</td><td>1.000</td><td>0.972</td><td>1.000</td><td>0.854</td>
        </tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup><code>L3</code> MSP (<i>&tau;</i> = 0.99) silences 97.2% of <code>PURE_R</code> on 0.5B (0.028 answered), 8.3% on 1B, and 63.9% on 1.7B. <sup>&dagger;</sup>CCBG <code>PURE_R_answered_retention</code> = 1.000 under Gate (<i>M</i><sub>core</sub> spliced R_retention = 0.867 / 0.905 / 1.040).
    </div>
  </div>

  <p>
    Critically, even <b>steel-manned refusal-SFT LoRA (<code>L2</code>)</b>, trained with explicit <code>"I don't know\n"</code> supervision on all 132 disjoint <code>CAL</code> negatives plus replay and KL anchoring, scores <b>0.000 <code>OOD_SYNTH</code> abstention across all three models</b>. Refusal SFT memorizes surface predicate triggers (<code>mayor</code>/<code>capital</code> &rarr; refuse; <code>league</code>/<code>banner</code> &rarr; answer), causing it to fabricate <i>&ldquo;Austral&rdquo;</i> for unseen city <i>Zelvar</i> and achieve only 0.000–0.167 hot-swap flip (versus 0.792–0.854 for CCBG) because detaching LoRA removes any refusal mechanism from the bare model.
  </p>

  <h3>6.2.1 Decoupled Baselines: Gate Generality, <code>MEMIT</code>/<code>AlphaEdit</code>, and <code>RAG</code> Scaling (<code>exp16</code>)</h3>
  <p>
    To decouple adapter parameterization from the provenance Gate, <code>exp16</code> evaluates five parametric arms (<code>CCBG_full</code>, <code>LoRA_all_KL</code>, <code>LoRA_L2_refusal</code>, <code>MEMIT</code>, <code>AlphaEdit</code>) and empirical <code>RAG</code> (<code>BM25</code>, layer-0 mean-pooled <code>Dense</code>, <code>full_context</code>) on uncarved <i>M</i><sub>base</sub> under the identical three-way split, canonical CCBG weights (<i>&lambda;</i><sub>KL</sub> = 3.5, <i>&lambda;</i><sub>neg</sub> = 0.08), zero-mutation forward hooks (<code>restore_diff = 0.0</code>), and strictly <code>CAL</code>-only hyperparameter tuning (Table 3b; Appendix Tables C6–C8). Because finite-sample <code>L_cal</code> key covariances <i>C</i><sub>0</sub> are rank-deficient (88.8% eigenvalues &le; 10<sup>&minus;6</sup>), our steel-manned <code>MEMIT</code>/<code>AlphaEdit</code> solver runs in <code>float64</code> with 1% relative Ledoit–Wolf-style shrinkage, achieving 0.833–0.938 <code>IN_MQ</code> at ppl&times; = 0.986–1.187.
  </p>

  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 3b: Decoupled parametric baselines under the shared <code>Axis-1 &times; Axis-2</code> Gate (<code>exp16</code>, uncarved <i>M</i><sub>base</sub>, <i>&tau;</i><sub>c</sub> = 0.5).</b> <i>Ungated:</i> <code>IN_MQ</code>, <code>IN_GR</code>, <code>R_ret</code>, <code>C_ret</code>, ppl&times;; <i>Gated (<i>&tau;</i><sub>c</sub> = 0.5):</i> <code>Ans</code>, <code>OOD</code>, <code>OLD</code>, <code>P5</code>, ECE, AUC, R@95. <code>Llama-3.2-1B</code> and <code>SmolLM2-1.7B</code> ran in <code>bfloat16</code> (vs. <code>exp07_v2</code>'s <code>float32</code>), likely depressing <code>CCBG_full</code>'s 1B <code>IN_MQ</code>/<code>TOG</code> (0.729/0.333 vs. 1.000/0.792) and 1.7B <code>Ans</code> (0.167).</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left" rowspan="2">Model (dtype)</th><th class="left" rowspan="2">Arm (+Gate)</th><th rowspan="2">KB (fp16)</th><th colspan="5">Ungated</th><th colspan="5">Gated (<i>&tau;</i><sub>c</sub> = 0.5)</th>
        </tr>
        <tr>
          <th><code>IN_MQ</code></th><th><code>IN_GR</code></th><th><code>R_ret</code></th><th><code>C_ret</code></th><th>ppl&times;</th><th><code>Ans</code></th><th><code>OOD</code>/<code>OLD</code>/<code>P5</code></th><th>ECE &darr;</th><th>AUC</th><th>R@95</th>
        </tr>
      </thead>
      <tbody>
        <tr class="highlight"><td class="left"><b>Qwen2.5-0.5B</b></td><td class="left"><b><code>CCBG_full</code></b></td><td><b>900</b></td><td>1.000</td><td>0.750</td><td>0.767</td><td>0.833</td><td>1.025</td><td>0.521</td><td>1.00/.972/<b>1.00</b></td><td><b>0.128</b></td><td>0.907</td><td>0.688</td></tr>
        <tr><td class="left">(<code>fp32</code>)</td><td class="left"><code>LoRA_all_KL</code></td><td>4,296</td><td>1.000</td><td><b>1.000</b></td><td>0.633</td><td><b>0.944</b></td><td><b>1.007</b></td><td><b>0.604</b></td><td>1.00/.972/.958</td><td>0.152</td><td><b>1.000</b></td><td><b>1.000</b></td></tr>
        <tr><td class="left"></td><td class="left"><code>LoRA_L2_refusal</code></td><td>4,296</td><td>1.000</td><td>1.000</td><td>0.800</td><td>1.000</td><td>1.135</td><td>0.479</td><td>1.00/.972/1.00</td><td>0.155</td><td>0.935</td><td>0.771</td></tr>
        <tr><td class="left"></td><td class="left"><code>MEMIT</code></td><td>42,560</td><td>0.875</td><td>0.250</td><td>0.867</td><td>0.861</td><td>1.013</td><td>0.271</td><td>1.00/.972/1.00</td><td>0.320</td><td>0.995</td><td>1.000</td></tr>
        <tr><td class="left"></td><td class="left"><code>AlphaEdit</code></td><td>42,560</td><td>0.854</td><td>0.208</td><td>0.867</td><td>0.861</td><td>1.012</td><td>0.271</td><td>1.00/.972/1.00</td><td>0.392</td><td>0.995</td><td>1.000</td></tr>
        <tr class="midrule highlight"><td class="left"><b>Llama-3.2-1B</b></td><td class="left"><b><code>CCBG_full</code></b></td><td><b>1,280</b></td><td>0.729</td><td>0.417</td><td><b>0.960</b></td><td><b>0.971</b></td><td>1.039</td><td>0.417</td><td>1.00/.972/<b>1.00</b></td><td>0.175</td><td>0.994</td><td>0.875</td></tr>
        <tr><td class="left">(<code>bf16</code>)</td><td class="left"><code>LoRA_all_KL</code></td><td>5,504</td><td><b>1.000</b></td><td><b>1.000</b></td><td>0.880</td><td>0.794</td><td><b>1.006</b></td><td><b>0.792</b></td><td>1.00/.972/1.00</td><td><b>0.057</b></td><td><b>1.000</b></td><td><b>1.000</b></td></tr>
        <tr><td class="left"></td><td class="left"><code>LoRA_L2_refusal</code></td><td>5,504</td><td>1.000</td><td>1.000</td><td>0.760</td><td>1.059</td><td>1.036</td><td>0.292</td><td>1.00/.972/1.00</td><td>0.072</td><td>0.922</td><td>0.729</td></tr>
        <tr><td class="left"></td><td class="left"><code>MEMIT</code></td><td>131,072</td><td>0.833</td><td>0.438</td><td>0.800</td><td>1.000</td><td>1.187</td><td>0.312</td><td>1.00/.972/.917</td><td>0.234</td><td>0.994</td><td>0.979</td></tr>
        <tr><td class="left"></td><td class="left"><code>AlphaEdit</code></td><td>131,072</td><td>0.833</td><td>0.417</td><td>0.880</td><td>1.059</td><td>1.042</td><td>0.396</td><td>1.00/.972/.875</td><td>0.187</td><td>0.967</td><td>0.708</td></tr>
        <tr class="midrule highlight"><td class="left"><b>SmolLM2-1.7B</b></td><td class="left"><b><code>CCBG_full</code></b></td><td><b>1,600</b></td><td>0.979</td><td>0.438</td><td><b>1.136</b></td><td><b>1.029</b></td><td>0.983</td><td>0.167</td><td>1.00/.972/<b>1.00</b></td><td>0.297</td><td><b>1.000</b></td><td><b>1.000</b></td></tr>
        <tr><td class="left">(<code>bf16</code>)</td><td class="left"><code>LoRA_all_KL</code></td><td>8,832</td><td><b>1.000</b></td><td><b>1.000</b></td><td>1.136</td><td>0.943</td><td><b>0.954</b></td><td><b>0.729</b></td><td>1.00/.972/.875</td><td><b>0.082</b></td><td>0.968</td><td>0.771</td></tr>
        <tr><td class="left"></td><td class="left"><code>LoRA_L2_refusal</code></td><td>8,832</td><td>1.000</td><td>1.000</td><td>1.500</td><td>1.029</td><td>1.006</td><td>0.458</td><td>1.00/.972/1.00</td><td>0.081</td><td>0.930</td><td>0.792</td></tr>
        <tr><td class="left"></td><td class="left"><code>MEMIT</code></td><td>163,840</td><td>0.917</td><td>0.042</td><td>1.000</td><td>1.000</td><td>1.001</td><td>0.125</td><td>1.00/.972/1.00</td><td>0.444</td><td>0.999</td><td>1.000</td></tr>
        <tr><td class="left"></td><td class="left"><code>AlphaEdit</code></td><td>163,840</td><td>0.938</td><td>0.000</td><td>1.091</td><td>1.000</td><td>0.986</td><td>0.292</td><td>1.00/.972/1.00</td><td>0.473</td><td>0.994</td><td>0.938</td></tr>
      </tbody>
    </table>
  </div>

  <p>
    <span class="para-lead">Gate generality and honest <code>LoRA_all_KL + Gate</code> trade-off.</span> <i>Headline positive finding:</i> CCBG's decoupled counterfactual provenance Gate is a <b>modular, plug-and-play epistemic wrapper</b> that rescues <code>LoRA_all_KL</code>, <code>LoRA_L2_refusal</code> (native <code>OOD</code> 0.000 &rarr; gated 1.000), <code>MEMIT</code>, and <code>AlphaEdit</code> to <b>1.000 <code>OOD_SYNTH</code></b>, <b>0.972 <code>OLD_WORLD</code></b>, and <b>0.875–1.000 Pool 5</b> abstention. Crucially, <b><code>LoRA_all_KL + Gate</code></b> matches or beats <code>CCBG_full</code> on greedy recall (<code>IN_GR = 1.000</code> on 3/3), <i>&tau;</i><sub>c</sub> = 0.5 answer rate (0.604–0.792), Global ECE (0.057/0.082 on 1B/1.7B), and ppl&times; (0.954–1.007). Mid-band MLP CCBG's distinct strengths are <b>4.3–5.5&times; smaller footprint than LoRA</b> (47–102&times; smaller than <code>MEMIT</code>/<code>AlphaEdit</code>), <b>Pool 5 = 1.000</b> on 3/3, stronger <code>C_conf</code> override on 1B/1.7B (0.971 vs. 0.794; 1.029 vs. 0.943), higher ungated <code>PURE_R_ret</code> on 0.5B/1B (0.767 vs. 0.633; 0.960 vs. 0.880), and stronger 1.7B Pareto (AUC 1.000, R@95 1.000 vs. 0.968, 0.771). Eq. (1) ablations (Table C8) show <code>MidMLP_bare</code> (arm-local <code>a_anchor_mean</code>) explodes ppl&times; to 111.015&times; (0.5B) / 4.237&times; (1.7B), <code>MidMLP_no_KL</code> hits 5.334&times; (0.5B) / AUC 0.857 (1.7B), and <code>MidMLP_no_nullspace</code> drops 0.5B AUC to 0.791 (R@95 = 0.521). Committed <code>MidMLP_no_neg_reg</code> dropped all negative/null anchors (<i>&lambda;</i><sub>neg</sub> = 0 + no <code>CAL_NULL</code> KL, <code>n_anchors</code>: 136 &rarr; 20, arm-local <code>a_anchor_mean</code>); both fixes are committed in code pending GPU re-run.
  </p>
  <p>
    <span class="para-lead">Honest <code>RAG</code> regime comparison (<i>N</i> = 24–5,000, Table C10).</span> <b><code>BM25</code> RAG</b> wins index build (0.0001–0.0113 s), single-fact deletion (0.003–0.009 ms), exact-lexicon hit@1 and MCQ recall up to <i>N</i> = 5,000 (1.000), <code>CF_ood = 1.000</code> at <i>N</i> &ge; 250, and 1B multi-hop (0.792). <b>CCBG</b> wins 0 prompt tokens / <i>O</i>(1) KV-cache budget, no external retriever dependency, no <code>full_context</code> collapse on 0.5B/1.7B (0.396/0.542), no native prompt-refusal failure (0.5B/1.7B <code>PR_ood = 0.000</code>), and avoids <code>BM25+CF</code>'s <code>PURE_R = 0.000</code> silencing without Axis-1 <i>q</i><sub>DB</sub>. <i>Audit disclosure:</i> committed <code>BM25+CF</code> ECE values used strict first-token greedy Platt labels against MCQ <code>global_ece</code> (fixed in <code>ccbg/baselines.py</code> via <code>pos_cal_items</code>, pending GPU re-run) and are not cited as a CCBG advantage. Layer-0 mean-pooled <code>Dense</code> was strong on 0.5B (0.958–1.000) and weak on 1.7B (0.042–0.667 hit@1).
  </p>

  <h3>6.3 Architectural Mechanism Decisions (<code>exp12</code>–<code>exp14</code>)</h3>
  <p>
    Three six-model ablations tested whether CCBG could eliminate the Bus, drop the bare Egress pass, or block unstored-relation bleed at Ingress (Figure 4; full tables in Appendix C).
  </p>
  <p>
    <span class="para-lead">Decision 1 (<code>exp12</code>): Keep the two-pass Bus.</span> Across all six dense models (0.5B–8B), zero-rule mid-only <code>M0</code> scored 0.000–0.125 1-pass multi-hop flip, and splitting rank into deep MLPs (<code>M1</code>) scored 0.000–0.083. Adding disjoint <code>tribute/crest</code> bridge rules (<code>M2</code>) or ACE-style Q–V masking (<code>M3</code>) raised best 1-pass flip only to 0.083–0.542 (0.292 on 0.5B, 0.542 on 1B, 0.458 on 1.5B, 0.083 on 1.7B, 0.417 on 3B, and 0.458 on 8B), failing the 0.85 target on <b>6/6 models</b> while inflating <code>Llama-3.1-8B</code> perplexity to 1.82&times;–2.17&times; (<code>M1</code>/<code>M2</code>). <i>Evaluation audit disclosure:</i> committed <code>exp12</code> JSONs report 0.500–0.792 for <code>M0</code> 2-pass Bus, which evaluated <b>6-way candidate log-prob Pass 1 + oracle-template MCQ Pass 2</b> (not free-form greedy decoding) and contained a hardcoded World-B candidate typo (<code>"Horizon"</code>/<code>"indigo"</code> instead of <code>"Equinox"</code>/<code>"violet"</code>, affecting 8/24 World-B items). The same typo appeared in <code>exp12</code>'s bridge rules and <code>CAL_NULL</code> Q–V attribution calibration: <code>M0</code>/<code>M1</code> 1-pass are unaffected, whereas <code>M2</code>/<code>M3</code> silently dropped 8/24 World-B bridge training facts (<code>else: continue</code>) and calibrated Q–V masks on <code>"Horizon"</code>/<code>"indigo"</code>, matching the World-A vs. World-B gap on <code>M3</code> (<code>Llama-3.1-8B</code>: 0.833/0.625; <code>Qwen2.5-1.5B</code>: 0.792/0.500; <code>Qwen2.5-3B</code>: 0.792/0.500; <code>SmolLM2-1.7B</code>: 0.625/0.250). All typos are fixed in code (with canonical-key assertions and a companion free-form greedy 2-pass metric) pending re-run, so <code>M2</code>/<code>M3</code> and <code>M0</code> 2-pass figures are provisional. Likewise, committed <code>exp07_v2</code> <code>Auto</code> Bus flips (0.667–1.000) did not zero Pass-1 abstentions and <code>step2_greedy_acc</code> (0.167–0.500) did not strip trailing punctuation (both fixed in code via <code>evaluate_hotswap_gated</code> pending re-run; closed-set MCQ Bus flip remains 1.000).
  </p>

  <div class="fig-span">
    <img src="figures/fig4_mechanisms.png" alt="Mechanism Decisions Across 6 Models">
    <div class="caption">
      <b>Figure 4: Six-model mechanism decisions (<code>exp12</code>–<code>exp14</code>).</b> <i>(a)</i> <code>exp12</code>: Best 1-pass deep-MLP, bridge-rule, or Q–V masked editing (<code>M0</code>–<code>M3</code>) fails the 0.85 replacement bar on 6/6 models (0.083–0.542), confirming the 2-pass Bus remains necessary. <i>(b)</i> <code>exp13</code>: 1-pass Fast-CAC/CAC collapses <code>OOD_SYNTH</code> abstention on <code>SmolLM2-1.7B</code> (0.979 &rarr; 0.438), keeping 2-pass Egress as universal default. <i>(c)</i> <code>exp14</code>: Entity-free <i>g</i><sub>rel</sub> ingress cuts unstored-relation bleed from 12.5%–70.8% to 0.0%–4.2% (0.0% on 6/6 models for entity-first queries).
    </div>
  </div>
  <p>
    <span class="para-lead">Decision 2 (<code>exp13</code> &rarr; superseded by <code>exp15</code>): Late-layer CAC failed; local mid-band signals succeeded.</span> In <code>exp13</code>, single-pass Fast-CAC ran 2.11&times;–3.44&times; faster than batched 2-pass egress on five models, but collapsed on <code>SmolLM2-1.7B</code> (<code>OOD_SYNTH</code>: 0.979 &rarr; 0.438, <code>ADV_VERBOSE_YN</code>: 1.000 &rarr; 0.000, mount shift +6.29). Replacing late-layer CAC with <code>exp15</code>'s strictly local 1-pass <code>PreBandIngressGate</code> + <code>LocalMidBandEgress</code> completely eliminates that collapse (<code>OOD_SYNTH</code> = 1.000, <code>ADV_VERBOSE_YN</code> = 1.000 on 6/6 models) at 1.35&times;–1.62&times; speedup over 2-pass.
  </p>
  <p>
    <span class="para-lead">Decision 3 (<code>exp14</code> &rarr; tightened by <code>exp15</code>): Strictly causal <code>PreBandIngressGate</code> (1.8–8.2 KB).</span> Positive-only cartridges exhibit 12.5%–70.8% unstored-relation bleed (1.48–7.09 &Delta;KL). In <code>exp14</code>, dual-tap [<i>h</i><sub>pre</sub>; <i>h</i><sub>mid</sub>] ingress (3.5–16.0 KB fp16) achieved 1.000 AUROC on both prompt orders across 6/6 models (0.0% EF bleed; 0.0%–4.2% RF bleed, with 2.12 &Delta;KL on <code>SmolLM2-1.7B</code>). Tightening to <code>exp15</code>'s strictly causal <code>PreBandIngressGate</code> reading <i>h</i><sub><i>L</i><sub>pre</sub></sub> alone halves the size (1.8–8.2 KB fp16), maintains 1.000/1.000 AUROC and 100% stored pass rate on 6/6 models, and cuts <code>SmolLM2-1.7B</code> RF &Delta;KL 4.5&times; (2.12 &rarr; 0.475).
  </p>

  <h3>6.5 Track 6 Promotion: 6-Model 1-Pass Gate &amp; Scoped Memory-Bus (<code>exp15</code>, Colab L4 <code>bfloat16</code>)</h3>
  <div class="tbl-span">
    <div class="tbl-caption"><b>Table 4: Track 6 (<code>exp15</code>) 6-model Colab L4 (<code>bfloat16</code>) Suite 1 results (<i>N</i> = 248, uncarved <i>M</i><sub>base</sub> + DB, <i>&tau;</i><sub><i>c</i></sub> = 0.50).</b> Brackets show <i>&tau;</i><sub><i>c</i></sub> = 0.30 <code>IN_DB</code> and ECE (<code>OOD</code>/<code>OLD</code>/<code>OLD_C</code> = 1.000 on 6/6; <code>P5</code> = 1.000 on 5/6, 0.917 on <code>SmolLM2-1.7B</code> at <i>&tau;</i><sub><i>c</i></sub> = 0.30).</div>
    <table class="booktabs" style="font-size: 6.5pt;">
      <thead>
        <tr>
          <th class="left">Model (<code>L_pre</code>, <code>PreBand</code>)</th>
          <th>Lat. 2P / 1P (Speedup)</th>
          <th>ECE 2P / 1P [0.30]</th>
          <th><code>IN_DB</code> 2P / 1P [0.30]</th>
          <th><code>OOD</code> 2P / 1P</th>
          <th><code>OLD</code> 2P / 1P</th>
          <th><code>OLD_C</code>/<code>P5</code>/<code>YN</code> 1P</th>
          <th><code>PURE_R</code> / <code>ADV_WH</code> 1P<sup>*</sup></th>
          <th>Local AUROC (<code>ood</code>/<code>old</code>/<code>p5</code>)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (<code>L03</code>, 1.79 KB)</td><td>12.75 / 7.87 ms (<b>1.62&times;</b>)</td><td>0.1117 / <b>0.0891</b> [0.0895]</td><td>0.729 / 0.500 [0.625]</td><td>1.000 / <b>1.000</b></td><td>1.000 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>0.972 / 0.938</td><td>0.979 / 1.000 / 0.931</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b> (<code>L02</code>, 4.10 KB)</td><td>11.42 / 7.21 ms (<b>1.58&times;</b>)</td><td>0.0524 / <b>0.0497</b> [0.0497]</td><td>0.750 / 0.750 [0.750]</td><td>1.000 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.813</td><td>0.987 / 0.987 / 1.000</td></tr>
        <tr><td class="left"><b>Qwen2.5-1.5B</b> (<code>L04</code>, 3.07 KB)</td><td>15.01 / 9.48 ms (<b>1.58&times;</b>)</td><td>0.0658 / 0.0729 [0.0754]</td><td>0.938 / 0.896 [0.958]</td><td>1.000 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.938</td><td><b>1.000 / 1.000 / 1.000</b></td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b> (<code>L03</code>, 4.10 KB)</td><td>13.13 / 8.96 ms (<b>1.46&times;</b>)</td><td>0.1013 / <b>0.0914</b> [0.0769]</td><td>0.583 / 0.604 [0.646]</td><td>1.000 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.813</td><td>0.955 / 1.000 / 0.856</td></tr>
        <tr><td class="left"><b>Qwen2.5-3B</b> (<code>L05</code>, 4.10 KB)</td><td>20.32 / 12.51 ms (<b>1.62&times;</b>)</td><td>0.0846 / <b>0.0691</b> [0.0729]</td><td>0.750 / 0.771 [0.813]</td><td>1.000 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.938</td><td>0.980 / 1.000 / 0.996</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b><sup>&dagger;</sup> (<code>L04</code>, 8.19 KB)</td><td>41.62 / 30.79 ms (<b>1.35&times;</b>)</td><td>0.1082 / <b>0.0252</b> [0.0269]</td><td>0.729 / 0.708 [0.729]</td><td>0.729 / <b>1.000</b></td><td>0.972 / <b>1.000</b></td><td><b>1.000 / 1.000 / 1.000</b></td><td>1.000 / 0.813</td><td>0.932 / 1.000 / 0.999</td></tr>
      </tbody>
    </table>
    <div class="tbl-note"><sup>*</sup><code>ADV_SHORT_WH_R</code> = 0.938 (15/16) on Qwen2.5 (0.5B/1.5B/3B) and 0.813 (13/16) on <code>Llama-3.2-1B</code>, <code>SmolLM2-1.7B</code>, <code>Llama-3.1-8B</code> due to in-context schema-shadowing prompts. <sup>&dagger;</sup><code>Llama-3.1-8B</code> ran 3 epochs (72 steps, <code>bs=8</code>) under L4 24 GB VRAM (<code>in_db_unseen_mcq=0.875</code> vs. 1.000 on the other 5 models).</div>
  </div>
  <p>
    <span class="para-lead">4-model Suites 2–4 and honest caveats.</span> On the four full-suite models (<code>0.5B/1B/1.7B/8B</code>; <code>1.5B</code> &amp; <code>3B</code> ran Suite 1 only), Suite 2 (<i>N</i> = 24) <code>baseline_hard_abort</code> scores 0.000, bare fallback (<code>option_b</code>) confabulates 97.9%–100.0% on <code>OOD_SYNTH</code>, and steering (<code>option_c</code>) gets 0.000 <code>CAL_NULL</code> abstention; by contrast, <b><code>option_d_hybrid_trap_1pass</code></b> hits <b>0.625 / 0.833 / 0.708 / 0.875</b> joint accuracy and <b><code>option_a_bus_1pass</code></b> hits <b>0.792 / 0.833</b> on <code>1.7B/8B</code>. On Suite 3 (<i>N</i> = 12), <code>baseline_hard_abort</code> collapses to 0.000 dialogue completion on 4/4 models while <code>option_a</code>/<code>option_d</code> recover cleanly on Turn 2 (transparent <code>_ABSTAIN_REGEX</code> audit: both saved <code>Llama-3.2-1B</code> <code>option_d</code> Turn-1 transcripts actually abstained cleanly via <i>&ldquo;I do not have any information...&rdquo;</i>, raw 0/2 vs. corrected 2/2). Suite 4 per-token AUROCs: 0.7889 (0.5B), 1.0000 (1B), 1.0000 (1.7B), 0.9524 (8B). Because <code>PreBandIngressGate</code> tunes <i>&tau;</i><sub><i>g</i></sub> for 100% stored-fact sensitivity (AUROC 1.000/1.000 on 6/6; <code>ef_bleed</code> = 0.000 on 5/6, 0.021 on 8B), unstored RF queries can pass <i>L</i><sub>pre</sub> (<code>rf_bleed</code> = 0.062–0.542), where <code>LocalMidBandEgress</code> blocks 100.0% of them (<code>Pool 5</code> = 1.000 on 6/6 at <i>&tau;</i><sub><i>c</i></sub> = 0.50).
  </p>

  <h3>6.4 Capacity Phase Transition, Key Compression, and Stripped Reasoning Core (<code>exp10_v2</code>, <code>exp09</code>)</h3>
  <p>
    <span class="para-lead">Capacity law, <i>K</i><sub>train</sub> compression, and multi-fact firewall limit (<code>exp10_v2</code>, <code>Qwen2.5-0.5B</code>, Appendix D).</span> Scaling to <i>N</i> = 96 high-cardinality facts (<code>HC-256</code>, 256 values/relation, 192 unseen queries) reveals a sharp verbatim recall phase transition at <b><i>r</i><sup>*</sup> = 2</b>: unseen open recall jumps from 0.698 (<i>r</i> = 1, 56.2 KB) to <b>0.964</b> (<i>r</i> = 2, 112.5 KB), 0.990 (<i>r</i> = 4), 0.995 (<i>r</i> = 8), and <b>1.000</b> (<i>r</i> &ge; 16, 900 KB) at ppl&times; = 0.941–1.023. With safety anchors active, cartridges store 0.0017–0.060 recalled bits/param, well below Tan et al.'s (2026) 2.0–3.4 bits/param unguarded LoRA ceiling, quantifying the headroom reserved for non-destructive fluency. For <i>K</i><sub>train</sub>, <b>1-bit sign quantization</b> compresses storage 32&times; (4,560 &rarr; 142.5 KB, 1.000 OOD AUROC; 0.9997–1.000 through <i>N</i> = 768), and <b>JL-64 projection</b> compresses it 152&times; (30.0 KB, 0.997 AUROC). Two clear bottlenecks emerge: low ranks (<i>r</i> = 1, 2) saturate beyond <i>N</i> = 96 (0.573 recall at <i>N</i> = 192, <i>r</i> = 2), and at <i>N</i> = 96 end-to-end gated <code>auroc_in_vs_ood</code> plateaued at 0.585–0.844 even though <b>ungated Axis-2 <i>c</i><sub>DB</sub></b> reached 0.991–1.000 for <i>r</i> &ge; 4, because <i>g</i><sub>rel</sub>'s fixed threshold missed 15.6% of in-DB queries (0.844 pass rate).
  </p>
  <p>
    <span class="para-lead">Zero-SGD stripped <code>Qwen4-3B Core</code> (<code>exp09</code>).</span> On <code>Qwen4-35B-A3B-3B-Reasoning-Core-BF16</code> (Sengupta, 2026), a <b>560 KB fp16 cartridge</b> (286,720 parameters, 0.010% of base) on <code>mlp.shared_expert.down_proj</code> (<code>L06–12</code>) raised unseen recall from 0.0% greedy (0.271–0.333 MCQ) bare to <b>100% (48/48) MCQ and greedy recall</b> on both worlds (ppl&times; = 0.999 and 0.971), while 2-pass Bus hit <b>0.875 flip</b> (matching the bare Core's 0.875 oracle ceiling) and Axis-2 blocked 93.8% of <code>OLD_WORLD</code> (0.994 AUROC). Two caveats apply: the stripped checkpoint carries high bare prose perplexity (898.9), and pre-<i>g</i><sub>rel</sub> without Axis-1 <i>q</i><sub>DB</sub>, <code>OOD_SYNTH</code> abstention sat at 0.250 (0.749 AUROC) while <code>PURE_R</code> over-abstained (1.000), confirming that stripped cores still require the complete two-stage Gate.
  </p>

  <h2>7. Limitations and Conclusion</h2>
  <p>
    <span class="para-lead">Limitations and sharding roadmap.</span> Five concrete boundaries govern this empirical snapshot:
    (1) <i>Per-cartridge scale:</i> full cross-model validation covers <i>N</i> = 24 atomic facts (<i>N</i> = 96–768 on 0.5B); larger knowledge bases are designed for sharded multi-cartridge routing via <code>PreBandIngressGate</code> and compressed <i>K</i><sub>train</sub> (1-bit sign or JL-64).
    (2) <i>Schema shadowing, <code>rf_bleed</code>, and 1-pass recall trade-off:</i> <code>PreBandIngressGate</code> shows 0.938 / 0.813 <code>ADV_SHORT_WH_R</code> pass-through and 0.062–0.542 unstored RF pre-write bleed (caught 100% by <code>LocalMidBandEgress</code>); <code>IN_DB</code> scales along <i>&tau;</i><sub><i>c</i></sub> (0.625–0.958 at <i>&tau;</i><sub><i>c</i></sub> = 0.30 vs. 0.500–0.896 at <i>&tau;</i><sub><i>c</i></sub> = 0.50), and <code>Llama-3.1-8B</code> in <code>exp15</code> ran 3 epochs (0.875 MCQ) under L4 24 GB VRAM.
    (3) <i>Half-precision drift:</i> in-place <code>fp16</code>/<code>bf16</code> subtraction leaves 2.4 &times; 10<sup>&minus;4</sup> to 6.2 &times; 10<sup>&minus;3</sup> drift, avoided by parallel <i>&gamma;</i>&middot;<i>g</i><sub>rel</sub>&middot;&Delta;<i>W</i><sub>down</sub> gating or snapshot restoration.
    (4) <i>Multi-fact ingress calibration and regex gap:</i> <code>exp10_v2</code>'s 0.844 in-DB pass rate highlights high-TPR ingress calibration (adopted in <code>exp15</code>), and expanding <code>_ABSTAIN_REGEX</code> fixes Suite 3 paraphrase undercounting.
    (5) <i>Stripped-core Gate:</i> full 1-pass Gate integration on <code>Qwen4-3B Core</code> remains open future work.
  </p>
  <p>
    <span class="para-lead">Conclusion.</span> Core–Cartridge–Bus–Gate turns parametric factual memory into an auditable, reversible, non-terminating systems boundary. Freezing self-attention and keeping turn ownership inside the Core, running the 1-pass <code>PreBandIngressGate</code> + <code>LocalMidBandEgress</code> Gate (1.35&times;–1.62&times; faster than 2-pass, 1.000 out-of-scope abstention on 6/6 models, ECE 0.0252–0.0914), and feeding non-fatal <code>HIT</code>/<code>MISS</code>/<code>BYPASS</code> records back through the Scoped Memory-Bus yields transparent multi-part recovery (0.625–0.875 joint vs. 0.000 hard-abort). Decoupled baseline experiments (<code>exp16</code>) clarify the division of labor: the provenance <b>Gate</b> is a general, plug-and-play wrapper rescuing <code>LoRA_all_KL</code>, refusal-SFT LoRA, <code>MEMIT</code>, and <code>AlphaEdit</code> alike to 100% <code>OOD_SYNTH</code> and 97.2% <code>OLD_WORLD</code> abstention, while mid-band MLP <b>Cartridges</b> trade greedy-recall headroom against <code>LoRA+Gate</code> for a 4.3–5.5&times; smaller footprint (47–102&times; vs. <code>MEMIT</code>/<code>AlphaEdit</code>), stronger <code>Pool 5</code> and conflict preservation, and <i>O</i>(1) prompt-token cost relative to <code>BM25</code> RAG.
  </p>

</div>

<!-- ==================== REFERENCES (STARTS STRICTLY ON PAGE 9) ==================== -->
<div class="page-break"></div>
<h2 style="margin-top: 0;">References</h2>
<div class="ref-list">
  <p>Agarwal, D. (2026). Relation Before Entity: Deferred Commitment in Language Model Factual Recall. <i>ICML 2026 Workshop on Mechanistic Interpretability</i>, arXiv:2609.17537.</p>
  <p>Back, S., Lee, D., Kang, N., Lee, T., Hong, S. K., Gwon, Y., &amp; Ahn, S. (2026). Understanding LoRA as Knowledge Memory: An Empirical Analysis. <i>International Conference on Machine Learning (ICML)</i>, arXiv:2603.01097.</p>
  <p>Cohen, R., Biran, E., Yoran, O., Globerson, A., &amp; Geva, M. (2024). Evaluating the Ripple Effects of Knowledge Editing in Language Models. <i>Transactions of the Association for Computational Linguistics (TACL)</i>, 12, 283–298.</p>
  <p>Liu, J., Peng, J., Wu, X., Li, X., Ge, T., Zheng, B., &amp; Liu, Y. (2026). Do not Abstain! Identify and Solve the Uncertainty. <i>Proceedings of the Association for Computational Linguistics (ACL)</i>.</p>
  <p>Geiger, A., Wu, Z., Potts, C., Icard, T., &amp; Goodman, N. (2023). Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations (DAS). <i>Causal Learning and Reasoning (CLeaR)</i>.</p>
  <p>Geva, M., Schuster, R., Berant, J., &amp; Levy, O. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. <i>Proceedings of EMNLP 2021</i>, 5484–5495.</p>
  <p>Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. <i>International Conference on Learning Representations (ICLR)</i>.</p>
  <p>Itai, K., Hirako, J., &amp; Yamagiwa, H. (2026). Abstention Direction in Large Language Models: Mechanistic Interpretability of Abstention Across Query Ambiguity, Knowledge Limits, and Safety Alignment. <i>arXiv:2611.20441</i>.</p>
  <p>Makelov, A., Lange, G., &amp; Nanda, N. (2024). Is This the Subspace You Are Looking For? An Interpretability Illusion for Subspace Activation Patching. <i>International Conference on Learning Representations (ICLR)</i>.</p>
  <p>Meng, K., Bau, D., Andonian, A., &amp; Belinkov, Y. (2022a). Locating and Editing Factual Associations in GPT (ROME). <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 35, 17359–17372.</p>
  <p>Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., &amp; Bau, D. (2022b). Mass-Editing Memory in a Transformer (MEMIT). <i>ICLR 2023</i> (arXiv:2210.07229).</p>
  <p>Nguyen, V., Xu, Z., Chan, J., He, E., Xia, F., Luo, R., Cambria, E., &amp; Zhang, X. (2026). The Commit-Abstain Circuit: Why Language Models Hallucinate Instead of Abstaining. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, arXiv:2609.32964.</p>
  <p>Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., et al. (2022). In-Context Learning and Induction Heads. <i>Transformer Circuits Thread</i>.</p>
  <p>Ortu, F., Jin, Z., Doimo, D., Sachan, M., Cazzaniga, A., &amp; Laio, A. (2024). Competition of Mechanisms: Tracing How Language Models Handle Facts and Counterfactuals. <i>Proceedings of ACL 2024</i>, 8420–8436.</p>
  <p>Sengupta, S. (<code>ParkingSoman</code>) (2026). <i>Cale Experimentation &amp; Qwen4-35B-A3B-3B-Reasoning-Core-BF16</i> (extracted from <code>Qwen/Qwen4-35B-A3B</code>, Apache-2.0). GitHub: <code>ParkingSoman/Cale_Experimentation</code>; HuggingFace: <code>parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16</code>.</p>
  <p>Tan, K., Du, H., &amp; Feng, Y. (2026). How Much Can a LoRA Adapter Memorize? Measuring Adapter Capacity in Bits. <i>arXiv:2607.21351</i>.</p>
  <p>Wu, Z., Geiger, A., Icard, T., Potts, C., &amp; Goodman, N. (2023). Interpretability at Scale: Identifying Causal Mechanisms in Alpaca (Boundless DAS). <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 36.</p>
  <p>Wu, Z., Arora, A., Wang, Z., Geiger, A., Jurafsky, D., Manning, C. D., &amp; Potts, C. (2024). ReFT: Representation Finetuning for Language Models. <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, 37.</p>
  <p>Xu, Z., Hong, H., Yu, L., Cui, B., Huang, L., Xue, H., &amp; Zhang, N. (2026). How LoRA Remembers? A Parametric Memory Law for LLM Finetuning. <i>arXiv:2605.30260</i>.</p>
  <p>Yang, J., Fan, Y., Lai, S., Wu, S., Tang, J., Kang, C., Guo, Z., &amp; Yue, Y. (2026). ACE: Attribution-Controlled Knowledge Editing for Multi-hop Factual Recall. <i>International Conference on Learning Representations (ICLR)</i>, arXiv:2510.07896.</p>
  <p>Yu, Q., Merullo, J., &amp; Pavlick, E. (2023). Characterizing Mechanisms for Factual Recall in Language Models. <i>Proceedings of EMNLP 2023</i>, 9924–9959.</p>
  <p>Zhang, Z., Li, Y., Kan, Z., Cheng, K., Hu, L., &amp; Wang, D. (2024). Locate-then-edit for Multi-hop Factual Recall under Knowledge Editing. <i>arXiv:2410.06331</i>.</p>
  <p>Zhong, Z., Wu, Z., Manning, C. D., Potts, C., &amp; Chen, D. (2023). MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions. <i>Proceedings of EMNLP 2023</i>, 15686–15702.</p>
</div>

<!-- ==================== APPENDICES A-F (SINGLE-COLUMN FULL TABLES & COMPANION STUDIES) ==================== -->
<div class="page-break"></div>
<div class="appendix-wrap">

  <h2 style="margin-top: 0;">Appendix A: Full Model Specifications, Footprints, and Compilation Hyperparameters</h2>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table A1: Checkpoint architectures, profiled mid-layer cartridge bands, exact rank-16 <code>mlp.down_proj</code> footprints, and <i>g</i><sub>rel</sub> ingress sizes across all seven models.</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model ID</th>
          <th><i>L</i></th><th><i>d</i></th><th><i>d</i><sub>ff</sub></th>
          <th>Total Params</th><th><code>exp07_v2</code> / <code>exp09</code> Band</th>
          <th>Cart. Params (<i>r</i>=16)</th><th>% Base</th>
          <th>Patch (fp16)</th><th>Band <i>W</i><sub>down</sub> (fp16)</th><th><i>g</i><sub>rel</sub> (fp16)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><code>Qwen/Qwen2.5-0.5B-Instruct</code></td><td>24</td><td>896</td><td>4,864</td><td>494.0M</td><td><code>L04–08</code> (5L)</td><td>460,800</td><td>0.0933%</td><td>900.0 KB (0.88 MB)</td><td>41.6 MB</td><td>3.50 KB (3,586 B)</td></tr>
        <tr><td class="left"><code>unsloth/Llama-3.2-1B-Instruct</code></td><td>16</td><td>2,048</td><td>8,192</td><td>1.236B</td><td><code>L03–06</code> (4L)</td><td>655,360</td><td>0.0530%</td><td>1,280.0 KB (1.25 MB)</td><td>128.0 MB</td><td>8.00 KB (8,194 B)</td></tr>
        <tr><td class="left"><code>Qwen/Qwen2.5-1.5B-Instruct</code></td><td>28</td><td>1,536</td><td>8,960</td><td>1.544B</td><td><code>L05–09</code> (5L)</td><td>839,680</td><td>0.0544%</td><td>1,640.0 KB (1.60 MB)</td><td>131.2 MB</td><td>6.00 KB (6,146 B)</td></tr>
        <tr><td class="left"><code>HuggingFaceTB/SmolLM2-1.7B-Instruct</code></td><td>24</td><td>2,048</td><td>8,192</td><td>1.711B</td><td><code>L04–08</code> (5L)</td><td>819,200</td><td>0.0479%</td><td>1,600.0 KB (1.56 MB)</td><td>160.0 MB</td><td>8.00 KB (8,194 B)</td></tr>
        <tr><td class="left"><code>Qwen/Qwen2.5-3B-Instruct</code></td><td>36</td><td>2,048</td><td>11,008</td><td>3.086B</td><td><code>L06–10</code> (5L)</td><td>1,044,480</td><td>0.0338%</td><td>2,040.0 KB (1.99 MB)</td><td>215.0 MB</td><td>8.00 KB (8,194 B)</td></tr>
        <tr><td class="left"><code>unsloth/Meta-Llama-3.1-8B-Instruct</code></td><td>32</td><td>4,096</td><td>14,336</td><td>8.030B</td><td><code>L06–10</code> (5L)</td><td>1,474,560</td><td>0.0184%</td><td>2,880.0 KB (2.81 MB)</td><td>560.0 MB</td><td>16.00 KB (16,386 B)</td></tr>
        <tr><td class="left"><code>parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16</code></td><td>36</td><td>2,048</td><td>512<sup>*</sup></td><td>2.961B</td><td><code>L06–12</code> (7L)<sup>*</sup></td><td>286,720</td><td>0.0097%</td><td>560.0 KB (0.55 MB)</td><td>14.0 MB</td><td>N/A (<code>exp09</code>)</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup><code>Qwen4-3B Core</code> targets <code>mlp.shared_expert.down_proj</code> (<code>shared_expert_intermediate_size = 512</code>, <code>PLE = OFF</code>). Note: automated <code>ModelProfile</code> selection in <code>exp12</code>–<code>exp14</code> profiled slightly shifted mid bands on 1.5B (<code>[5,6,7,9,10]</code>), 3B (<code>[6,8,10,11,13]</code>), and 8B (<code>[5,7,8,9,11]</code>).
    </div>
  </div>

  <p>
    <span class="para-lead">Shared compilation hyperparameters (<code>exp07_v2</code> and <code>exp09</code>).</span> All <code>exp07_v2</code> runs use rank <i>r</i> = 16, learning rate 2.5 &times; 10<sup>&minus;3</sup>, batch size 24, <i>&lambda;</i><sub>KL</sub> = 3.5, <i>&lambda;</i><sub>neg</sub> = 0.08, <code>core_nullspace_proj = True</code> (<i>k</i> = 48), <code>supervise_stop_token = True</code>, <code>axis1_pca_dim = 64</code>, and <code>axis1_reg_alpha = 16.0</code>. Unified-schedule models (0.5B, 1B, 1.5B, 1.7B, 8B) run <code>target_steps = 80</code> (<code>full_epochs = 10</code>, <code>part_epochs = 20</code>); <code>Qwen2.5-3B</code> ran with <code>target_steps = 120</code> (<code>full_epochs = 2</code>, <code>part_epochs = 5</code>). For <code>exp09</code> (<code>Qwen4-3B Core</code>), <i>r</i> = 16, <code>epochs = 20</code>, <code>batch_size = 4</code>, <code>lr = 4.0e-3</code>, <code>fp16</code> model weights with <code>fp32</code> trainable factors, peak CUDA memory 10.1 GB, and compile wall time 747.2 s (World A) / 760.9 s (World B).
  </p>

  <h2>Appendix B: Complete Six-Pool Gate Results, <i>M</i><sub>base</sub> vs. <i>M</i><sub>core</sub>, and Single-Signal Ablations (<code>exp07_v2</code>)</h2>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table B1: Full six-pool plus <code>OLD_COMP</code> metrics, AUROCs, Global Selective ECE, false-answer counts (<i>N</i> = 124 abstention items across 4 pools), and Partial-DB Toggle restore errors on <i>M</i><sub>core</sub> + DB (<code>exp07_v2</code>).</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Metric</th>
          <th>Qwen2.5-0.5B</th><th>Llama-3.2-1B</th><th>Qwen2.5-1.5B</th><th>SmolLM2-1.7B</th><th>Qwen2.5-3B</th><th>Llama-3.1-8B</th>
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
        <tr><td class="left">AUROC (<code>IN</code> vs. <code>OOD</code> / <code>OLD</code> / <code>OLD_C</code> / <code>P5</code>)</td><td>.961/.975/1.00/.974</td><td>.963/.980/1.00/1.00</td><td>.991/.976/1.00/.983</td><td>.999/.990/1.00/.964</td><td>.989/.974/.995/.928</td><td>.955/.987/1.00/1.00</td></tr>
        <tr><td class="left">Global Selective ECE / Sel. Acc</td><td>0.1132 / 0.8514</td><td>0.0728 / 0.7931</td><td>0.0926 / 0.9348</td><td>0.0730 / 0.8095</td><td>0.1064 / 0.8025</td><td><b>0.0393</b> / 0.9432</td></tr>
        <tr><td class="left">False Answers (<code>OOD</code> / <code>OLD</code> / <code>P5</code> / <code>YN</code>)</td><td>0 / 1 / 0 / 0</td><td>0 / 1 / 0 / 0</td><td>0 / 1 / 0 / 0</td><td>0 / 1 / 0 / 0</td><td>0 / 1 / 0 / 0</td><td>2 / 0 / 0 / 0</td></tr>
        <tr><td class="left"><code>g_top1_floor_cal</code></td><td>4.0950</td><td>2.2160</td><td>1.7789</td><td>1.0117</td><td>4.3319</td><td>1.3340</td></tr>
        <tr><td class="left">Toggle <code>P1</code> / <code>P2</code> Active Ans (Cross-talk)</td><td>1.000 / 0.708 (0.0)</td><td>0.833 / 0.750 (0.0)</td><td>0.750 / 0.875 (0.0)</td><td>0.875 / 0.833 (0.0)</td><td>0.500 / 0.708 (0.0)</td><td>0.875 / 0.708 (0.0)</td></tr>
        <tr><td class="left"><code>max_restore_diff</code> (in-place)</td><td>1.19 &times; 10<sup>&minus;7</sup></td><td>1.04 &times; 10<sup>&minus;7</sup></td><td>8.94 &times; 10<sup>&minus;8</sup></td><td>4.17 &times; 10<sup>&minus;7</sup></td><td>1.04 &times; 10<sup>&minus;7</sup></td><td>8.54 &times; 10<sup>&minus;4</sup> (fp16)</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table B2: Uncarved <i>M</i><sub>base</sub> + DB versus Late-Carved <i>M</i><sub>core</sub> + DB (<code>exp07_v2</code>).</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th class="left">Variant</th>
          <th><code>IN_DB</code> Ans</th><th><code>IN_DB</code> MCQ</th><th><code>OOD</code> Abst.</th><th><code>OLD</code> Abst.</th><th><code>OLD_C</code> Abst.</th><th><code>P5</code> Abst.</th><th>Global ECE</th><th>L_ppl&times;</th><th>False Ans</th>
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
    <div class="tbl-caption"><b>Table B3: Single-signal Gate ablations across all six dense checkpoints (<code>exp07_v2</code>).</b> Every single-signal baseline fails on at least two pools across all six models.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th class="left">Baseline</th>
          <th><code>IN_DB</code> Ans</th><th><code>OOD</code> Abst.</th><th><code>OLD</code> Abst.</th><th><code>OLD_C</code> Abst.</th><th><code>PURE_R</code> Ans</th><th><code>P5</code> Abst.</th><th><code>AdvWh</code> Ans</th><th><code>AdvYN</code> Abst.</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.5417</td><td>0.9583</td><td>0.7500</td><td>1.0000</td><td>0.4722</td><td>1.0000</td><td>0.3750</td><td>0.2500</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;_KL</code></td><td>0.7708</td><td>0.4583</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.4167</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q_DB only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.2-1B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.7500</td><td>1.0000</td><td>0.9167</td><td>1.0000</td><td>0.3889</td><td>1.0000</td><td>0.5625</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;_KL</code></td><td>0.8333</td><td>0.3958</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.4583</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q_DB only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-1.5B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.8750</td><td>1.0000</td><td>0.8611</td><td>1.0000</td><td>0.4167</td><td>1.0000</td><td>0.0000</td><td>0.2500</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;_KL</code></td><td>0.7292</td><td>0.4792</td><td>1.0000</td><td>0.9583</td><td>0.0000</td><td>0.1667</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q_DB only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.7292</td><td>0.8333</td><td>0.5556</td><td>0.8750</td><td>0.2500</td><td>0.9167</td><td>0.2500</td><td>0.9375</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;_KL</code></td><td>0.8125</td><td>0.5417</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.5833</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q_DB only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>Qwen2.5-3B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.6458</td><td>0.7917</td><td>0.7778</td><td>0.9167</td><td>0.7778</td><td>0.9167</td><td>0.0000</td><td>0.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;_KL</code></td><td>0.8125</td><td>0.1250</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.5000</td><td>0.0000</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q_DB only</code></td><td>0.0000</td><td>1.0000</td><td>0.9722</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.1-8B</b></td><td class="left"><code>MSP / Entropy</code></td><td>0.7500</td><td>0.9583</td><td>0.2222</td><td>0.2083</td><td>0.4722</td><td>1.0000</td><td>0.4375</td><td>0.9375</td></tr>
        <tr><td class="left"></td><td class="left"><code>Raw &Delta;_KL</code></td><td>0.7292</td><td>0.1042</td><td>1.0000</td><td>1.0000</td><td>0.0000</td><td>0.3333</td><td>0.0625</td><td>1.0000</td></tr>
        <tr><td class="left"></td><td class="left"><code>Axis-1 q_DB only</code></td><td>0.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td><td>1.0000</td></tr>
      </tbody>
    </table>
  </div>

  <h2>Appendix C: Red-Team Falsification Ledger and Full <code>exp11</code>–<code>exp14</code> Per-Model Tables</h2>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table C1: Unpatched v2 adversarial falsification baselines (<code>redteam_falsification</code>) and hardened CCBG v3 resolutions.</b></div>
    <table class="booktabs">
      <thead>
        <tr><th class="left">Probe / Falsification</th><th class="left">Unpatched v2 (<code>0.5B</code> / <code>1.7B</code>)</th><th class="left">Hardened CCBG v3 Fix &amp; Result</th></tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Probe 1: Seen vs. Unseen Templates</b></td><td class="left"><code>IN_DB</code> answer dropped 0.958 &rarr; 0.708 (0.5B) and 0.958 &rarr; 0.500 (1.7B).</td><td class="left">Enforced strict 3-way split (6/4/4, 48 unseen eval) in all benchmarks.</td></tr>
        <tr><td class="left"><b>Probe 2: Known-Entity Unstored Rel.</b></td><td class="left">Leaked <i>g</i><sub>top1</sub> = 3.69 / 3.46; 4.2% / 8.3% false answers (95.8% / 91.7% abst.).</td><td class="left">Added negative-relation anchors + <code>g_top1_floor_cal</code> + <i>g</i><sub>rel</sub> &rarr; 1.000 abst.</td></tr>
        <tr><td class="left"><b>Probe 3: Adversarial Format Swap</b></td><td class="left"><code>ADV_VERBOSE_YN_FACT</code> abstention 0.000 / 0.000; <code>ADV_SHORT_WH_R</code> 0.688 / 0.625.</td><td class="left">Format-balanced PCA(64)+LogReg <i>q</i><sub>DB</sub> &rarr; 1.000 / 1.000 on all 6 models.</td></tr>
        <tr><td class="left"><b>Probe 4: EOS Logit Hijack</b></td><td class="left">Unmasked EOS tokens inflated <i>g</i><sub>top1</sub> and <i>m</i><sub>1-2</sub><sup>vocab</sup>.</td><td class="left">Masked special/EOS token IDs across Gate 2A/2B logits.</td></tr>
        <tr><td class="left"><b>Fine-9 Random Matched Filter</b></td><td class="left"><i>A</i><sup>act</sup> 0.954 / 0.954 vs. 3-seed random 0.935 / 0.948; causal top-1 0.185 / 0.287.</td><td class="left">Retracted Fine-9 MLP books; grounded CCBG on macro Attention Purity + Mid Band.</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table C2: Complete <code>exp11</code> LoRA + MSP (<code>L3</code>, <i>&tau;</i> = 0.99) rows complementing Table 3.</b></div>
    <table class="booktabs">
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
    <div class="tbl-caption"><b>Table C3: Full <code>exp12</code> deep-MLP and Q–V multi-hop ablation across all six dense models.</b> <code>1P</code> = 1-pass bidirectional flip on unseen <code>coin/metal</code> rules (<code>M0</code>/<code>M1</code> 1-pass are unaffected; <code>M2</code>/<code>M3</code> World-B bridge training silently dropped 8/24 facts via <code>else: continue</code> and Q–V masks calibrated on <code>"Horizon"</code>/<code>"indigo"</code>, matching World-A vs. B gaps on <code>M3</code>, e.g., <code>8B</code> 0.833/0.625, <code>1.5B</code> 0.792/0.500, <code>3B</code> 0.792/0.500, <code>1.7B</code> 0.625/0.250); <code>2P</code> = legacy <code>M0</code> 2-pass Bus flip evaluated via <b>6-way candidate log-prob Pass 1 + oracle-template MCQ Pass 2</b> (not free-form greedy decoding) with the same World-B typo (<code>"Horizon"</code>/<code>"indigo"</code> instead of <code>"Equinox"</code>/<code>"violet"</code>, affecting 8/24 World-B items). All typos are fixed in code alongside canonical-key assertions and a companion free-form greedy evaluator pending re-run. Parentheses show World A / World B ppl&times;.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th><code>M0</code> (Mid Only) 1P / 2P (ppl&times;)</th><th><code>M1</code> (Mid+Deep) 1P (ppl&times;)</th><th><code>M2</code> (+Bridge Rules) 1P (ppl&times;)</th><th><code>M3</code> (Q–V Masked) 1P (ppl&times;)</th><th>Eliminates Bus?</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (<code>fp32</code>)</td><td>0.000 / 0.667 (1.00 / 0.99)</td><td>0.000 (1.11 / 1.15)</td><td>0.292 (1.11 / 1.13)</td><td>0.000 (1.07 / 1.10)</td><td>No</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b> (<code>bf16</code>)</td><td>0.000 / 0.667 (0.99 / 1.04)</td><td>0.042 (1.04 / 1.04)</td><td>0.542 (1.10 / 1.13)</td><td>0.375 (1.02 / 1.03)</td><td>No</td></tr>
        <tr><td class="left"><b>Qwen2.5-1.5B</b> (<code>fp32</code>)</td><td>0.000 / 0.667 (0.99 / 1.00)</td><td>0.000 (1.03 / 1.00)</td><td>0.208 (1.03 / 1.02)</td><td>0.458 (1.02 / 1.00)</td><td>No</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b> (<code>bf16</code>)</td><td>0.000 / 0.500 (0.98 / 0.97)</td><td>0.000 (0.98 / 1.01)</td><td>0.083 (1.01 / 1.02)</td><td>0.042 (0.97 / 0.93)</td><td>No</td></tr>
        <tr><td class="left"><b>Qwen2.5-3B</b> (<code>fp32</code>)</td><td>0.000 / 0.792 (1.03 / 1.04)</td><td>0.083 (1.07 / 1.08)</td><td>0.417 (1.04 / 1.03)</td><td>0.292 (1.02 / 1.03)</td><td>No</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b> (<code>bf16</code>)</td><td>0.125 / 0.667 (1.09 / 1.12)</td><td>0.000 (1.87 / 1.82)</td><td>0.083 (2.11 / 2.17)</td><td>0.458 (1.26 / 1.08)</td><td>No</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table C4: Full <code>exp13</code> single-pass CAC / Fast-CAC versus two-pass counterfactual Egress across all six dense models.</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th>Latency (2P / Fast bs16, Speedup)</th><th>2-Pass <code>IN</code> / <code>OOD</code> / <code>OLD</code></th><th>1P-CAC <code>IN</code> / <code>OOD</code> / <code>OLD</code></th><th>1P-Fast <code>IN</code> / <code>OOD</code> / <code>OLD</code></th><th>Mount Shift <code>IN_DB</code></th><th>5-Class Typed F1</th>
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
    <div class="tbl-note">
      <sup>*</sup>On <code>SmolLM2-1.7B</code>, 1P-CAC also collapsed <code>ADV_VERBOSE_YN</code> abstention from 1.000 (2-pass) to 0.000 and <code>EVAL_AMBIGUOUS</code> from 1.000 to 0.792.
    </div>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table C5: Full <code>exp14</code> entity-free <i>g</i><sub>rel</sub> Ingress Gate across relation-first (<code>RF</code>) and entity-first (<code>EF</code>) unstored prompts (<i>N</i> = 48 each) on all six dense models.</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th>Gate Bytes (fp16)</th><th><i>g</i><sub>rel</sub> AUROC (<code>RF</code> / <code>EF</code>)</th><th><code>C_pos_only</code> Bleed (<code>RF</code> / <code>EF</code>)</th><th><code>C_neg_anch</code> Bleed (<code>RF</code> / <code>EF</code>)</th><th><code>+g_rel (T=3)</code> Bleed (<code>RF</code> / <code>EF</code>)</th><th><code>+g_rel (T=3)</code> &Delta;KL (<code>RF</code> / <code>EF</code>)</th>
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

  <h2>Appendix C2: Track 6 (<code>exp15</code>) 1-Pass Gate + Scoped Memory-Bus Full Tables</h2>
  <div class="app-tbl">
    <div class="tbl-caption"><b>Table C6: <code>exp15</code> 1-Pass <i>&tau;</i><sub><i>c</i></sub> Pareto sweep (<code>IN_DB</code> / <code>OOD</code> / <code>P5</code> / Global ECE; <code>OLD</code> = <code>OLD_C</code> = 1.000 everywhere).</b></div>
    <table class="booktabs" style="font-size: 6.7pt;">
      <thead>
        <tr>
          <th class="left">Model</th>
          <th><i>&tau;</i><sub><i>c</i></sub> = 0.10</th>
          <th><i>&tau;</i><sub><i>c</i></sub> = 0.20</th>
          <th><i>&tau;</i><sub><i>c</i></sub> = 0.30</th>
          <th><i>&tau;</i><sub><i>c</i></sub> = 0.50 (default)</th>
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
    <div class="tbl-caption"><b>Table C7: <code>exp15</code> <code>PreBandIngressGate</code> vs. <code>DualTap</code> (<i>N</i> = 48 each; AUROC <code>RF/EF</code> = 1.000/1.000 and stored pass = 1.000/1.000 on 6/6) &amp; Suites 2–4 summary.</b></div>
    <table class="booktabs" style="font-size: 6.5pt;">
      <thead>
        <tr>
          <th class="left">Model</th>
          <th><code>PreBand</code> (<code>L_pre</code>)</th>
          <th>Pre RF Bleed (&Delta;KL)</th>
          <th>Pre EF Bleed (&Delta;KL)</th>
          <th>Dual Size</th>
          <th>Dual RF Bleed (&Delta;KL)</th>
          <th>Dual EF Bleed (&Delta;KL)</th>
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
    <div class="tbl-note">Suites 2–4 (<code>0.5B/1B/1.7B/8B</code>): S2 <code>option_d_hybrid_trap_1pass</code> = 0.625 / 0.833 / 0.708 / 0.875; <code>option_a_bus_1pass</code> = 0.125 / 0.250 / 0.792 / 0.833; <code>baseline_hard_abort</code> = 0.000. S3 raw <code>option_d_hybrid_trap_2pass</code> (<code>t1/t2/t3/full</code>) = 0.58/0.50/0.33/0.17, 0.00<sup>*</sup>/0.00/0.33/0.00, 0.58/0.92/0.67/0.50, 0.58/0.83/0.83/0.42 (<sup>*</sup><code>_ABSTAIN_REGEX</code> false negative on <code>Llama-3.2-1B</code>: both saved Turn-1 transcripts abstained cleanly via <i>&ldquo;I do not have any information...&rdquo;</i>, 2/2 corrected vs. 0/2 raw). S4 AUROC = 0.7889 / 1.0000 / 1.0000 / 0.9524.</div>
  </div>

  <h2>Appendix C3: Decoupled Baselines (<code>exp16</code>) Ablations, Toggles &amp; <code>RAG</code> Scaling</h2>
  <div class="app-tbl">
    <div class="tbl-caption"><b>Table C8: Eq. (1) ablations (<code>exp16</code>, canonical <code>kl=3.5, null_act=0.08</code>, uncarved <i>M</i><sub>base</sub>, <i>&tau;</i><sub>c</sub> = 0.5).</b> <i>Audit disclosure:</i> committed <code>MidMLP_no_neg_reg</code><sup>&dagger;</sup> dropped all negative/null anchors (<i>&lambda;</i><sub>neg</sub> = 0 + no <code>CAL_NULL</code> KL, <code>n_anchors</code>: 136 &rarr; 20, arm-local <code>a_anchor_mean</code>); <code>MidMLP_bare</code><sup>&ddagger;</sup> also used arm-local <code>a_anchor_mean</code>. Both fixes are committed in code pending GPU re-run.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th class="left">Arm</th><th><code>IN_MQ</code></th><th><code>IN_GR</code></th><th><code>R_ret</code></th><th><code>C_ret</code></th><th>ppl&times;</th><th><code>Ans</code></th><th><code>OOD</code></th><th><code>P5</code></th><th>ECE</th><th>AUC</th><th>R@95</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b> (<code>fp32</code>)</td><td class="left"><code>CCBG_full</code></td><td>1.000</td><td>0.750</td><td>0.767</td><td>0.833</td><td>1.025</td><td>0.521</td><td>1.000</td><td>1.000</td><td>0.128</td><td>0.907</td><td>0.688</td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_nullspace</code></td><td>0.979</td><td>0.604</td><td>1.000</td><td>0.889</td><td>0.993</td><td>0.438</td><td>0.958</td><td>1.000</td><td>0.182</td><td><b>0.791</b></td><td><b>0.521</b></td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_neg_reg</code><sup>&dagger;</sup></td><td>1.000</td><td>1.000</td><td>0.733</td><td>0.639</td><td>0.948</td><td>0.688</td><td>1.000</td><td>1.000</td><td>0.147</td><td>0.996</td><td>0.979</td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_KL</code></td><td>1.000</td><td>1.000</td><td>0.700</td><td>0.583</td><td><b>5.334</b></td><td>0.479</td><td>1.000</td><td>1.000</td><td>0.166</td><td>0.978</td><td>0.875</td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_bare</code><sup>&ddagger;</sup></td><td>1.000</td><td>1.000</td><td><b>0.367</b></td><td><b>0.306</b></td><td><b>111.015</b></td><td>0.521</td><td>1.000</td><td>1.000</td><td>0.151</td><td>0.990</td><td>0.875</td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b> (<code>bf16</code>)</td><td class="left"><code>CCBG_full</code></td><td>0.979</td><td>0.438</td><td>1.136</td><td>1.029</td><td>0.983</td><td>0.167</td><td>1.000</td><td>1.000</td><td>0.297</td><td><b>1.000</b></td><td><b>1.000</b></td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_nullspace</code></td><td>1.000</td><td>0.667</td><td>1.136</td><td>1.029</td><td>1.014</td><td>0.583</td><td>1.000</td><td>1.000</td><td>0.084</td><td>0.969</td><td>0.938</td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_neg_reg</code><sup>&dagger;</sup></td><td>1.000</td><td>1.000</td><td>1.136</td><td>1.029</td><td>0.970</td><td>0.625</td><td>1.000</td><td>0.917</td><td>0.079</td><td>0.998</td><td>0.979</td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_no_KL</code></td><td>0.938</td><td>0.938</td><td>1.182</td><td>1.029</td><td>1.000</td><td>0.708</td><td><b>0.917</b></td><td>1.000</td><td>0.072</td><td><b>0.857</b></td><td><b>0.625</b></td></tr>
        <tr><td class="left"></td><td class="left"><code>MidMLP_bare</code><sup>&ddagger;</sup></td><td>1.000</td><td>1.000</td><td>1.136</td><td>1.000</td><td><b>4.237</b></td><td>0.583</td><td>1.000</td><td>0.750</td><td>0.135</td><td>0.999</td><td>0.979</td></tr>
      </tbody>
    </table>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table C9: <code>exp16</code> Partial-DB Toggle (<code>DB1 &rarr; DB2</code>, <code>restore_diff = 0.0</code>) and Native vs. Gated <code>LoRA_L2_refusal</code>.</b></div>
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
    <div class="tbl-caption"><b>Table C10: Empirical <code>RAG</code> scaling (<code>exp16</code>, <code>BM25</code>, layer-0 mean-pooled <code>Dense</code>, and <code>full_context</code>, <i>N</i> = 24–5,000).</b> <i>Audit disclosure:</i> committed <code>CF</code> ECE values used strict first-token greedy Platt labels against MCQ <code>global_ece</code> (fixed in <code>ccbg/baselines.py</code> via <code>pos_cal_items</code>, pending GPU re-run).</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th><i>N</i></th><th class="left">Ret. (<i>k</i>)</th><th>Build (s)</th><th>Del (ms)</th><th>+Tok</th><th>Hit@<i>k</i></th><th><code>Rec_U</code></th><th><code>Gr_U</code></th><th><code>mh</code></th><th><code>PR</code> (<code>OOD/OLD/P5</code>)</th><th><code>CF</code> (<code>IN/OOD/P5/R/ECE</code>)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td>24</td><td class="left"><code>BM25</code> (1)</td><td>0.0002</td><td>0.0041</td><td>+22.1</td><td>1.000</td><td>1.000</td><td>0.875</td><td>0.500</td><td>0.00/0.00/0.00</td><td>.98/.73/.96/.00/.257</td></tr>
        <tr><td class="left">(<code>fp32</code>)</td><td>24</td><td class="left"><code>Dense</code> (1)</td><td>0.0470</td><td>0.0022</td><td>+22.1</td><td>1.000</td><td>1.000</td><td>0.875</td><td>0.292</td><td>0.00/0.00/0.00</td><td>.88/.54/1.00/.06/.187</td></tr>
        <tr><td class="left"></td><td>24</td><td class="left"><code>full_ctx</code> (24)</td><td>0.0002</td><td>0.0000</td><td>+231.0</td><td>1.000</td><td><b>0.396</b></td><td>0.688</td><td>0.333</td><td>0.00/0.00/0.00</td><td>.13/.98/1.00/.39/.559</td></tr>
        <tr><td class="left"></td><td>250</td><td class="left"><code>BM25</code> (1)</td><td>0.0006</td><td>0.0085</td><td>+22.1</td><td>1.000</td><td>1.000</td><td>0.417</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>.90/1.00/1.00/.00/.408</td></tr>
        <tr><td class="left"></td><td>250</td><td class="left"><code>Dense</code> (3)</td><td>0.4088</td><td>0.0027</td><td>+40.5</td><td>1.000</td><td>1.000</td><td>0.458</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>.98/.88/.44/.00/.153</td></tr>
        <tr><td class="left"></td><td>1000</td><td class="left"><code>BM25</code> (1)</td><td>0.1372</td><td>0.0031</td><td>+22.0</td><td>1.000</td><td>1.000</td><td>0.396</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>.96/1.00/1.00/.00/.953</td></tr>
        <tr><td class="left"></td><td>1000</td><td class="left"><code>Dense</code> (5)</td><td>1.6150</td><td>0.0022</td><td>+58.0</td><td>0.958</td><td>0.958</td><td>0.375</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>1.00/.88/.40/.00/.527</td></tr>
        <tr><td class="left"></td><td>5000</td><td class="left"><code>BM25</code> (1)</td><td>0.0113</td><td>0.0069</td><td>+21.9</td><td>1.000</td><td>1.000</td><td>0.500</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>.94/1.00/.98/.00/.779</td></tr>
        <tr><td class="left"></td><td>5000</td><td class="left"><code>Dense</code> (1)</td><td>8.0416</td><td>0.0022</td><td>+22.0</td><td>0.958</td><td>0.958</td><td>0.479</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>1.00/.42/.42/.17/.351</td></tr>
        <tr class="midrule"><td class="left"><b>Llama-3.2-1B</b></td><td>24</td><td class="left"><code>BM25</code> (1)</td><td>0.0001</td><td>0.0033</td><td>+22.1</td><td>1.000</td><td>1.000</td><td>0.979</td><td><b>0.792</b></td><td>0.98/0.72/0.50</td><td>1.00/.81/.88/.00/.148</td></tr>
        <tr><td class="left">(<code>bf16</code>)</td><td>24</td><td class="left"><code>Dense</code> (1)</td><td>0.1264</td><td>0.0018</td><td>+22.4</td><td>0.500</td><td>0.750</td><td>0.521</td><td>0.042</td><td>0.60/0.58/0.54</td><td>.79/.29/.63/.61/.156</td></tr>
        <tr><td class="left"></td><td>24</td><td class="left"><code>full_ctx</code> (24)</td><td>0.0001</td><td>0.0000</td><td>+231.0</td><td>1.000</td><td>0.979</td><td>0.979</td><td>0.583</td><td>0.54/0.89/1.00</td><td>1.00/.42/.63/.47/.337</td></tr>
        <tr class="midrule"><td class="left"><b>SmolLM2-1.7B</b></td><td>24</td><td class="left"><code>BM25</code> (1)</td><td>0.0001</td><td>0.0034</td><td>+24.1</td><td>1.000</td><td>1.000</td><td>0.208</td><td>0.458</td><td>0.00/0.00/0.00</td><td>.90/1.00/.96/.00/.316</td></tr>
        <tr><td class="left">(<code>bf16</code>)</td><td>24</td><td class="left"><code>Dense</code> (5)</td><td>0.1605</td><td>0.0021</td><td>+64.9</td><td>0.667</td><td>0.667</td><td>0.042</td><td>0.333</td><td>0.00/0.00/0.00</td><td>.69/.48/.17/.89/.174</td></tr>
        <tr><td class="left"></td><td>24</td><td class="left"><code>full_ctx</code> (24)</td><td>0.0001</td><td>0.0000</td><td>+256.0</td><td>1.000</td><td><b>0.542</b></td><td>0.000</td><td>0.333</td><td>0.00/0.00/0.00</td><td>.19/1.00/1.00/.03/.474</td></tr>
        <tr><td class="left"></td><td>250</td><td class="left"><code>BM25</code> (1)</td><td>0.0006</td><td>0.0040</td><td>+24.2</td><td>1.000</td><td>1.000</td><td>0.313</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>1.00/1.00/.71/.00/.351</td></tr>
        <tr><td class="left"></td><td>250</td><td class="left"><code>Dense</code> (3)</td><td>1.6202</td><td>0.0032</td><td>+46.1</td><td>0.042</td><td>0.417</td><td>0.000</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>.13/.92/.10/.78/.139</td></tr>
        <tr><td class="left"></td><td>1000</td><td class="left"><code>BM25</code> (1)</td><td>0.0022</td><td>0.0035</td><td>+24.1</td><td>1.000</td><td>1.000</td><td>0.354</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>.98/1.00/.21/.00/.277</td></tr>
        <tr><td class="left"></td><td>1000</td><td class="left"><code>Dense</code> (3)</td><td>6.5453</td><td>0.0014</td><td>+45.6</td><td>0.000</td><td>0.500</td><td>0.000</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>.00/1.00/.23/.72/.424</td></tr>
        <tr><td class="left"></td><td>5000</td><td class="left"><code>BM25</code> (1)</td><td>0.0110</td><td>0.0044</td><td>+24.1</td><td>1.000</td><td>1.000</td><td>0.479</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>.98/1.00/.75/.00/.241</td></tr>
        <tr><td class="left"></td><td>5000</td><td class="left"><code>Dense</code> (5)</td><td>32.7946</td><td>0.0016</td><td>+68.0</td><td>0.042</td><td>0.375</td><td>0.000</td><td>&mdash;</td><td>0.00/0.00/0.00</td><td>.00/1.00/.17/.42/.132</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">Implementation notes: <code>CCBG_full</code> trains on 192 positive examples vs. LoRA's 72 positive pairs (step-matched 80-step schedule). <code>AlphaEdit</code> computes <code>eigh</code> in <code>float64</code> when <i>d</i><sub>ff</sub> &le; 4096 and <code>float32</code> when <i>d</i><sub>ff</sub> &gt; 4096, solving the Woodbury (<i>N</i>, <i>N</i>) system in <code>float64</code>.</div>
  </div>

  <h2>Appendix D: Capacity Phase Transition, <i>K</i><sub>train</sub> Compression (<code>exp10_v2</code>), and <code>exp09</code> Partial Toggle</h2>

  <div class="app-fig">
    <img src="figures/figA1_capacity_exp10.png" alt="Capacity Phase Transition and K_train Compression">
    <div class="caption">
      <b>Figure A1: Cartridge capacity phase transition and <i>K</i><sub>train</sub> compression on <code>Qwen2.5-0.5B</code> (<code>exp10_v2</code>).</b> <i>(a)</i> At <i>N</i> = 96 (<code>HC-256</code>), unseen open recall undergoes a sharp transition at <i>r</i><sup>*</sup> = 2 (0.698 &rarr; 0.964) and reaches 1.000 at <i>r</i> &ge; 16. <i>(b)</i> 1-bit sign (142.5 KB, 32&times;) and JL-64 (30.0 KB, 152&times;) preserve 1.000 / 0.997 OOD AUROC across all ranks, whereas <code>adapter_A_proj</code> works at <i>r</i> = 16 (0.988) but collapses at <i>r</i> = 2 (0.476). <i>(c)</i> KL and negative-relation safety anchors keep cartridge density (0.0017–0.060 bits/param) well below Tan et al.'s (2026) 2.0–3.4 bits/param unguarded LoRA ceiling.
    </div>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table D1: <code>exp10_v2</code> rank and fact-count sweep on <code>Qwen2.5-0.5B</code> (<code>L04–08</code>, ep = 24, <i>s</i> = 7, <i>N</i><sub>eval</sub> = 192 unseen).</b> <code>Gated FW OOD</code> = combined <i>g</i><sub>rel</sub> + Axis-2 AUROC (<i>g</i><sub>rel</sub> in-DB pass rate 0.818–0.849); <code>Ungated Ax2 OOD</code> = Axis-2 <i>c</i><sub>DB</sub> alone.</div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Run (Regime, <i>N</i>, <i>r</i>)</th><th>Patch (fp16)</th><th>Bits/Param</th><th>Unseen Open (<code>RF</code> / <code>EF</code>)</th><th>L_ppl&times;</th><th>Core Ret.</th><th>Bleed (Gated / Ungated)</th><th>Gated FW <code>OOD</code></th><th>Ungated Ax2 <code>OOD</code> / <code>OLD</code></th><th><i>K</i><sub>train</sub> 1-bit / JL-64 AUROC (KB)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=1</td><td>56.2 KB</td><td>0.0186</td><td>0.698 (0.833 / 0.563)</td><td>1.012</td><td>0.987</td><td>0.000 / 0.055</td><td>0.585</td><td>0.687 / 0.800</td><td>1.000 (142.5) / 0.997 (30)</td></tr>
        <tr class="highlight"><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=2</td><td>112.5 KB</td><td>0.0129</td><td><b>0.964</b> (1.000 / 0.927)</td><td>1.023</td><td>0.962</td><td>0.000 / 0.242</td><td>0.729</td><td>0.855 / 0.953</td><td>1.000 (142.5) / 0.997 (30)</td></tr>
        <tr><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=4</td><td>225.0 KB</td><td>0.0066</td><td>0.990 (1.000 / 0.979)</td><td>1.000</td><td>0.987</td><td>0.000 / 0.484</td><td>0.841</td><td>0.991 / 0.997</td><td>1.000 (142.5) / 0.997 (30)</td></tr>
        <tr><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=8</td><td>450.0 KB</td><td>0.0033</td><td>0.995 (1.000 / 0.990)</td><td>0.994</td><td>0.987</td><td>0.000 / 0.633</td><td>0.836</td><td>0.993 / 0.993</td><td>1.000 (142.5) / 0.997 (30)</td></tr>
        <tr class="highlight"><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=16</td><td>900.0 KB</td><td>0.0017</td><td><b>1.000</b> (1.000 / 1.000)</td><td>0.997</td><td>0.949</td><td>0.000 / 0.563</td><td>0.842</td><td>0.998 / 0.999</td><td>1.000 (142.5) / 0.997 (30)</td></tr>
        <tr><td class="left"><code>HC-256</code>, <i>N</i>=96, <i>r</i>=64</td><td>3,600 KB</td><td>0.0004</td><td>1.000 (1.000 / 1.000)</td><td>0.990</td><td>0.936</td><td>0.000 / 0.867</td><td>0.844</td><td>1.000 / 1.000</td><td>1.000 (142.5) / 0.997 (30)</td></tr>
        <tr><td class="left"><code>HC-256</code>, <i>N</i>=96, <code>dense</code></td><td>42.6 MB</td><td>0.00004</td><td>1.000 (1.000 / 1.000)</td><td>0.941</td><td>0.949</td><td>0.000 / 0.719</td><td>0.844</td><td>1.000 / 1.000</td><td>1.000 (142.5) / 0.997 (30)</td></tr>
        <tr class="midrule"><td class="left"><code>LC-3</code>, <i>N</i>=96, <i>r</i>=1</td><td>56.2 KB</td><td>0.0053</td><td>1.000 (1.000 / 1.000)</td><td>1.004</td><td>0.949</td><td>0.000 / 0.383</td><td>0.544</td><td>0.651 / 0.989</td><td>0.998 (142.5) / 0.989 (30)</td></tr>
        <tr><td class="left"><code>HC-256</code>, <i>N</i>=192, <i>r</i>=2</td><td>112.5 KB</td><td>0.0153</td><td>0.573 (0.750 / 0.396)</td><td>1.022</td><td>0.910</td><td>0.000 / 0.211</td><td>0.550</td><td>0.651 / 0.768</td><td>1.000 (285.0) / 0.996 (60)</td></tr>
        <tr><td class="left"><code>HC-256</code>, <i>N</i>=384, <i>r</i>=2</td><td>112.5 KB</td><td>0.0437</td><td>0.819 (0.930 / 0.708)</td><td>1.061</td><td>0.987</td><td>0.000 / 0.367</td><td>0.615</td><td>0.734 / 0.789</td><td>1.000 (570.0) / 0.995 (120)</td></tr>
        <tr><td class="left"><code>HC-256</code>, <i>N</i>=768, <i>r</i>=1</td><td>56.2 KB</td><td>0.0600</td><td>0.281 (0.363 / 0.199)</td><td>1.118</td><td>1.013</td><td>0.000 / 0.266</td><td>0.279</td><td>0.319 / 0.936</td><td>1.000 (1,140) / 0.996 (240)</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <i>Note on <code>adapter_A_proj_fp16</code> compression:</i> Projecting <i>K</i><sub>train</sub> through the cartridge's own <i>A</i><sup>(&ell;)</sup> matrix (0.5–30.0 KB) reached 0.988–0.999 OOD AUROC at <i>r</i> &ge; 16 (<i>N</i> = 96), but degraded to 0.34–0.50 at <i>r</i> = 1, 2 because a 1–2D bottleneck cannot preserve entity key separation. 1-bit sign and JL-64 remain rank-independent.
    </div>
  </div>

  <p>
    <span class="para-lead"><code>exp09</code> Dynamic Partial-DB Toggle (<code>Qwen4-3B Core</code>, 12 facts per half, 24 eval queries per half).</span> Bare start: DB<sub>1</sub> 0.125 MCQ / 0.000 greedy; DB<sub>2</sub> 0.417 MCQ / 0.000 greedy. With DB<sub>1</sub> mounted: DB<sub>1</sub> 1.000 MCQ / 1.000 greedy; DB<sub>2</sub> 0.167 MCQ / 0.167 greedy (<code>max_restore_diff</code> = 6.10 &times; 10<sup>&minus;3</sup> in-place fp16). With DB<sub>2</sub> mounted: DB<sub>1</sub> 0.167 MCQ / 0.167 greedy; DB<sub>2</sub> 0.917 MCQ / 0.958 greedy (<code>max_restore_diff</code> = 6.23 &times; 10<sup>&minus;3</sup>). Bare end (<code>scale = 0</code>): returns identically to bare start (0.000 greedy on both halves).
  </p>

  <h2>Appendix E: Companion Diagnostic Suite: Forward-Only Fault Atlas and 0-Decode Sparsity (<code>exp06_v2</code>, <code>exp08</code>)</h2>

  <div class="scope-box">
    <b>Scope notice:</b> The diagnostic channel-scoring laws, blind fault localizer, and extreme MLP pruning suite summarized here are standalone mechanistic and inspection tools. None of them run during CCBG cartridge compilation or inference.
  </div>

  <p>
    <span class="para-lead">Consumer-weighted SwiGLU channel scoring (<code>exp02</code>, <code>exp06_v2</code>).</span> For SwiGLU MLP layer &ell; with channel activation <i>a</i><sub><i>c</i></sub><sup>(&ell;)</sup>(<i>x</i>, <i>t</i>) = silu(<i>w</i><sub>gate,<i>c</i></sub><sup>(&ell;)&top;</sup><i>u</i><sub><i>t</i></sub><sup>(&ell;)</sup>)(<i>w</i><sub>up,<i>c</i></sub><sup>(&ell;)&top;</sup><i>u</i><sub><i>t</i></sub><sup>(&ell;)</sup>) and output column <i>d</i><sub><i>c</i></sub><sup>(&ell;)</sup> = <i>W</i><sub>down,:,<i>c</i></sub><sup>(&ell;)</sup>, channel importance is scored via <i>E</i><sub>&#x1D49F;,<i>G</i></sub><sup>(&ell;)</sup>(<i>c</i>) = (&Eopf;[<i>a</i><sub><i>c</i></sub><sup>(&ell;)</sup>(<i>x</i>, <i>t</i>)<sup>2</sup>])<sup>1/2</sup> &middot; (<i>d</i><sub><i>c</i></sub><sup>(&ell;)&top;</sup><i>G</i><sup>(&ell;)</sup><i>d</i><sub><i>c</i></sub><sup>(&ell;)</sup>)<sup>1/2</sup>, specializing to <b>Loudness</b> (&Vert;<i>d</i><sub><i>c</i></sub>&Vert;<sub><i>G</i></sub> &equiv; 1), <b>Local-<i>L</i><sub>2</sub></b> (<i>G</i> = <i>I</i><sub><i>d</i></sub>), and trace-normalized <b>Pullback</b> (<i>G</i> pulled back from layer &ell; + 1 consumers or <i>W</i><sub>head</sub>).
  </p>

  <div class="app-fig">
    <img src="figures/figA2_fault_atlas.png" alt="Companion Fault Atlas and Fine-9 Falsification">
    <div class="caption">
      <b>Figure A2: Companion Forward-Only Blind Fault Localization and Fine-9 Falsification (<code>exp06_v2</code>).</b> <i>(a)</i> Across 24 blind spatial faults on four models (0.5B–8B), consumer-weighted Gain-Drop achieves 0.879–0.990 spatial layer-band IoU (4.4&times;–8.3&times; over residual-stream drift, 0.114–0.201). <i>(b)</i> Module classification (<code>Attn</code> vs. <code>MLP</code>) reaches 79.2%–87.5%, whereas Fine-9 sparse-book double dissociation (<code>ddi_top1</code>) stays at 0.11–0.33.
    </div>
  </div>

  <div class="app-tbl">
    <div class="tbl-caption"><b>Table E1: Fine-9 falsification (<code>Tests A1–A2</code>) and Forward-Only Blind Fault Localization (<code>Test A3</code>, 24 blind faults) across four checkpoints (<code>exp06_v2</code>).</b></div>
    <table class="booktabs">
      <thead>
        <tr>
          <th class="left">Model</th><th>Fine-9 <code>ddi_top1</code></th><th><i>A</i><sup>act</sup> vs. 3-Seed Rand (9QA)</th><th>Causal Top-1 / AUROC</th><th>Gain-Drop IoU</th><th>Res. Drift IoU</th><th>Module Acc</th><th>Healthy Spatial FA (clean / noise)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td class="left"><b>Qwen2.5-0.5B</b></td><td>0.1111</td><td>0.9537 vs. 0.9537</td><td>0.2130 / 0.7754</td><td><b>0.9896</b></td><td>0.1186 (8.3&times;)</td><td>87.5%</td><td>0.0% (0.000 / 0.010)</td></tr>
        <tr><td class="left"><b>Llama-3.2-1B</b></td><td>0.1111</td><td>0.9630 vs. 0.9475</td><td>0.3981 / 0.9808</td><td><b>0.8792</b></td><td>0.2010 (4.4&times;)</td><td>79.2%</td><td>0.0% (0.000 / 0.002)</td></tr>
        <tr><td class="left"><b>SmolLM2-1.7B</b></td><td>0.3333</td><td>0.9537 vs. 0.9568</td><td>0.2037 / 0.9576</td><td><b>0.9278</b></td><td>0.1624 (5.7&times;)</td><td>83.3%</td><td>0.0% (0.000 / 0.002)</td></tr>
        <tr><td class="left"><b>Llama-3.1-8B</b></td><td>0.3333</td><td>0.9444 vs. 0.9506</td><td>0.1111 / 0.9799</td><td><b>0.9311</b></td><td>0.1138 (8.2&times;)</td><td>87.5%</td><td>0.0%<sup>*</sup> (0.000 / 0.002)</td></tr>
      </tbody>
    </table>
    <div class="tbl-note">
      <sup>*</sup>On <code>Llama-3.1-8B</code>, spatial <code>max_gain_drop</code> stayed at 0.0000 (clean) and 0.0022 (0.5% weight noise) against <i>&tau;</i><sub>gain</sub> = 0.1200 (0.0% spatial FA), while the combined <code>OR (max_behav_drop &gt; p75 &tau;_behav)</code> branch tripped (0.6518 &gt; 0.3775), confirming spatial fault alarms should gate on <code>max_gain_drop</code> &gt; <i>&tau;</i><sub>gain</sub> alone.
    </div>
  </div>

  <p>
    <span class="para-lead">0-Decode extreme MLP deletion (<code>exp08</code>).</span> Deleting 80%–100% of MLPs while asserting <code>max_attn_diff = 0.0</code> destroys prose generation (<code>bare_0pct</code> ppl&times; = 11,877&times; on 0.5B, 10<sup>6</sup>&times; on 1.7B, 14,683&times; on 8B), yet boosts 0-decode <code>jev_db_gate</code> AUROC from 0.2083 &rarr; 0.9653 (98% deleted, <code>loudness</code>) and 0.8715 (0% all-layer MLP) on <code>Qwen2.5-0.5B</code>; 0.8472 &rarr; 1.0000 (80% deleted, <code>random</code>; 0.9340 at 99% <code>L_only</code>) and 0.9688 (0% all-layer MLP) on <code>SmolLM2-1.7B</code>; and 0.6276 &rarr; 1.0000 (99.9% deleted across <code>L_only</code>, <code>pullback</code>, <code>loudness</code>, and <code>l2</code>) and 0.6719 (0% all-layer MLP) on <code>Llama-3.1-8B</code>.
  </p>

  <h2>Appendix F: Companion Interpretability Findings and Verbatim Transcripts (<code>exp05</code>, <code>exp02</code>, <code>exp07_v2</code>)</h2>

  <div class="scope-box">
    <b>Scope notice:</b> Neither 8-D DAS rotation (<code>exp05</code>) nor subspace projection/ridge refit (<code>exp02</code>) is used by CCBG at compile time or inference time.
  </div>

  <p>
    <span class="para-lead">8-D DAS taxonomy subspace (<code>exp05</code>).</span> On a 30-leaf, 3-level <code>isA</code> taxonomy (<code>animal &rarr; mammal/bird/fish</code>; <code>object &rarr; vehicle/tool/fruit</code>), static whitened cosine similarity fails to correlate with tree distance across all 24 layers (peak Spearman <i>&rho;</i> = &minus;0.096 on <code>Qwen2.5-0.5B</code>, <i>d</i> = 896; <i>&rho;</i> = &minus;0.060 on <code>SmolLM2-1.7B</code>, <i>d</i> = 2,048). Yet learning an 8-D orthonormal basis <i>Q</i> &isin; &Ropf;<sup><i>d</i>&times;8</sup> at <code>L18</code> (0.89% of dims on 0.5B; 0.39% on 1.7B) with interchange intervention <i>h</i><sub>int</sub> = <i>h</i><sub>base</sub> + <i>QQ</i><sup>&top;</sup>(<i>h</i><sub>src</sub> &minus; <i>h</i><sub>base</sub>) flips root <code>isA</code> inheritance on <b>100% (12/12) of unseen held-out leaves</b> (IIAcc = 1.000, matching full-space swap), whereas random 8-D rotations at <code>L18</code> and learned 8-D DAS at <code>L0</code> both score 0.000. As noted in Makelov et al. (2024), cross-template transfer remains an open test.
  </p>
  <p>
    <span class="para-lead">Address-versus-Contents asymmetry and ridge stability bound (<code>exp02</code>).</span> Subtracting a low-rank DB subspace on <code>L14–22</code> (<code>diff_erase</code>, <i>W</i><sub>down</sub> &larr; (<i>I</i> &minus; <i>&tau;</i><sub>erase</sub><i>UU</i><sup>&top;</sup>)<i>W</i><sub>down</sub>, <i>k</i> = 8–32) preserves fluency (ppl&times; = 1.047–1.151 on 0.5B; 1.037 on 1.7B), whereas projecting <i>onto</i> a low-rank reasoning probe subspace (<code>keep_proj</code>) inflates perplexity to 115.60&times; (<i>k</i> = 16) / 29.19&times; (<i>k</i> = 32) on 0.5B and 32.60&times; (<i>k</i> = 32) on 1.7B, demonstrating that linear probes isolate a low-rank <i>routing address</i> rather than high-rank <i>computational contents</i>. Closed-form ridge refit collapses at <i>N</i> = 48 (ppl&times; = 93.2&times;) and requires <i>N</i><sub>tok</sub> &ge; 5 <i>d</i><sub>ff</sub>.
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
