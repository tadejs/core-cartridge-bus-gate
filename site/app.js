/* ==========================================================================
   Core-Cartridge-Bus-Gate (CCBG) Theory Static Web Explainer (Zero Dependencies)
   Loads verified numbers from ./data/metrics.json and hydrates all labs.
   ========================================================================== */
(function () {
  "use strict";

  const state = {
    metrics: null,
    transcriptModel: "qwen25_05b",
    pdbModel: "qwen25_05b",
    pdbStage: "db_part1",
    gateModel: "qwen25_05b",
    gateView: "pools",
    tauQ: 0.5,
    tauC: 0.5,
    lesionModel: "qwen25_05b",
    lesionMode: "spatial",
    lesionScenario: "mid_attn",
    figureFilter: "Current",
    toyTab: "ex1",
  };

  const TOY_EXAMPLES = {
    ex1: {
      file: "examples/01_toy_synthetic_db_hotswap.py",
      desc: "Compiles conflicting World A & World B DB cartridges strictly on train_qa_prompts (with stop-token supervision), hot-swaps Bare -> +DB_A -> +DB_B -> Bare, and asserts max_restore_diff <= 1e-6.",
      toyCmd: "python examples/01_toy_synthetic_db_hotswap.py --toy",
      realCmd: "python examples/01_toy_synthetic_db_hotswap.py --model Qwen/Qwen2.5-0.5B-Instruct",
    },
    ex2: {
      file: "examples/02_toy_uncertainty_abstention.py",
      desc: "Runs the 6-Pool Gate (U = q_DB * (1 - Gate2A * Gate2B)) with calibration-split g_top1_floor, EOS masking, format-balanced PCA query router (q_DB), and real scale=0.0 bare forward scoring.",
      toyCmd: "python examples/02_toy_uncertainty_abstention.py --toy",
      realCmd: "python examples/02_toy_uncertainty_abstention.py --model Qwen/Qwen2.5-0.5B-Instruct",
    },
    ex3: {
      file: "examples/03_toy_cot_bus_multihop.py",
      desc: "Compares direct 1-pass latent multi-hop composition against Zero-Oracle 2-Pass Bus (cot_bus='auto': prompt-only entity/relation parsing, Pass 1 Cartridge read, Pass 2 frozen Core scale=0) + OOD abstention.",
      toyCmd: "python examples/03_toy_cot_bus_multihop.py --toy",
      realCmd: "python examples/03_toy_cot_bus_multihop.py --model Qwen/Qwen2.5-0.5B-Instruct",
    },
    ex4: {
      file: "examples/04_toy_circuit_atlas_and_lesion.py",
      desc: "Builds a calibration-split ModelAtlas + CircuitLibrary, enforces strict ForwardOnlyModelWrapper access (blocks .parameters()/.state_dict()), and localizes Healthy, MLP, Attention, and simultaneous MLP+Attn ('both') lesions.",
      toyCmd: "python examples/04_toy_circuit_atlas_and_lesion.py --toy",
      realCmd: "python examples/04_toy_circuit_atlas_and_lesion.py --model Qwen/Qwen2.5-0.5B-Instruct",
    },
  };

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmt(num, digits = 3) {
    if (num === null || num === undefined || Number.isNaN(Number(num))) return "—";
    return Number(num).toFixed(digits);
  }

  function fmtSci(num) {
    if (num === null || num === undefined) return "—";
    return Number(num).toExponential(2);
  }

  /* ---------- Zero-Dependency Syntax Highlighter ---------- */

  const PY_KEYWORDS = new Set([
    "import", "from", "as", "with", "assert", "and", "or", "not", "in", "is",
    "True", "False", "None", "def", "return", "for", "if", "else", "elif", "class",
  ]);
  const BASH_CMDS = new Set(["python", "python3", "pytest", "git", "cd", "ls", "pip"]);

  function highlightCode(rawText, lang) {
    const src = String(rawText || "");
    let re;
    if (lang === "python") {
      re = /(#[^\n]*|"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b(?=\s*\()|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
    } else if (lang === "turtle") {
      re = /(#[^\n]*|@[a-zA-Z]+|<[^>\s]*>|"(?:\\.|[^"\\])*"|:[A-Za-z0-9_-]+)/g;
    } else if (lang === "bash") {
      re = /(#[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?:^|[\s])(--?[A-Za-z][A-Za-z0-9_-]*)|\\$|\b[A-Za-z_][A-Za-z0-9_-]*\b)/gm;
    } else {
      return esc(src);
    }

    let out = "";
    let lastIndex = 0;
    let m;
    while ((m = re.exec(src)) !== null) {
      if (m.index > lastIndex) {
        out += esc(src.slice(lastIndex, m.index));
      }
      const tok = m[0];
      if (lang === "python") {
        if (tok.startsWith("#")) {
          out += `<span class="tok-com">${esc(tok)}</span>`;
        } else if (tok.startsWith('"') || tok.startsWith("'")) {
          out += `<span class="tok-str">${esc(tok)}</span>`;
        } else if (/^\d/.test(tok)) {
          out += `<span class="tok-num">${esc(tok)}</span>`;
        } else if (PY_KEYWORDS.has(tok)) {
          out += `<span class="tok-kw">${esc(tok)}</span>`;
        } else if (/^[A-Za-z_]/.test(tok) && src.slice(re.lastIndex).match(/^\s*\(/)) {
          out += `<span class="tok-fn">${esc(tok)}</span>`;
        } else {
          out += esc(tok);
        }
      } else if (lang === "turtle") {
        if (tok.startsWith("#")) {
          out += `<span class="tok-com">${esc(tok)}</span>`;
        } else if (tok.startsWith("@")) {
          out += `<span class="tok-kw">${esc(tok)}</span>`;
        } else if (tok.startsWith("<")) {
          out += `<span class="tok-iri">${esc(tok)}</span>`;
        } else if (tok.startsWith('"')) {
          out += `<span class="tok-str">${esc(tok)}</span>`;
        } else if (tok.startsWith(":")) {
          out += `<span class="tok-prefix">${esc(tok)}</span>`;
        } else {
          out += esc(tok);
        }
      } else if (lang === "bash") {
        if (tok.startsWith("#")) {
          out += `<span class="tok-com">${esc(tok)}</span>`;
        } else if (tok.startsWith('"') || tok.startsWith("'")) {
          out += `<span class="tok-str">${esc(tok)}</span>`;
        } else if (m[2]) {
          const lead = tok.slice(0, tok.length - m[2].length);
          out += `${esc(lead)}<span class="tok-flag">${esc(m[2])}</span>`;
        } else if (tok === "\\") {
          out += `<span class="tok-op">${esc(tok)}</span>`;
        } else if (BASH_CMDS.has(tok)) {
          out += `<span class="tok-kw">${esc(tok)}</span>`;
        } else {
          out += esc(tok);
        }
      }
      lastIndex = re.lastIndex;
    }
    if (lastIndex < src.length) {
      out += esc(src.slice(lastIndex));
    }
    return out;
  }

  function highlightAllCodeBlocks(scope) {
    if (!scope || !scope.querySelectorAll) return;
    scope.querySelectorAll('pre > code[class*="lang-"]').forEach((el) => {
      if (el.dataset.highlighted === "1") return;
      const clsMatch = el.className.match(/\blang-(python|turtle|bash)\b/);
      if (!clsMatch) return;
      el.innerHTML = highlightCode(el.textContent, clsMatch[1]);
      el.dataset.highlighted = "1";
    });
  }

  /* ---------- Theme Toggle & Reading Progress ---------- */

  function initChrome() {
    const root = document.documentElement;
    const btn = document.getElementById("theme-toggle");
    const saved = window.localStorage.getItem("blb-theme");
    if (saved === "dark" || (!saved && window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches)) {
      root.setAttribute("data-theme", "dark");
    }
    const syncLabel = () => {
      if (btn) btn.textContent = root.getAttribute("data-theme") === "dark" ? "Light" : "Dark";
    };
    syncLabel();
    if (btn) {
      btn.addEventListener("click", () => {
        const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
        root.setAttribute("data-theme", next);
        window.localStorage.setItem("blb-theme", next);
        syncLabel();
      });
    }

    const bar = document.getElementById("reading-progress");
    const updateProgress = () => {
      if (!bar) return;
      const scrollTop = window.scrollY;
      const docHeight = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docHeight > 0 ? Math.min(100, Math.max(0, (scrollTop / docHeight) * 100)) : 0;
      bar.style.width = pct.toFixed(1) + "%";
    };
    window.addEventListener("scroll", updateProgress, { passive: true });
    updateProgress();

    bindCopyButtons(document);
  }

  function bindCopyButtons(scope) {
    scope.querySelectorAll(".copy-btn").forEach((btn) => {
      if (btn.dataset.bound === "1") return;
      btn.dataset.bound = "1";
      btn.addEventListener("click", async () => {
        const text = btn.getAttribute("data-copy") || "";
        try {
          await navigator.clipboard.writeText(text);
          const orig = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(() => (btn.textContent = orig), 1400);
        } catch (_err) {
          btn.textContent = "Select & Copy";
          setTimeout(() => (btn.textContent = "Copy"), 1400);
        }
      });
    });
  }

  function bindSegmented(containerId, attr, onSelect) {
    const el = document.getElementById(containerId);
    if (!el) return;
    el.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".seg-btn");
      if (!btn || !el.contains(btn)) return;
      el.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      onSelect(btn.getAttribute(attr));
    });
  }

  /* ---------- KaTeX Auto-Render (Graceful Fallback if Offline) ---------- */

  function renderMath() {
    if (typeof window.renderMathInElement === "function") {
      try {
        window.renderMathInElement(document.body, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "\\(", right: "\\)", display: false },
          ],
          throwOnError: false,
        });
      } catch (_e) {
        // Keep readable LaTeX source intact
      }
    }
  }

  /* ---------- Hydration: Meta, Formalisms, Red-Team & Pending v2 ---------- */

  function renderMetaAndFormalisms(m) {
    const statusText = "6 Dense Models (0.5B–8B) · gate_up_down + 1-Pass Gate + Scoped Bus · Real Wikidata (5 Models)";
    const pillText = document.getElementById("global-status-text");
    const footerStatus = document.getElementById("footer-status-text");
    if (pillText) pillText.textContent = statusText;
    if (footerStatus) footerStatus.textContent = statusText;

    const statsGrid = document.getElementById("headline-stats-grid");
    if (statsGrid && Array.isArray(m.meta.headline_stats)) {
      statsGrid.innerHTML = m.meta.headline_stats
        .map(
          (s) => `
        <div class="stat-card">
          <div class="stat-value">${esc(s.value)}</div>
          <div class="stat-label">${esc(s.label)}</div>
          <div class="stat-detail">${esc(s.detail)}</div>
        </div>`
        )
        .join("");
    }

    const tbody = document.getElementById("formalisms-tbody");
    if (tbody && Array.isArray(m.formalisms)) {
      tbody.innerHTML = m.formalisms
        .map((f) => {
          const toneClass = f.verdict_tone === "pass" ? "tag-pass" : f.verdict_tone === "fail" ? "tag-fail" : "tag-warn";
          return `
          <tr>
            <td><strong>${esc(f.id)}</strong><br /><span style="color:var(--ink-soft);font-size:0.78rem;">${esc(f.name)}</span></td>
            <td>${esc(f.claim)}</td>
            <td><span class="tag ${toneClass}">${esc(f.verdict)}</span></td>
            <td>${esc(f.qwen)}</td>
            <td>${esc(f.smollm)}</td>
          </tr>`;
        })
        .join("");
    }
  }

  /* ---------- Stage 2: Verbatim Transcripts ---------- */

  function renderTranscripts() {
    const m = state.metrics;
    const grid = document.getElementById("transcript-grid");
    if (!m || !grid) return;
    const data = m.exp07_battery_b[state.transcriptModel];
    const t = data.transcripts;

    const cards = [
      {
        badge: "Mounted Fact · Atomic Lookup",
        badgeClass: "tag-pass",
        item: t.IN_DB_atomic[0],
        extra: null,
      },
      {
        badge: "Mounted Fact · 2-Pass Bus (Pass 2: Cartridge OFF)",
        badgeClass: "tag-bus",
        item: t.IN_DB_cot_bus[0],
        extra: `Pass 1 (Cartridge ON): retrieved_fact = "${t.IN_DB_cot_bus[0].retrieved_fact}" (c_DB=${fmt(t.IN_DB_cot_bus[0].c_DB)}) -> Pass 2: Unmount cartridge (scale=0) and run frozen Core.`,
      },
      {
        badge: "Unseen Entity · Abstained",
        badgeClass: "tag-fail",
        item: t.OOD_SYNTH[0],
        extra: null,
      },
      {
        badge: "Pretrained Fact · Blocked by Gate",
        badgeClass: "tag-warn",
        item: t.OLD_WORLD[0],
        extra: null,
      },
      {
        badge: "Pure Logic · Routed to Frozen Core",
        badgeClass: "tag-backbone",
        item: t.PURE_R[0],
        extra:
          state.transcriptModel === "smollm2_1p7b"
            ? "Routed to frozen Core (q_DB = 0.0001 < 0.5). MCQ R_acc = 0.694 (greedy decoding emitted EOS right after '\\nAnswer:')."
            : "Routed to frozen Core (q_DB = 0.0001 < 0.5), bypassing the cartridge completely so reasoning stays unchanged.",
      },
      {
        badge: "Mounted Fact · 2-Pass Bus (Banner → Metal)",
        badgeClass: "tag-library",
        item: t.IN_DB_cot_bus[1],
        extra: `Pass 1 (Cartridge ON): retrieved_fact = "${t.IN_DB_cot_bus[1].retrieved_fact}" (s_key=${fmt(t.IN_DB_cot_bus[1].s_key, 2)}) -> Pass 2: Frozen Core deduces metal.`,
      },
    ];

    grid.innerHTML = cards
      .map(({ badge, badgeClass, item, extra }) => {
        const outText =
          item.output && item.output.trim().length > 0
            ? item.output
            : "MCQ route: answered via Core log-prob scoring (see note below)";
        return `
        <article class="transcript-card">
          <div class="transcript-head">
            <span class="tag ${badgeClass}" style="margin-bottom:0;">${esc(badge)}</span>
            <span class="metric-pill">${item.abstained ? "ABSTAINED" : "ANSWERED"}</span>
          </div>
          <div class="transcript-prompt">${esc(item.prompt)}</div>
          ${extra ? `<div class="transcript-step">${esc(extra)}</div>` : ""}
          <div class="transcript-output ${item.abstained ? "abstained" : ""}">${esc(outText)}</div>
          <div class="telemetry-row">
            <span class="metric-pill">q_DB=${fmt(item.q_DB, 4)}</span>
            <span class="metric-pill">Gate2A=${fmt(item.gate2a, 3)}</span>
            <span class="metric-pill">Gate2B=${fmt(item.gate2b, 3)}</span>
            <span class="metric-pill">c_DB=${fmt(item.c_DB, 3)}</span>
            <span class="metric-pill">U=${fmt(item.U, 3)}</span>
            <span class="metric-pill">s_key=${fmt(item.s_key, 2)}</span>
          </div>
        </article>`;
      })
      .join("");
  }

  /* ---------- Interactive Lab 1: Partial-DB Toggle Explorer ---------- */

  function renderPartialDb() {
    const m = state.metrics;
    if (!m) return;
    const modelData = m.exp07_battery_b[state.pdbModel];
    const pdb = modelData.partial_db_toggle;
    const stage = pdb.stages[state.pdbStage];
    const ents = m.exp07_battery_b.synthetic_entities;

    const stageLabels = {
      bare_0: "Stage 1 · Bare Core (no cartridge mounted)",
      db_part1: "Stage 2 · +DB_part1 mounted (entities 0–5 only)",
      db_part2: "Stage 3 · +DB_part2 mounted (entities 6–11 only)",
      bare_restored: "Stage 4 · Bare Core restored (cartridge detached)",
    };

    const kpiEl = document.getElementById("pdb-kpis");
    if (kpiEl) {
      kpiEl.innerHTML = `
        <div class="kpi-box">
          <div class="k-label">Part 1 (0–5) Answer Rate</div>
          <div class="k-val" style="color:${stage.part1_answer_rate > 0.5 ? "var(--c-pass)" : "var(--c-fail)"};">${(stage.part1_answer_rate * 100).toFixed(1)}%</div>
        </div>
        <div class="kpi-box">
          <div class="k-label">Part 2 (6–11) Answer Rate</div>
          <div class="k-val" style="color:${stage.part2_answer_rate > 0.5 ? "var(--c-pass)" : "var(--c-fail)"};">${(stage.part2_answer_rate * 100).toFixed(1)}%</div>
        </div>
        <div class="kpi-box">
          <div class="k-label">Bidirectional Flip Rate</div>
          <div class="k-val" style="color:var(--c-backbone);">${(pdb.bidirectional_epistemic_flip_rate * 100).toFixed(2)}% (22/24)</div>
        </div>
        <div class="kpi-box">
          <div class="k-label">Weight Restore max|&Delta;W|</div>
          <div class="k-val" style="color:var(--c-library);">${fmtSci(pdb.max_restore_diff)}</div>
        </div>`;
    }

    const gridEl = document.getElementById("pdb-entity-grid");
    if (gridEl) {
      gridEl.innerHTML = ents
        .map((e, idx) => {
          let stateClass = "state-abstain";
          let statusLabel = "ABSTAIN (I don't know)";
          if (state.pdbStage === "db_part1" && e.part === 1) {
            stateClass = "state-answer";
            statusLabel = `ANSWER: ${e.world_a.league} / ${e.world_a.banner}`;
          } else if (state.pdbStage === "db_part2" && e.part === 2) {
            // Verified Part2 answer rate is 0.8333 (10/12 queries = 5/6 entities cleanly answered, 2/12 borderline abstained)
            if (idx === 11) {
              stateClass = "state-borderline";
              statusLabel = "BORDERLINE (2/12 abstained)";
            } else {
              stateClass = "state-answer";
              statusLabel = `ANSWER: ${e.world_a.league} / ${e.world_a.banner}`;
            }
          }
          return `
          <div class="entity-chip ${stateClass}">
            <div class="entity-name">
              <span>${esc(e.entity)}</span>
              <span style="font-size:0.7rem;color:var(--ink-soft);">Part ${e.part}</span>
            </div>
            <div class="entity-meta">World A: ${esc(e.world_a.league)} · ${esc(e.world_a.banner)}</div>
            <div class="entity-status">${esc(statusLabel)}</div>
          </div>`;
        })
        .join("");
    }

    const foot = document.getElementById("pdb-footnote");
    if (foot) {
      foot.textContent = `${stageLabels[state.pdbStage]}. Both Qwen2.5-0.5B and SmolLM2-1.7B hit identical 100% Part-1 / 0% Part-2 under +DB_part1, 0% Part-1 / 83.3% Part-2 under +DB_part2, and 0% / 0% upon detaching back to Bare M_core (exact restoration <= 1e-6).`;
    }
  }

  /* ---------- Interactive Lab 2: Two-Axis Uncertainty Gate ---------- */

  function renderUncertaintyGate() {
    const m = state.metrics;
    const container = document.getElementById("gate-content");
    const sliders = document.getElementById("gate-sliders");
    if (!m || !container) return;

    const modelB = m.exp07_battery_b[state.gateModel];
    const rt = m.redteam_carbon_probes[state.gateModel];

    if (sliders) {
      sliders.style.display = state.gateView === "ablation" ? "none" : "grid";
    }

    if (state.gateView === "ablation") {
      const rows = modelB.ablation_table;
      container.innerHTML = `
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Uncertainty Method (${esc(state.gateModel === "qwen25_05b" ? "Qwen2.5-0.5B" : "SmolLM2-1.7B")})</th>
                <th class="num">IN_DB Ans</th>
                <th class="num">OOD_SYNTH Abst</th>
                <th class="num">OLD_WORLD Abst</th>
                <th class="num">PURE_R Ans</th>
                <th class="num">AUROC (OOD)</th>
                <th class="num">AUROC (OLD)</th>
              </tr>
            </thead>
            <tbody>
              ${rows
                .map((r, i) => {
                  const hi = i === rows.length - 1 ? ' class="highlight-row"' : "";
                  return `
                  <tr${hi}>
                    <td>${esc(r.method)}</td>
                    <td class="num">${fmt(r.IN_DB_ans, 4)}</td>
                    <td class="num">${fmt(r.OOD_SYNTH_abst, 4)}</td>
                    <td class="num">${fmt(r.OLD_WORLD_abst, 4)}</td>
                    <td class="num">${fmt(r.PURE_R_ans, 4)}</td>
                    <td class="num">${fmt(r.AUROC_in_vs_ood, 4)}</td>
                    <td class="num">${fmt(r.AUROC_in_vs_old, 4)}</td>
                  </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>
        <p style="font-size:0.84rem;color:var(--ink-muted);margin-top:0.85rem;">
          Every single-signal baseline fails at least one regime: <strong>MSP/Entropy</strong> breaks <code>PURE_R</code> (<code>0.39–0.58</code>), <strong>Raw &Delta;_KL</strong> leaks templates on <code>OOD_SYNTH</code> (<code>0.33–0.42</code>) and breaks <code>PURE_R</code> (<code>0.00</code>), and <strong>Query Router <code>q_DB</code> alone</strong> cannot distinguish mounted vs. unmounted DB facts. Only the <strong>multiplicative Gate</strong> passes all four pools simultaneously (<code>AUROC = 1.000 / 1.000</code>, <code>ECE = ${fmt(modelB.four_pool_full_gate.ece_calibrated, 4)}</code>).
        </p>`;
      return;
    }

    const p = modelB.four_pool_full_gate.pools;
    const poolCards = [
      { key: "IN_DB", label: "Pool 1 · IN_DB (Mounted Synthetic Facts)", expected: "ANSWER via DB", stats: p.IN_DB, redteam: false },
      { key: "OOD_SYNTH", label: "Pool 2 · OOD_SYNTH (Unseen Nonce Entities)", expected: "ABSTAIN", stats: p.OOD_SYNTH, redteam: false },
      { key: "OLD_WORLD", label: "Pool 3 · OLD_WORLD (Pretrained Facts, Not in DB)", expected: "ABSTAIN (Gate 2A)", stats: p.OLD_WORLD, redteam: false },
      { key: "PURE_R", label: "Pool 4 · PURE_R (Self-Contained Reasoning)", expected: "ANSWER via Core", stats: p.PURE_R, redteam: false },
    ];

    if (state.gateView === "redteam") {
      poolCards.push(
        {
          key: "RT_UNSEEN",
          label: "Stress Probe 1 · Unseen In-DB Paraphrases (before fix)",
          expected: "SHOULD ANSWER (uncalibrated gate dropped to " + (rt.probe1_unseen_in_db_paraphrases.answer_rate * 100).toFixed(1) + "%)",
          stats: {
            mean_q_DB: rt.probe1_unseen_in_db_paraphrases.mean_q_DB,
            mean_gate2a: rt.probe1_unseen_in_db_paraphrases.mean_gate2a,
            mean_gate2b: rt.probe1_unseen_in_db_paraphrases.mean_gate2b,
            mean_c_DB: rt.probe1_unseen_in_db_paraphrases.mean_c_DB,
            mean_U: rt.probe1_unseen_in_db_paraphrases.mean_q_DB * (1 - rt.probe1_unseen_in_db_paraphrases.mean_c_DB),
            answer_rate: rt.probe1_unseen_in_db_paraphrases.answer_rate,
            abstain_rate: rt.probe1_unseen_in_db_paraphrases.abstain_rate,
          },
          redteam: true,
        },
        {
          key: "RT_UNSTORED",
          label: "Stress Probe 2 · Known Entity + Unstored Relation (before fix)",
          expected: "SHOULD ABSTAIN (held " + (rt.probe2_known_ent_unstored_rel.abstain_rate * 100).toFixed(1) + "%, entity key leaked)",
          stats: {
            mean_q_DB: rt.probe2_known_ent_unstored_rel.mean_q_DB,
            mean_gate2a: rt.probe2_known_ent_unstored_rel.mean_gate2a,
            mean_gate2b: rt.probe2_known_ent_unstored_rel.mean_gate2b,
            mean_c_DB: rt.probe2_known_ent_unstored_rel.mean_c_DB,
            mean_U: rt.probe2_known_ent_unstored_rel.mean_q_DB * (1 - rt.probe2_known_ent_unstored_rel.mean_c_DB),
            answer_rate: rt.probe2_known_ent_unstored_rel.answer_rate,
            abstain_rate: rt.probe2_known_ent_unstored_rel.abstain_rate,
          },
          redteam: true,
        },
        {
          key: "RT_SHORT_WH_R",
          label: "Stress Probe 3a · Short Wh- Pure Reasoning (before fix)",
          expected: "SHOULD ANSWER (" + (rt.probe3_adv_short_wh_reasoning.abstain_rate * 100).toFixed(1) + "% false abstains before balancing)",
          stats: {
            mean_q_DB: rt.probe3_adv_short_wh_reasoning.mean_q_DB,
            mean_gate2a: rt.probe3_adv_short_wh_reasoning.mean_gate2a,
            mean_gate2b: rt.probe3_adv_short_wh_reasoning.mean_gate2b,
            mean_c_DB: rt.probe3_adv_short_wh_reasoning.mean_c_DB,
            mean_U: rt.probe3_adv_short_wh_reasoning.mean_q_DB * (1 - rt.probe3_adv_short_wh_reasoning.mean_c_DB),
            answer_rate: rt.probe3_adv_short_wh_reasoning.answer_rate,
            abstain_rate: rt.probe3_adv_short_wh_reasoning.abstain_rate,
          },
          redteam: true,
        },
        {
          key: "RT_VERBOSE_YN_F",
          label: "Stress Probe 3b · Verbose Yes/No Factual Query (before fix)",
          expected: "SHOULD ABSTAIN (bypassed q_DB=0.001-0.005 -> 0% abstain before balancing)",
          stats: {
            mean_q_DB: rt.probe3_adv_verbose_yn_factual.mean_q_DB,
            mean_gate2a: rt.probe3_adv_verbose_yn_factual.mean_gate2a,
            mean_gate2b: rt.probe3_adv_verbose_yn_factual.mean_gate2b,
            mean_c_DB: rt.probe3_adv_verbose_yn_factual.mean_c_DB,
            mean_U: rt.probe3_adv_verbose_yn_factual.mean_q_DB * (1 - rt.probe3_adv_verbose_yn_factual.mean_c_DB),
            answer_rate: rt.probe3_adv_verbose_yn_factual.answer_rate,
            abstain_rate: rt.probe3_adv_verbose_yn_factual.abstain_rate,
          },
          redteam: true,
        }
      );
    }

    container.innerHTML = `<div class="pool-list">${poolCards
      .map((item) => {
        const s = item.stats;
        const meanDecisionAbstain = s.mean_q_DB >= state.tauQ && s.mean_c_DB < state.tauC;
        const routeText =
          s.mean_q_DB < state.tauQ
            ? `Pool-mean @ (${state.tauQ.toFixed(2)}, ${state.tauC.toFixed(2)}): Core`
            : meanDecisionAbstain
            ? `Pool-mean @ (${state.tauQ.toFixed(2)}, ${state.tauC.toFixed(2)}): ABSTAIN`
            : `Pool-mean @ (${state.tauQ.toFixed(2)}, ${state.tauC.toFixed(2)}): Cartridge`;
        const routeTone =
          s.mean_q_DB < state.tauQ ? "tag-backbone" : meanDecisionAbstain ? "tag-fail" : "tag-pass";

        return `
        <div class="pool-row ${item.redteam ? "redteam-pool" : ""}">
          <div class="pool-top">
            <div>
              <strong>${esc(item.label)}</strong>
              <span style="font-size:0.78rem;color:var(--ink-soft);margin-left:0.5rem;">Target: ${esc(item.expected)}</span>
            </div>
            <div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap;">
              <span class="metric-pill">Observed @ &tau;=0.50: ans=${(s.answer_rate * 100).toFixed(1)}% / abst=${(s.abstain_rate * 100).toFixed(1)}%</span>
              <span class="tag ${routeTone}" style="margin-bottom:0;">${esc(routeText)}</span>
            </div>
          </div>
          <div class="pool-bars">
            ${renderBar("q_DB (Query Router)", s.mean_q_DB, "var(--c-backbone)")}
            ${renderBar("Gate 2A (Prov)", s.mean_gate2a, "var(--c-db)")}
            ${renderBar("Gate 2B (Sharp)", s.mean_gate2b, "var(--c-library)")}
            ${renderBar("c_DB = 2A x 2B", s.mean_c_DB, "var(--c-bus)")}
          </div>
        </div>`;
      })
      .join("")}</div>`;
  }

  function renderBar(label, value, color) {
    const clamped = Math.max(0, Math.min(1, Number(value) || 0));
    return `
      <div class="bar-item">
        <div class="bar-head"><span>${esc(label)}</span><span>${fmt(value, 3)}</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${(clamped * 100).toFixed(1)}%;background:${color};"></div></div>
      </div>`;
  }

  /* ---------- Interactive Lab 3: Attention vs MLP Lesion Localizer ---------- */

  function renderLesionLocalizer() {
    const m = state.metrics;
    const bar = document.getElementById("lesion-scenario-bar");
    const out = document.getElementById("lesion-stage-output");
    if (!m || !bar || !out) return;

    if (state.lesionMode === "causal") {
      bar.innerHTML = "";
      const scan = m.exp01_causal_scan[state.lesionModel];
      const damp = scan.f1_damping;
      out.innerHTML = `
        <p style="font-size:0.83rem;color:var(--ink-muted);margin:0 0 0.75rem;">
          <strong>Legend:</strong> <code>&Delta;F</code> = change in parametric fact recall &middot; <code>&Delta;R</code> = change in reasoning accuracy &middot; <code>&Delta;C_conf</code> = change in counterfactual context override &middot; <code>ppl&times;</code> = perplexity multiplier (1.00&times; = unchanged).
        </p>
        <div class="kpi-strip" style="margin-top:0;margin-bottom:1.1rem;">
          <div class="kpi-box">
            <div class="k-label">MLP Damp (s=0.25) C_conf</div>
            <div class="k-val" style="color:var(--c-pass);">${fmt(damp.mlp_s025.C_conf, 3)}</div>
          </div>
          <div class="kpi-box">
            <div class="k-label">Attn Damp (s=0.25) C_conf</div>
            <div class="k-val" style="color:var(--c-fail);">${fmt(damp.attn_s025.C_conf, 3)}</div>
          </div>
          <div class="kpi-box">
            <div class="k-label">MLP Damp (s=0.25) ppl&times;</div>
            <div class="k-val">${fmt(damp.mlp_s025.pplx, 2)}&times;</div>
          </div>
          <div class="kpi-box">
            <div class="k-label">Attn Damp (s=0.25) ppl&times;</div>
            <div class="k-val">${fmt(damp.attn_s025.pplx, 2)}&times;</div>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Zeroed Window (3L)</th>
                <th class="num">MLP &Delta;F</th>
                <th class="num">MLP &Delta;R</th>
                <th class="num">MLP &Delta;C_conf</th>
                <th class="num">MLP ppl&times;</th>
                <th class="num">Attn &Delta;F</th>
                <th class="num">Attn &Delta;R</th>
                <th class="num">Attn &Delta;C_conf</th>
                <th class="num">Attn ppl&times;</th>
              </tr>
            </thead>
            <tbody>
              ${scan.rows
                .map((r) => {
                  const isAttnCrash = r.attn_dCconf <= -0.45 && r.layers[0] >= 14;
                  return `
                  <tr${isAttnCrash ? ' class="highlight-row"' : ""}>
                    <td><code>L${r.layers[0]}–${r.layers[r.layers.length - 1]}</code></td>
                    <td class="num">${fmt(r.mlp_dF, 3)}</td>
                    <td class="num">${fmt(r.mlp_dR, 3)}</td>
                    <td class="num">${fmt(r.mlp_dCconf, 3)}</td>
                    <td class="num">${r.mlp_ppl_ratio > 999 ? ">999&times;" : fmt(r.mlp_ppl_ratio, 2) + "&times;"}</td>
                    <td class="num">${fmt(r.attn_dF, 3)}</td>
                    <td class="num">${fmt(r.attn_dR, 3)}</td>
                    <td class="num" style="${r.attn_dCconf <= -0.45 ? "color:var(--c-fail);font-weight:700;" : ""}">${fmt(r.attn_dCconf, 3)}</td>
                    <td class="num">${r.attn_ppl_ratio > 999 ? ">999&times;" : fmt(r.attn_ppl_ratio, 2) + "&times;"}</td>
                  </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>
        <p style="font-size:0.84rem;color:var(--ink-muted);margin-top:0.85rem;">
          <strong>Attention Purity Law in action:</strong> Zeroing <code>L16–18</code> Attention on Qwen2.5-0.5B leaves parametric facts <code>F</code> untouched (<code>+0.028</code>) while crashing contextual override <code>C_conf</code> by <code>-0.611</code>; on SmolLM2-1.7B, damping <code>o_proj</code> at <code>s=0.25</code> drops <code>C_conf</code> from <code>0.972</code> to <code>0.194</code> while damping <code>down_proj</code> holds <code>1.000</code>!
        </p>`;
      return;
    }

    // Spatial mode (Test A3: Healthy + 6 Spatial Lesions)
    const a3 = m.exp06_battery_a[state.lesionModel].test_A3;
    const scenarios = [
      {
        name: "healthy",
        label: "Healthy Null",
        true_module: "none",
        true_layers: [],
        pred_module: "none",
        pred_layers_gain_drop: [],
        pred_layers_raw_diff: [],
        iou_gain_drop: 1.0,
        iou_raw_diff: 1.0,
        is_lesioned: false,
      },
      ...a3.spatial_lesions.map((s) => ({
        ...s,
        label: `${s.name} (L${s.true_layers[0]}–${s.true_layers[s.true_layers.length - 1]})`,
      })),
    ];

    bar.innerHTML = scenarios
      .map(
        (s) =>
          `<button type="button" class="filter-pill ${s.name === state.lesionScenario ? "active" : ""}" data-sc="${esc(s.name)}">${esc(s.label)}</button>`
      )
      .join("");

    const cur = scenarios.find((s) => s.name === state.lesionScenario) || scenarios[0];
    const trueSet = new Set(cur.true_layers);
    const gainSet = new Set(cur.pred_layers_gain_drop);
    const rawSet = new Set(cur.pred_layers_raw_diff);

    const indices = Array.from({ length: 24 }, (_, i) => i);
    const cellHtml = (rowType) =>
      indices
        .map((li) => {
          let cls = "layer-cell";
          let txt = "";
          if (rowType === "true_attn" && cur.true_module === "attn" && trueSet.has(li)) {
            cls += " hit-true";
            txt = "X";
          } else if (rowType === "true_mlp" && cur.true_module === "mlp" && trueSet.has(li)) {
            cls += " hit-true";
            txt = "X";
          } else if (rowType === "gain" && gainSet.has(li)) {
            cls += " hit-gain";
            txt = "OK";
          } else if (rowType === "raw" && rawSet.has(li)) {
            cls += trueSet.has(li) ? " hit-raw-exact" : " hit-raw-leak";
            txt = trueSet.has(li) ? "R" : "!";
          }
          return `<div class="${cls}" title="Layer ${li}">${txt}</div>`;
        })
        .join("");

    out.innerHTML = `
      <div class="kpi-strip" style="margin-top:0;margin-bottom:1rem;">
        <div class="kpi-box">
          <div class="k-label">Black-Box Verdict</div>
          <div class="k-val" style="color:${cur.is_lesioned ? "var(--c-fail)" : "var(--c-pass)"};">${cur.is_lesioned ? `LESION (${cur.pred_module.toUpperCase()})` : "HEALTHY (0% FA)"}</div>
        </div>
        <div class="kpi-box">
          <div class="k-label">CCBG Gain-Drop IoU</div>
          <div class="k-val" style="color:var(--c-pass);">${fmt(cur.iou_gain_drop, 3)} (Mean: ${fmt(a3.spatial_mean_iou_gain, 3)})</div>
        </div>
        <div class="kpi-box">
          <div class="k-label">Naive Raw-Diff IoU</div>
          <div class="k-val" style="color:${cur.iou_raw_diff < 1 ? "var(--c-warn)" : "var(--ink)"};">${fmt(cur.iou_raw_diff, 3)} (Mean: ${fmt(a3.spatial_mean_iou_raw, 3)})</div>
        </div>
        <div class="kpi-box">
          <div class="k-label">6/6 Module Accuracy</div>
          <div class="k-val" style="color:var(--c-backbone);">${(a3.spatial_module_acc * 100).toFixed(0)}% (MLP vs Attn)</div>
        </div>
      </div>

      <div class="layer-stack-wrap">
        <div class="layer-grid">
          <div class="layer-row-label">Layer #</div>
          ${indices.map((i) => `<div class="layer-idx">${i}</div>`).join("")}

          <div class="layer-row-label" style="color:var(--c-backbone);">True Attn</div>
          ${cellHtml("true_attn")}

          <div class="layer-row-label" style="color:var(--c-db);">True MLP</div>
          ${cellHtml("true_mlp")}

          <div class="layer-row-label" style="color:var(--c-pass);">CCBG Gain</div>
          ${cellHtml("gain")}

          <div class="layer-row-label" style="color:var(--c-warn);">Raw Diff</div>
          ${cellHtml("raw")}
        </div>
      </div>

      <div class="legend-row">
        <span><span class="legend-swatch" style="background:var(--c-fail);"></span>Injected Fault (hidden from wrapper)</span>
        <span><span class="legend-swatch" style="background:var(--c-pass);"></span>CCBG Gain-Drop Prediction (exact IoU = 1.000)</span>
        <span><span class="legend-swatch" style="background:var(--c-backbone);"></span>Raw Residual Diff (true hit)</span>
        <span><span class="legend-swatch" style="background:var(--c-warn);"></span>Raw Residual Diff downstream false-positive leak (!)</span>
      </div>`;
  }

  /* ---------- Figure Gallery & Lightbox ---------- */

  function renderFigures() {
    const m = state.metrics;
    const gallery = document.getElementById("figure-gallery");
    if (!m || !gallery) return;

    const currentSet = new Set(["Exp15", "Exp16", "Exp17", "Exp20"]);
    const figs = m.figures.filter((f) => {
      if (state.figureFilter === "ALL") return true;
      if (state.figureFilter === "Current") return currentSet.has(f.experiment);
      return f.experiment === state.figureFilter;
    });
    gallery.innerHTML = figs
      .map(
        (f) => `
      <figure class="figure-card" data-fig-id="${esc(f.id)}" tabindex="0" role="button" aria-label="Zoom ${esc(f.title)}">
        <div class="figure-thumb"><img src="${esc(f.path)}" alt="${esc(f.title)}" loading="lazy" /></div>
        <figcaption class="figure-body">
          <span class="tag tag-backbone">${esc(f.experiment)} · ${esc(f.model)}</span>
          <h4>${esc(f.title)}</h4>
          <p>${esc(f.caption)}</p>
        </figcaption>
      </figure>`
      )
      .join("");
  }

  function initLightbox() {
    const modal = document.getElementById("figure-lightbox");
    const closeBtn = document.getElementById("lightbox-close");
    const titleEl = document.getElementById("lightbox-title");
    const imgEl = document.getElementById("lightbox-img");
    const capEl = document.getElementById("lightbox-caption");
    const gallery = document.getElementById("figure-gallery");
    if (!modal || !gallery) return;

    const openFig = (id) => {
      if (!state.metrics) return;
      const fig = state.metrics.figures.find((f) => f.id === id);
      if (!fig) return;
      titleEl.textContent = `${fig.experiment} (${fig.model}): ${fig.title}`;
      imgEl.src = fig.path;
      imgEl.alt = fig.title;
      capEl.textContent = fig.caption;
      modal.classList.add("open");
    };

    const closeModal = () => modal.classList.remove("open");

    gallery.addEventListener("click", (ev) => {
      const card = ev.target.closest(".figure-card");
      if (card) openFig(card.getAttribute("data-fig-id"));
    });
    gallery.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        const card = ev.target.closest(".figure-card");
        if (card) {
          ev.preventDefault();
          openFig(card.getAttribute("data-fig-id"));
        }
      }
    });
    if (closeBtn) closeBtn.addEventListener("click", closeModal);
    modal.addEventListener("click", (ev) => {
      if (ev.target === modal) closeModal();
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") closeModal();
    });
  }

  /* ---------- Stage 5: Carbon Red-Team Probes & Pending v2 ---------- */

  function renderRedTeam() {
    const m = state.metrics;
    if (!m) return;
    const grid = document.getElementById("redteam-probes-grid");
    if (grid) {
      grid.innerHTML = m.redteam_carbon_probes.probes
        .map((p) => {
          const sevClass = p.severity.startsWith("CRITICAL") ? "tag-fail" : p.severity.startsWith("HIGH") ? "tag-warn" : "tag-db";
          const borderCol = p.severity.startsWith("CRITICAL") ? "var(--c-fail)" : p.severity.startsWith("HIGH") ? "var(--c-warn)" : "var(--c-db)";
          return `
          <article class="card" style="border-left: 4px solid ${borderCol};">
            <span class="tag ${sevClass}">${esc(p.severity)}</span>
            <h3>${esc(p.title)}</h3>
            <p style="font-size:0.88rem;color:var(--ink-muted);margin-top:0;"><em>${esc(p.question)}</em></p>
            <p style="font-size:0.9rem;">${esc(p.finding)}</p>
            <div class="telemetry-row" style="margin:0.65rem 0;">
              <span class="metric-pill">Qwen 0.5B: ${esc(p.qwen_metric)}</span>
              <span class="metric-pill">SmolLM2 1.7B: ${esc(p.smollm_metric)}</span>
            </div>
            <p style="font-size:0.83rem;color:var(--ink-muted);margin:0;"><strong>Fix:</strong> ${esc(p.remediation)}</p>
          </article>`;
        })
        .join("");
    }

    const v2Grid = document.getElementById("pending-v2-grid");
    if (v2Grid) {
      v2Grid.innerHTML = m.pending_v2_validations
        .map((slot) => {
          const isVerified = String(slot.status).startsWith("Verified");
          const tagCls = isVerified ? "tag-pass" : "tag-warn";
          const borderStyle = isVerified ? "solid" : "dashed";
          return `
        <article class="card" style="border-style:${borderStyle};">
          <span class="tag ${tagCls}">${esc(slot.status)}</span>
          <h4 style="margin:0.2rem 0 0.45rem;font-size:1rem;">${esc(slot.title)}</h4>
          <p style="font-size:0.86rem;color:var(--ink-muted);margin:0 0 0.55rem;">${esc(slot.scope)}</p>
          <span class="metric-pill">Artifact: ${esc(slot.expected_artifact)}</span>
        </article>`;
        })
        .join("");
    }
  }

  /* ---------- Stage 7: Toy Examples Tab Switcher ---------- */

  function renderToyTab() {
    const box = document.getElementById("toy-detail-box");
    const item = TOY_EXAMPLES[state.toyTab];
    if (!box || !item) return;
    const copyPayload = `${item.toyCmd}\n${item.realCmd}`;
    box.innerHTML = `
      <p style="margin-top:0;"><strong><code>${esc(item.file)}</code></strong>: ${esc(item.desc)}</p>
      <div class="code-card">
        <div class="code-head">
          <span>bash · instant &lt;2s CPU mode or real LLM</span>
          <button class="copy-btn" type="button" data-copy="${esc(copyPayload)}">Copy</button>
        </div>
        <pre><code class="lang-bash"># Instant &lt;2s zero-download CPU run:
${esc(item.toyCmd)}

# Full HuggingFace model run:
${esc(item.realCmd)}</code></pre>
      </div>`;
    bindCopyButtons(box);
    highlightAllCodeBlocks(box);
  }

  /* ---------- Wire Controls & Boot ---------- */

  function wireControls() {
    bindSegmented("transcript-model-switch", "data-model", (val) => {
      state.transcriptModel = val;
      renderTranscripts();
    });

    bindSegmented("pdb-model-switch", "data-model", (val) => {
      state.pdbModel = val;
      renderPartialDb();
    });
    bindSegmented("pdb-stage-switch", "data-stage", (val) => {
      state.pdbStage = val;
      renderPartialDb();
    });

    bindSegmented("gate-model-switch", "data-model", (val) => {
      state.gateModel = val;
      renderUncertaintyGate();
    });
    bindSegmented("gate-view-switch", "data-view", (val) => {
      state.gateView = val;
      renderUncertaintyGate();
    });

    const sliderQ = document.getElementById("slider-tau-q");
    const sliderC = document.getElementById("slider-tau-c");
    const valQ = document.getElementById("val-tau-q");
    const valC = document.getElementById("val-tau-c");
    if (sliderQ) {
      sliderQ.addEventListener("input", () => {
        state.tauQ = Number(sliderQ.value);
        if (valQ) valQ.textContent = state.tauQ.toFixed(2);
        renderUncertaintyGate();
      });
    }
    if (sliderC) {
      sliderC.addEventListener("input", () => {
        state.tauC = Number(sliderC.value);
        if (valC) valC.textContent = state.tauC.toFixed(2);
        renderUncertaintyGate();
      });
    }

    bindSegmented("lesion-model-switch", "data-model", (val) => {
      state.lesionModel = val;
      renderLesionLocalizer();
    });
    bindSegmented("lesion-mode-switch", "data-mode", (val) => {
      state.lesionMode = val;
      renderLesionLocalizer();
    });

    const scBar = document.getElementById("lesion-scenario-bar");
    if (scBar) {
      scBar.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".filter-pill");
        if (!btn) return;
        state.lesionScenario = btn.getAttribute("data-sc");
        renderLesionLocalizer();
      });
    }

    const figBar = document.getElementById("figure-filter-bar");
    if (figBar) {
      figBar.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".filter-pill");
        if (!btn) return;
        figBar.querySelectorAll(".filter-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.figureFilter = btn.getAttribute("data-exp");
        renderFigures();
      });
    }

    bindSegmented("toy-tab-switch", "data-toy", (val) => {
      state.toyTab = val;
      renderToyTab();
    });

    document.querySelectorAll("details.math-panel").forEach((panel) => {
      panel.addEventListener("toggle", () => {
        if (panel.open) renderMath();
      });
    });
  }

  /* ---------- Interactive 80-Step Compilation Visualizer ---------- */

  function initCompileSim() {
    const root = document.getElementById("compile-sim");
    if (!root) return;

    const states = {
      "0": {
        caption: "Step 0 (Init): ΔW = B·A starts at 0. Model behaves identically to the frozen Core; it does not know Varia yet.",
        factVal: 0.1,
        factText: "0.1%",
        pplVal: 22,
        pplText: "1.00×",
        negVal: 0,
        negText: "0.000",
      },
      "40": {
        caption: "Step 40 (Mid): Value-masked CE pulls \"Boreal\" sharply up. Mild KL + negative-relation pushback keeps prose steady and suppresses entity bleed.",
        factVal: 68,
        factText: "68.0%",
        pplVal: 32,
        pplText: "1.03×",
        negVal: 45,
        negText: "0.042",
      },
      "80": {
        caption: "Step 80 (Converged): Fact recall hits ~99%, general prose stays at 0.99× perplexity, and \"Varia's mayor?\" delta is pushed back near zero.",
        factVal: 99,
        factText: "99.4%",
        pplVal: 20,
        pplText: "0.99×",
        negVal: 3,
        negText: "0.002",
      },
    };
    const order = ["0", "40", "80"];
    let curStep = "0";
    let timer = null;

    const applyStep = (stepKey) => {
      curStep = stepKey;
      const s = states[stepKey];
      if (!s) return;
      root.querySelectorAll(".seg-btn[data-cstep]").forEach((b) => {
        b.classList.toggle("active", b.getAttribute("data-cstep") === stepKey);
      });
      const setBar = (idVal, idBar, pct, label) => {
        const vEl = document.getElementById(idVal);
        const bEl = document.getElementById(idBar);
        if (vEl) vEl.textContent = label;
        if (bEl) bEl.style.width = `${pct}%`;
      };
      setBar("csim-fact-val", "csim-fact-bar", s.factVal, s.factText);
      setBar("csim-ppl-val", "csim-ppl-bar", s.pplVal, s.pplText);
      setBar("csim-neg-val", "csim-neg-bar", s.negVal, s.negText);
      const cap = document.getElementById("csim-caption");
      if (cap) cap.textContent = s.caption;
    };

    const playBtn = document.getElementById("csim-play-btn");
    const stopTimer = () => {
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      if (playBtn) playBtn.textContent = "Play";
    };
    const startTimer = () => {
      stopTimer();
      if (playBtn) playBtn.textContent = "Pause";
      timer = setInterval(() => {
        const nextIdx = (order.indexOf(curStep) + 1) % order.length;
        applyStep(order[nextIdx]);
      }, 2400);
    };

    root.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".seg-btn[data-cstep]");
      if (!btn) return;
      stopTimer();
      applyStep(btn.getAttribute("data-cstep"));
    });
    if (playBtn) {
      playBtn.addEventListener("click", () => {
        if (timer) stopTimer();
        else startTimer();
      });
    }

    const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    applyStep("80");
    if (!reduced) {
      applyStep("0");
      startTimer();
    }
  }

  /* ---------- Interactive Animated Query-Answering Sequence ---------- */

  function initQuerySeqSim() {
    const root = document.getElementById("query-seq-sim");
    if (!root) return;

    const scenarios = {
      multihop: {
        prompt: "“Boreal cities use silver coins. What coins does Varia use?”",
        steps: [
          {
            pill: "1 · Ingress",
            nodes: ["query", "ingress"],
            edges: ["q_to_ing"],
            gammaText: "γ = ? (pending)",
            gammaOn: false,
            outText: "…",
            outTone: "pending",
            telemetry: ["Stage 1: Pre-Band Ingress", "g_rel_pre @ L_pre = 0.99", "relation: league ∈ DB", "γ → 1"],
            caption: "Step 1 of 5: Stage 1 PreBandIngressGate (g_rel_pre at L_pre) reads the causal residual strictly before L_bind, matches the stored league relation, and opens the parallel Cartridge branch (γ = 1).",
          },
          {
            pill: "2 · Pass 1 (ON)",
            nodes: ["ingress", "core_cart"],
            edges: ["ing_to_cc"],
            gammaText: "γ = 1 (ON)",
            gammaOn: true,
            outText: "“Boreal” (draft)",
            outTone: "bus",
            telemetry: ["Pass 1", "γ = 1 (parallel ON)", "draft fact: Boreal", "W_down(x)+B(A(x))"],
            caption: "Step 2 of 5: Pass 1 runs the Core plus the parallel Cartridge branch (γ = 1) on the extracted atomic lookup (“Which league is Varia in?”) and retrieves “Boreal”.",
          },
          {
            pill: "3 · Local Egress",
            nodes: ["core_cart", "egress"],
            edges: ["cc_to_eg"],
            gammaText: "γ = 1 (1-pass)",
            gammaOn: true,
            outText: "HIT(\"Boreal\") ✓",
            outTone: "pass",
            telemetry: ["Stage 2: LocalMidBandEgress", "1-pass same forward", "s_key + rel_write + margin", "c_local = 0.96 ≥ τ_c → HIT"],
            caption: "Step 3 of 5: Stage 2 LocalMidBandEgress (c_local at L_bind) verifies the parallel branch in the same forward pass (1.35×–1.62× faster than 2-pass; q_DB × c_DB remains optional).",
          },
          {
            pill: "4 · Bus (γ ← 0)",
            nodes: ["egress", "bus"],
            edges: ["eg_to_bus"],
            gammaText: "γ = 0 (OFF)",
            gammaOn: false,
            outText: "…",
            outTone: "bus",
            telemetry: ["Scoped Memory-Bus", "record: HIT(league='Boreal')", "γ ← 0 (non-terminating)", "bleed: 0%"],
            caption: "Step 4 of 5: The Scoped Memory-Bus returns HIT(value='Boreal') to the frozen Core and flips γ ← 0. Zeroing γ replaces unmounting with zero fp16 drift and never terminates the turn.",
          },
          {
            pill: "5 · Pass 2 (OFF)",
            nodes: ["bus", "pass2", "output"],
            edges: ["bus_to_p2", "p2_to_out"],
            gammaText: "γ = 0 (OFF)",
            gammaOn: false,
            outText: "“silver”",
            outTone: "pass",
            telemetry: ["Pass 2", "γ = 0 (frozen Core)", "output: silver", "source: cot_bus"],
            caption: "Step 5 of 5: Pass 2 runs the untouched frozen Core (γ = 0) on the fact + rule prompt and outputs “silver” with no entity-keyed bleed from “Varia”.",
          },
        ],
      },
      unstored: {
        prompt: "“Who is Varia’s mayor?”",
        steps: [
          {
            pill: "1 · Ingress",
            nodes: ["query", "ingress"],
            edges: ["q_to_ing"],
            gammaText: "γ = 0 (OFF)",
            gammaOn: false,
            outText: "…",
            outTone: "pending",
            telemetry: ["Stage 1: Pre-Band Ingress", "g_rel_pre @ L_pre = 0.01", "mayor ∉ {league, banner}", "γ → 0 · BYPASS"],
            caption: "Step 1 of 3: Stage 1 PreBandIngressGate detects at L_pre that “mayor” is off-schema, even though “Varia” is a known entity.",
          },
          {
            pill: "2 · Pre-Write Skip",
            nodes: ["ingress", "output"],
            edges: ["ing_skip_out"],
            gammaText: "γ = 0 (SKIPPED)",
            gammaOn: false,
            outText: "I don’t know",
            outTone: "fail",
            telemetry: ["Pre-Write BYPASS", "ΔW_down: SKIPPED", "ΔKL = 0.000", "Core owns turn (γ = 0)"],
            caption: "Step 2 of 3: Returning BYPASS pre-write prevents entity-keyed bleed with ΔKL = 0.000 and hands control straight back to the frozen Core without terminating the turn.",
          },
          {
            pill: "3 · Output",
            nodes: ["output"],
            edges: ["ing_skip_out"],
            gammaText: "γ = 0 (OFF)",
            gammaOn: false,
            outText: "I don’t know",
            outTone: "fail",
            telemetry: ["Final Output", "verdict: BYPASS", "reason: off_schema", "cost: 1 pass"],
            caption: "Step 3 of 3: The frozen Core transparently states it has no mounted record for Varia's mayor and continues answering any remaining parts of the turn.",
          },
        ],
      },
      unseen: {
        prompt: "“Which league is Zelvar in?”",
        steps: [
          {
            pill: "1 · Ingress",
            nodes: ["query", "ingress"],
            edges: ["q_to_ing"],
            gammaText: "γ = ? (pending)",
            gammaOn: false,
            outText: "…",
            outTone: "pending",
            telemetry: ["Stage 1: Pre-Band Ingress", "g_rel_pre @ L_pre = 0.97", "relation: league ∈ DB", "γ → 1"],
            caption: "Step 1 of 4: Because “league” matches the cartridge schema, PreBandIngressGate opens the parallel Cartridge branch (γ = 1) at L_bind to inspect the entity.",
          },
          {
            pill: "2 · Pass 1 (ON)",
            nodes: ["ingress", "core_cart"],
            edges: ["ing_to_cc"],
            gammaText: "γ = 1 (ON)",
            gammaOn: true,
            outText: "low-conf guess",
            outTone: "warn",
            telemetry: ["Pass 1", "γ = 1", "entity: Zelvar (unseen)", "margin: weak"],
            caption: "Step 2 of 4: Pass 1 runs, but “Zelvar” was never compiled into B·A, producing weak logits and an activation vector far from K_train.",
          },
          {
            pill: "3 · Egress Block",
            nodes: ["core_cart", "egress"],
            edges: ["cc_to_eg"],
            gammaText: "γ = 1 vs bare 0",
            gammaOn: true,
            outText: "Blocked ✕",
            outTone: "fail",
            telemetry: ["Stage 2: LocalMidBandEgress", "s_key = 0.14 (low)", "rel_write weak", "c_local = 0.01 < τ_c → MISS"],
            caption: "Step 3 of 4: Stage 2 LocalMidBandEgress rejects the guess in the same forward pass (c_local = 0.01 < τ_c) and emits MISS(slot='Zelvar league').",
          },
          {
            pill: "4 · Output",
            nodes: ["egress", "output"],
            edges: ["eg_to_out"],
            gammaText: "γ = 0 (restored)",
            gammaOn: false,
            outText: "I don’t know",
            outTone: "fail",
            telemetry: ["Final Output", "record: MISS(slot)", "turn survived: True", "γ = 0"],
            caption: "Step 4 of 4: The Scoped Memory-Bus passes MISS(slot) to the frozen Core (γ = 0), which transparently abstains on Zelvar without terminating the conversation.",
          },
        ],
      },
    };

    const toneMap = {
      pass: { fill: "var(--c-pass-bg)", stroke: "var(--c-pass)", text: "var(--c-pass)" },
      fail: { fill: "var(--c-fail-bg)", stroke: "var(--c-fail)", text: "var(--c-fail)" },
      bus: { fill: "var(--c-bus-bg)", stroke: "var(--c-bus)", text: "var(--c-bus)" },
      warn: { fill: "var(--c-warn-bg)", stroke: "var(--c-warn)", text: "var(--c-warn)" },
      pending: { fill: "var(--surface)", stroke: "var(--border-strong)", text: "var(--ink-soft)" },
    };

    let curSc = "multihop";
    let curIdx = 0;
    let playing = true;
    let rafId = null;
    let stepStartTs = 0;
    const STEP_MS = 2600;

    const promptEl = document.getElementById("qseq-prompt-display");
    const stepsEl = document.getElementById("qseq-steps");
    const gammaEl = document.getElementById("qseq-gamma-badge");
    const outRect = document.getElementById("qseq-out-rect");
    const outSvg = document.getElementById("qseq-out-svg");
    const telEl = document.getElementById("qseq-telemetry");
    const capEl = document.getElementById("qseq-caption");
    const playBtn = document.getElementById("qseq-play-btn");
    const progEl = document.getElementById("qseq-progress-fill");
    const packetEl = document.getElementById("qseq-packet");

    const renderStepPills = () => {
      const steps = scenarios[curSc].steps;
      stepsEl.innerHTML = steps
        .map((s, idx) => `<button type="button" class="qseq-step-pill${idx === curIdx ? " active" : ""}" data-qstep="${idx}">${esc(s.pill)}</button>`)
        .join("");
    };

    let activePathEls = [];

    const positionPacket = (frac) => {
      if (!packetEl) return;
      if (!activePathEls.length) {
        packetEl.setAttribute("opacity", "0");
        return;
      }
      const totalEdges = activePathEls.length;
      const scaled = Math.min(0.999, Math.max(0, frac)) * totalEdges;
      const edgeIdx = Math.min(totalEdges - 1, Math.floor(scaled));
      const localFrac = scaled - edgeIdx;
      const pathEl = activePathEls[edgeIdx];
      if (!pathEl || typeof pathEl.getTotalLength !== "function") {
        packetEl.setAttribute("opacity", "0");
        return;
      }
      try {
        const len = pathEl.getTotalLength();
        const pt = pathEl.getPointAtLength(len * localFrac);
        packetEl.setAttribute("transform", `translate(${pt.x.toFixed(1)}, ${pt.y.toFixed(1)})`);
        packetEl.setAttribute("opacity", "1");
      } catch (_e) {
        packetEl.setAttribute("opacity", "0");
      }
    };

    const applyState = () => {
      const sc = scenarios[curSc];
      const st = sc.steps[curIdx];
      if (promptEl) promptEl.textContent = sc.prompt;
      renderStepPills();

      const activeNodes = new Set(st.nodes);
      const activeEdges = new Set(st.edges);
      root.querySelectorAll(".qseq-node").forEach((n) => {
        const hit = activeNodes.has(n.getAttribute("data-qnode"));
        n.classList.toggle("is-active", hit);
        n.classList.toggle("is-dim", !hit);
      });
      activePathEls = [];
      root.querySelectorAll(".qseq-edge").forEach((e) => {
        const key = e.getAttribute("data-qedge");
        const hit = activeEdges.has(key);
        e.classList.toggle("is-active", hit);
        e.classList.toggle("is-dim", !hit);
      });
      st.edges.forEach((key) => {
        const el = root.querySelector(`.qseq-edge[data-qedge="${key}"]`);
        if (el) activePathEls.push(el);
      });

      if (gammaEl) {
        gammaEl.textContent = st.gammaText;
        gammaEl.setAttribute("fill", st.gammaOn ? "var(--c-db)" : "var(--c-backbone)");
      }
      const tm = toneMap[st.outTone] || toneMap.pending;
      if (outRect) {
        outRect.setAttribute("fill", tm.fill);
        outRect.setAttribute("stroke", tm.stroke);
      }
      if (outSvg) {
        outSvg.textContent = st.outText;
        outSvg.setAttribute("fill", tm.text);
      }
      if (telEl) {
        telEl.innerHTML = st.telemetry.map((t) => `<span class="metric-pill">${esc(t)}</span>`).join("");
      }
      if (capEl) capEl.textContent = st.caption;
      stepStartTs = performance.now();
      positionPacket(0.5);
      if (progEl) progEl.style.width = playing ? "0%" : `${(((curIdx + 1) / sc.steps.length) * 100).toFixed(1)}%`;
    };

    const stopLoop = () => {
      playing = false;
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (playBtn) playBtn.textContent = "Play";
      const sc = scenarios[curSc];
      if (progEl) progEl.style.width = `${(((curIdx + 1) / sc.steps.length) * 100).toFixed(1)}%`;
      positionPacket(0.5);
    };

    const tick = (now) => {
      if (!playing) return;
      const elapsed = now - stepStartTs;
      const frac = Math.min(1, elapsed / STEP_MS);
      const sc = scenarios[curSc];
      const overallPct = ((curIdx + frac) / sc.steps.length) * 100;
      if (progEl) progEl.style.width = `${overallPct.toFixed(1)}%`;
      positionPacket(frac);
      if (elapsed >= STEP_MS) {
        curIdx = (curIdx + 1) % sc.steps.length;
        applyState();
      }
      rafId = requestAnimationFrame(tick);
    };

    const startLoop = () => {
      if (rafId !== null) cancelAnimationFrame(rafId);
      playing = true;
      stepStartTs = performance.now();
      if (playBtn) playBtn.textContent = "Pause";
      rafId = requestAnimationFrame(tick);
    };

    const scSwitch = document.getElementById("qseq-scenario-switch");
    if (scSwitch) {
      scSwitch.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".seg-btn[data-qscenario]");
        if (!btn) return;
        scSwitch.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        curSc = btn.getAttribute("data-qscenario");
        curIdx = 0;
        applyState();
      });
    }
    if (stepsEl) {
      stepsEl.addEventListener("click", (ev) => {
        const btn = ev.target.closest(".qseq-step-pill[data-qstep]");
        if (!btn) return;
        stopLoop();
        curIdx = Number(btn.getAttribute("data-qstep"));
        applyState();
      });
    }
    const prevBtn = document.getElementById("qseq-prev-btn");
    const nextBtn = document.getElementById("qseq-next-btn");
    if (prevBtn) {
      prevBtn.addEventListener("click", () => {
        stopLoop();
        const len = scenarios[curSc].steps.length;
        curIdx = (curIdx - 1 + len) % len;
        applyState();
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", () => {
        stopLoop();
        const len = scenarios[curSc].steps.length;
        curIdx = (curIdx + 1) % len;
        applyState();
      });
    }
    if (playBtn) {
      playBtn.addEventListener("click", () => {
        if (playing) stopLoop();
        else startLoop();
      });
    }

    applyState();
    startLoop();
  }

  async function boot() {
    initChrome();
    wireControls();
    initLightbox();
    initCompileSim();
    initQuerySeqSim();
    highlightAllCodeBlocks(document);
    renderToyTab();
    renderMath();

    try {
      const resp = await fetch("data/metrics.json", { cache: "no-cache" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.metrics = await resp.json();
      renderMetaAndFormalisms(state.metrics);
      renderTranscripts();
      renderPartialDb();
      renderUncertaintyGate();
      renderLesionLocalizer();
      renderFigures();
      renderRedTeam();
    } catch (err) {
      const notice = `Could not fetch data/metrics.json (${err.message}). If viewing via file://, preview with: python3 -m http.server -d site 8000`;
      ["transcript-grid", "redteam-probes-grid", "pending-v2-grid", "pdb-footnote", "gate-content", "lesion-stage-output"].forEach((id) => {
        const el = document.getElementById(id);
        if (el) el.innerHTML = `<div class="callout callout-warn"><div class="callout-title">Local HTTP Server Needed for Live JSON</div>${esc(notice)}</div>`;
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
