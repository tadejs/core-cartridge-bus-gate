"""Integrity tests for the zero-build static web explainer under site/.

Pure CPU / stdlib tests (no GPU, no network) verifying:
- Required files exist under site/
- site/data/metrics.json parses cleanly and matches verified repository reports
- All 4 Carbon red-team probes and pending v2 preliminary tags are present
- Every referenced figure/asset exists and is a valid PNG
- Zero broken local links or dangling #anchors in site/index.html
- Progressive-disclosure sections, inline SVG, interactive widgets, and KaTeX panels exist
"""
from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "site"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class _SiteHTMLInspector(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.hrefs: list[str] = []
        self.srcs: list[str] = []
        self.svg_count: int = 0
        self.details_count: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if attr_map.get("id"):
            self.ids.add(attr_map["id"])
        if tag in ("a", "link") and attr_map.get("href"):
            self.hrefs.append(attr_map["href"])
        if tag in ("img", "script", "source") and attr_map.get("src"):
            self.srcs.append(attr_map["src"])
        if tag == "svg":
            self.svg_count += 1
        if tag == "details":
            self.details_count += 1


def test_required_site_files_exist() -> None:
    required = [
        SITE_DIR / "index.html",
        SITE_DIR / "labs.html",
        SITE_DIR / "styles.css",
        SITE_DIR / "app.js",
        SITE_DIR / "README.md",
        SITE_DIR / "data" / "metrics.json",
        SITE_DIR / "assets" / "figures",
    ]
    for path in required:
        assert path.exists(), f"Missing required site artifact: {path}"


def test_metrics_json_schema_and_verified_alignment() -> None:
    metrics_path = SITE_DIR / "data" / "metrics.json"
    data = json.loads(metrics_path.read_text(encoding="utf-8"))

    for key in (
        "meta",
        "formalisms",
        "cross_model_replication",
        "exp01_causal_scan",
        "exp06_battery_a",
        "exp06_v2_battery_a",
        "exp07_battery_b",
        "exp07_v2_battery_b",
        "exp08_micro_jev",
        "redteam_carbon_probes",
        "pending_v2_validations",
        "figures",
    ):
        assert key in data, f"metrics.json missing required top-level key: {key}"

    # Verify CCBG v3 verified status & provenance note
    assert data["meta"]["status"] == "verified_v3"
    assert "Core–Cartridge–Bus–Gate" in data["meta"]["title"]
    assert "CCBG v3" in data["meta"]["status_label"]
    assert "BLB" in data["meta"].get("provenance_note", "")

    pending_ids = {slot["id"] for slot in data["pending_v2_validations"]}
    assert {"exp06_v2", "exp07_v2", "exp08_micro_jev", "third_family_scale"}.issubset(pending_ids)
    by_id = {slot["id"]: slot for slot in data["pending_v2_validations"]}
    for vid in ("exp06_v2", "exp07_v2", "exp08_micro_jev"):
        assert "Verified" in by_id[vid]["status"]

    # Verify all 4 Carbon red-team probes AND verified exp07_v2 6-pool numbers match committed JSON reports
    assert len(data["redteam_carbon_probes"]["probes"]) == 4
    for tag in ("qwen25_05b", "smollm2_1p7b"):
        rt_report = json.loads((ROOT / f"reports/redteam_falsification_{tag}.json").read_text(encoding="utf-8"))
        e7_report = json.loads((ROOT / f"reports/exp07_spliced_uncertainty_{tag}.json").read_text(encoding="utf-8"))
        e7v2_report = json.loads((ROOT / f"reports/exp07_v2_{tag}.json").read_text(encoding="utf-8"))
        assert data["redteam_carbon_probes"][tag]["probe3_adv_short_wh_reasoning"]["abstain_rate"] == (
            rt_report["probe3_adv_short_wh_reasoning"]["abstain_rate"]
        )
        assert data["exp07_battery_b"][tag]["partial_db_toggle"]["bidirectional_epistemic_flip_rate"] == (
            e7_report["partial_db_toggle"]["bidirectional_epistemic_flip_rate"]
        )
        assert data["exp07_battery_b"][tag]["four_pool_full_gate"]["auroc_in_vs_ood"] == (
            e7_report["four_pool_full_gate"]["auroc_in_vs_ood"]
        )
        assert data["exp07_v2_battery_b"][tag]["six_pool_full_gate"]["global_selective_ece"] == (
            e7v2_report["six_pool_full_gate"]["global_selective_ece"]
        )
        assert data["exp07_v2_battery_b"][tag]["six_pool_full_gate"]["ADV_SHORT_WH_R_answer_rate"] == (
            e7v2_report["six_pool_full_gate"]["ADV_SHORT_WH_R_answer_rate"]
        )
        assert data["exp07_v2_battery_b"][tag]["partial_db_toggle"]["bidirectional_epistemic_flip_rate"] == (
            e7v2_report["partial_db_toggle"]["bidirectional_epistemic_flip_rate"]
        )


def test_all_referenced_figures_exist_and_are_valid_pngs() -> None:
    data = json.loads((SITE_DIR / "data" / "metrics.json").read_text(encoding="utf-8"))
    figures = data["figures"]
    assert len(figures) >= 27, f"Expected >=27 figures (5 editorial + exp01-exp08 + v2), found {len(figures)}"

    experiments_covered = {f["experiment"] for f in figures}
    for exp in ("Editorial", "Exp01", "Exp02", "Exp03", "Exp04", "Exp05", "Exp06", "Exp07", "Exp08"):
        assert exp in experiments_covered, f"Missing figure coverage for {exp}"

    for fig in figures:
        rel_path = fig["path"]
        assert not rel_path.startswith("/") and ".." not in rel_path
        full_path = SITE_DIR / rel_path
        assert full_path.is_file(), f"Missing figure file referenced in metrics.json: {rel_path}"
        raw = full_path.read_bytes()
        assert len(raw) > 1024, f"Figure file looks truncated: {rel_path}"
        assert raw.startswith(PNG_MAGIC), f"Figure is not a valid PNG: {rel_path}"


def test_zero_broken_local_links_and_progressive_structure() -> None:
    html_pages = {
        "index.html": (SITE_DIR / "index.html").read_text(encoding="utf-8"),
        "labs.html": (SITE_DIR / "labs.html").read_text(encoding="utf-8"),
    }
    inspectors: dict[str, _SiteHTMLInspector] = {}
    for name, text in html_pages.items():
        insp = _SiteHTMLInspector()
        insp.feed(text)
        inspectors[name] = insp

    # Check every local href and src across both index.html and labs.html
    for page_name, inspector in inspectors.items():
        for target in inspector.hrefs + inspector.srcs:
            if target.startswith(("http://", "https://", "mailto:", "data:")):
                continue
            if target.startswith("#"):
                anchor = target[1:]
                assert anchor in inspector.ids, f"Broken internal anchor link in {page_name}: {target}"
                continue
            clean_path, _, anchor = target.partition("#")
            clean_path = clean_path.split("?", 1)[0]
            resolved = (SITE_DIR / clean_path).resolve()
            assert resolved.exists(), f"Broken local link/asset in site/{page_name}: {target}"
            assert SITE_DIR.resolve() in resolved.parents or resolved == SITE_DIR.resolve(), (
                f"Local link escapes site/ publish directory in {page_name}: {target}"
            )
            if anchor and resolved.name in inspectors:
                assert anchor in inspectors[resolved.name].ids, (
                    f"Broken cross-page anchor link in {page_name}: {target}"
                )

    index_insp = inspectors["index.html"]
    labs_insp = inspectors["labs.html"]
    index_text = html_pages["index.html"]

    # Check main explainer sections, link to labs.html, inline SVGs, and KaTeX panels
    for required_id in (
        "motivation",
        "intuition",
        "build-cartridge",
        "examples",
        "why",
        "experiments",
        "figures",
        "related-work",
        "math",
        "try-it",
    ):
        assert required_id in index_insp.ids, f"Missing required section id=#{required_id} in index.html"
    assert "redteam" in labs_insp.ids, "Missing required #redteam section in labs.html"

    assert any(h.startswith("labs.html") for h in index_insp.hrefs), "index.html must link to labs.html"
    assert index_insp.svg_count >= 4, (
        f"Expected >=4 inline SVGs in index.html (concepts + architecture + build graphics), found {index_insp.svg_count}"
    )
    assert index_insp.details_count >= 3, "Expected >=3 expandable KaTeX formal math <details> panels on index.html"
    assert labs_insp.details_count >= 3, "Expected >=3 expandable KaTeX diagnostic/bonus/ablation math <details> panels on labs.html"

    # Check all 3 interactive widgets live on labs.html
    for widget_id in (
        "widget-partial-db",
        "widget-uncertainty-gate",
        "widget-lesion-localizer",
    ):
        assert widget_id in labs_insp.ids, f"Missing required widget id=#{widget_id} in labs.html"

    # Check app.js references valid data/metrics.json and all 4 toy examples
    js_text = (SITE_DIR / "app.js").read_text(encoding="utf-8")
    assert 'fetch("data/metrics.json"' in js_text
    for idx in range(1, 5):
        pattern = rf"examples/0{idx}_toy_[a-z_]+\.py"
        assert re.search(pattern, js_text), f"app.js missing toy example 0{idx} reference"
        assert list((ROOT / "examples").glob(f"0{idx}_toy_*.py")), f"Repo missing toy example 0{idx}"

    # Check all 5 ccbg CLI subcommands are documented in Try It Yourself
    for subcmd in ("atlas", "diagnose", "compile-db", "query", "swap"):
        assert f"python -m ccbg {subcmd}" in index_text, f"Missing ccbg CLI subcommand in index.html: {subcmd}"


def test_exp15_transparent_bus_alignment() -> None:
    data = json.loads((SITE_DIR / "data" / "metrics.json").read_text(encoding="utf-8"))
    assert "exp15_transparent_bus" in data, "metrics.json missing exp15_transparent_bus"
    exp15 = data["exp15_transparent_bus"]
    tags = ("qwen25_05b", "llama32_1b", "qwen25_1p5b", "smollm2_1p7b", "qwen25_3b", "llama31_8b")
    assert tuple(exp15["tags"]) == tags
    assert len(exp15["caveats"]) >= 3

    for tag in tags:
        report = json.loads((ROOT / f"reports/exp15_transparent_abstention_{tag}.json").read_text(encoding="utf-8"))
        entry = exp15["models"][tag]
        s1_rep = report["suite1_regression"]
        s1_site = entry["suite1_summary"]

        assert s1_site["speedup_1pass_over_2pass"] == s1_rep["speedup_1pass_over_2pass"]
        assert s1_site["global_ece_1pass_closed"] == s1_rep["global_ece_1pass_closed"]
        assert s1_site["global_ece_2pass"] == s1_rep["global_ece_2pass"]
        assert entry["local_egress_auroc"] == s1_rep["local_egress_auroc"]
        assert entry["ingress_ablation_pre_only"] == s1_rep["ingress_ablation_pre_only"]

        p1_05_rep = next(r for r in s1_rep["tau_c_pareto_1pass"] if r["tau_c"] == 0.5)
        p1_05_site = s1_site["at_tau_c_0p5_1pass"]
        assert p1_05_site["ood_abstain_rate"] == p1_05_rep["ood_abstain_rate"] == 1.0
        assert p1_05_site["old_world_abstain_rate"] == p1_05_rep["old_world_abstain_rate"] == 1.0
        assert p1_05_site["old_comp_abstain_rate"] == p1_05_rep["old_comp_abstain_rate"] == 1.0
        assert p1_05_site["pool5_abstain_rate"] == p1_05_rep["pool5_abstain_rate"] == 1.0
        assert p1_05_site["adv_verbose_yn_abstain_rate"] == p1_05_rep["adv_verbose_yn_abstain_rate"] == 1.0

        if not report["suite1_only"]:
            s2_rep = report["suite2_multipart_mixed"]
            s2_site = entry["suite2_multipart_mixed"]
            assert (
                s2_site["option_d_hybrid_trap_1pass"]["joint_clean_success_rate"]
                == s2_rep["option_d_hybrid_trap_1pass"]["joint_clean_success_rate"]
            )
            assert (
                s2_site["baseline_hard_abort"]["joint_clean_success_rate"]
                == s2_rep["baseline_hard_abort"]["joint_clean_success_rate"]
                == 0.0
            )
            assert entry["suite4_per_token_ingress_trace"]["per_token_trigger_auroc"] == (
                report["suite4_per_token_ingress_trace"]["per_token_trigger_auroc"]
            )


def test_v32_sections_figures_and_antistaleness() -> None:
    data = json.loads((SITE_DIR / "data" / "metrics.json").read_text(encoding="utf-8"))

    # 1. Verify required new v3.2 top-level keys exist
    for key in (
        "exp10_v2_capacity",
        "exp15_mlp_key_scaling",
        "exp16_decoupled_baselines",
        "exp17_wikidata",
        "exp20_capacity_ceiling",
    ):
        assert key in data, f"metrics.json missing v3.2 key: {key}"

    # 2. Verify exp15 Suite 4 qwen25_05b AUROC == 0.8716 (NOT stale 0.7889)
    e15_rep = json.loads((ROOT / "reports/exp15_transparent_abstention_qwen25_05b.json").read_text(encoding="utf-8"))
    assert (
        data["exp15_transparent_bus"]["models"]["qwen25_05b"]["suite4_per_token_ingress_trace"]["per_token_trigger_auroc"]
        == e15_rep["suite4_per_token_ingress_trace"]["per_token_trigger_auroc"]
        == 0.8716
    )

    # 3. Verify exp15_mlp_key_scaling alignment (0.6865 vs 0.2109)
    e15k_rep = json.loads((ROOT / "reports/exp15_mlp_key_scaling_qwen25_05b.json").read_text(encoding="utf-8"))
    assert data["exp15_mlp_key_scaling"]["n_runs"] == len(e15k_rep["runs"]) == 9
    by_id_k = {r["run_id"]: r for r in data["exp15_mlp_key_scaling"]["runs"]}
    assert by_id_k["P1_1x_gate_up_down_N3072_r6_L5_s7"]["unseen_open"] == 0.6865
    assert by_id_k["P1_1x_down_only_N3072_r18_L5_s7"]["unseen_open"] == 0.2109

    # 4. Verify exp20_capacity_ceiling alignment (1.0 @ N=3,072 r=24)
    e20_rep = json.loads((ROOT / "reports/exp20_capacity_ceiling_n3k_lr_rank_qwen25_05b.json").read_text(encoding="utf-8"))
    assert data["exp20_capacity_ceiling"]["n_runs"] == len(e20_rep["runs"]) == 6
    by_id_20 = {r["run_id"]: r for r in data["exp20_capacity_ceiling"]["runs"]}
    assert by_id_20["E20A_4x_gate_up_down_N3072_r24_L5_ep24_bs48_lr2p5e-3_s7"]["unseen_open"] == 1.0

    # 5. Verify exp16_decoupled_baselines alignment & omitted BM25+CF Platt ECE
    for tag in ("qwen25_05b", "llama32_1b", "smollm2_1p7b"):
        rep16 = json.loads((ROOT / f"reports/exp16_decoupled_baselines_{tag}.json").read_text(encoding="utf-8"))
        site16 = data["exp16_decoupled_baselines"]["models"][tag]["arms"]
        assert site16["CCBG_full"]["fp16_kb"] == rep16["arms"]["CCBG_full"]["fp16_kb"]
        assert site16["CCBG_full"]["gated_ccbg"]["global_selective_ece"] == (
            rep16["arms"]["CCBG_full"]["gated_ccbg"]["global_selective_ece"]
        )
        for rag_row in data["exp16_decoupled_baselines"]["rag_scaling"][tag]["results"]:
            assert "global_ece" not in rag_row["rag_counterfactual_gate"]

    # 6. Verify exp17_wikidata alignment (5 models, 90 runs total, H1 falsified)
    wtags = ("qwen25_05b", "llama32_1b", "qwen25_1p5b", "smollm2_1p7b", "qwen25_3b")
    assert data["exp17_wikidata"]["total_runs"] == 90
    assert data["exp17_wikidata"]["h1_permutation_p_L5_690k"] == 0.0167
    total_checked = 0
    for tag in wtags:
        wrep = json.loads((ROOT / f"reports/exp17_wikidata_{tag}.json").read_text(encoding="utf-8"))
        wsite = data["exp17_wikidata"]["models"][tag]
        assert wsite["n_runs"] == len(wrep["runs"])
        total_checked += wsite["n_runs"]
        rep_r = next(r for r in wrep["runs"] if r["run_id"] in ("P1_early_mid_r8_ep24_s7", "P1_early_mid_r4_ep24_s7"))
        site_r = next(r for r in wsite["runs"] if r["run_id"] == rep_r["run_id"])
        assert site_r["recall"]["eval_em"] == rep_r["recall"]["eval_em"]
    assert total_checked == 90

    # 7. Verify all 4 new figure paths are registered in metrics.json["figures"]
    fig_paths = {f["path"] for f in data["figures"]}
    for rel in (
        "assets/figures/exp15_gate_and_bus.png",
        "assets/figures/exp16_decoupled_baselines.png",
        "assets/figures/exp17_wikidata_scaling_and_depth.png",
        "assets/figures/exp15_exp20_capacity_scaling.png",
    ):
        assert rel in fig_paths, f"metrics.json missing new figure entry: {rel}"

    # 8. Anti-staleness check across all site text files
    stale_phrases = (
        "queued on Colab L4",
        "only W_down receives the Cartridge delta",
        "3rd Family Running",
        "0.7889",
        "0.56–2.81 MB",
        "0.56-2.81 MB",
    )
    for rel_file in ("index.html", "labs.html", "app.js", "data/metrics.json", "README.md"):
        content = (SITE_DIR / rel_file).read_text(encoding="utf-8")
        for phrase in stale_phrases:
            assert phrase not in content, f"Found stale phrase {phrase!r} in site/{rel_file}"
