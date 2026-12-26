#!/usr/bin/env python3
"""Experiment 01: Activation Atlas & Causal Localization Scan (Testing Part 1).

Outputs:
  - reports/exp01_atlas_<tag>.json
  - reports/figures/exp01_atlas_<tag>.png
  - reports/exp01_baseline_and_atlas.md (when run on primary Model 1)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.atlas import probe_activation_atlas
from rcore.benchmarks import audit_zero_overlap, build_all_benchmarks
from rcore.env import FIGURES_DIR, REPORTS_DIR, load_model_and_tokenizer


def plot_atlas(atlas: dict, model_tag: str, out_path: Path) -> None:
    L = atlas["dims"]["num_layers"]
    xs = np.arange(L)
    geom = atlas["geometry"]
    probes = atlas["probes"]
    causal = atlas["causal_scan"]
    ent = atlas["entropy_h0"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2))
    fig.suptitle(f"Activation & Causal Atlas — {model_tag} ({L}L)", fontsize=14, fontweight="bold")

    # 1. Attn / MLP norm ratio
    ax = axes[0, 0]
    for r, col in [("F", "#d62728"), ("R", "#1f77b4"), ("C_conf", "#2ca02c"), ("C_cons", "#9467bd"), ("L", "#7f7f7f")]:
        ax.plot(xs, geom[r]["attn_mlp_ratio"], label=r, color=col, lw=1.8)
    ax.set_title("Block Ratio: ||Δ_attn|| / ||Δ_mlp||")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Ratio")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 2. Spectral effective rank of MLP output
    ax = axes[0, 1]
    for r, col in [("F", "#d62728"), ("R", "#1f77b4"), ("C_conf", "#2ca02c"), ("L", "#7f7f7f")]:
        ax.plot(xs, geom[r]["erank_mlp"], label=r, color=col, lw=1.8)
    ax.set_title("Effective Rank (MLP output)")
    ax.set_xlabel("Layer")
    ax.set_ylabel("r_eff")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 3. 1D Push fraction (MLP)
    ax = axes[0, 2]
    for r, col in [("F", "#d62728"), ("R", "#1f77b4"), ("C_conf", "#2ca02c"), ("L", "#7f7f7f")]:
        ax.plot(xs, geom[r]["frac_1d_mlp"], label=r, color=col, lw=1.8)
    ax.set_title("1D Push Fraction (parallel to MLP input u)")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Energy frac")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 4. Held-out Linear Probe AUROC (CAL -> EVAL)
    ax = axes[1, 0]
    ax.plot(xs, probes["R_vs_F_mlp"], label="R vs F (MLP)", color="#1f77b4", lw=2.0)
    ax.plot(xs, probes["R_vs_F_attn"], label="R vs F (Attn)", color="#1f77b4", ls="--", lw=1.4)
    ax.plot(xs, probes["Cconf_vs_F_mlp"], label="C_conf vs F (MLP)", color="#2ca02c", lw=1.8)
    ax.plot(xs, probes["Cconf_vs_Ccons_mlp"], label="Conflict: C_conf vs C_cons (MLP)", color="#ff7f0e", lw=2.0)
    ax.plot(xs, probes["Cconf_vs_Ccons_attn"], label="Conflict: C_conf vs C_cons (Attn)", color="#ff7f0e", ls="--", lw=1.4)
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set_ylim(0.35, 1.03)
    ax.set_title("Held-Out Linear Probe AUROC (CAL→EVAL)")
    ax.set_xlabel("Layer")
    ax.set_ylabel("AUROC")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    # 5. Matched-frequency entropy difference (H(R) - H(F))
    ax = axes[1, 1]
    diffs = [row["matched_diff"] for row in ent["per_layer"]]
    raw_diffs = [row["diff_hR_minus_hF"] for row in ent["per_layer"]]
    ax.bar(xs - 0.18, raw_diffs, width=0.36, label="Unmatched H(R)-H(F)", color="#aec7e8")
    ax.bar(xs + 0.18, diffs, width=0.36, label="Freq-Matched H(R)-H(F)", color="#1f77b4")
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_title(f"Firing Entropy H(R)-H(F)  [matched p={ent['ttest_p']:.1e}]")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Δ Normalized Entropy")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 6. Causal Sliding-Window Ablation
    ax = axes[1, 2]
    if causal is not None:
        cx = [np.mean(r["layers"]) for r in causal["rows"]]
        ax.plot(cx, [r["mlp_dF"] for r in causal["rows"]], "o-", color="#d62728", label="MLP damp: ΔF", lw=1.8)
        ax.plot(cx, [r["mlp_dR"] for r in causal["rows"]], "s-", color="#1f77b4", label="MLP damp: ΔR", lw=1.6)
        ax.plot(cx, [r["mlp_dCconf"] for r in causal["rows"]], "^-", color="#2ca02c", label="MLP damp: ΔC_conf", lw=1.5)
        ax.plot(cx, [r["attn_dR"] for r in causal["rows"]], "s--", color="#ff7f0e", label="Attn damp: ΔR", lw=1.5)
        ax.plot(cx, [r["attn_dCconf"] for r in causal["rows"]], "^--", color="#9467bd", label="Attn damp: ΔC_conf", lw=1.4)
        for li in causal["empirical_db_layers"]:
            ax.axvspan(li - 0.5, li + 0.5, color="#d62728", alpha=0.07)
        ax.axhline(0.0, color="black", lw=0.9)
        ax.set_title(f"Causal Ablation (L_DB={causal['empirical_db_layers']})")
        ax.set_xlabel("Window Center Layer")
        ax.set_ylabel("Δ Accuracy vs Base")
        ax.legend(fontsize=7.2, ncol=2)
        ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    # Second figure: Subtype Circuit Overlap Heatmap (Testing F5 P5.1)
    ov = atlas.get("subtype_overlap")
    if ov:
        fig2, ax2 = plt.subplots(figsize=(7.6, 6.4))
        mat = np.array(ov["jaccard"])
        labels = ov["labels"]
        im = ax2.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0)
        ax2.set_xticks(np.arange(len(labels)))
        ax2.set_yticks(np.arange(len(labels)))
        ax2.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
        ax2.set_yticklabels(labels, fontsize=9)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax2.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] < 0.6 else "black", fontsize=7.5)
        ax2.set_title(
            f"Top-{int(ov['top_frac']*100)}% Pullback Circuit Jaccard Overlap — {model_tag}\n"
            f"within-F={ov['mean_within_F']:.3f} | within-R={ov['mean_within_R']:.3f} | R-vs-F={ov['mean_R_vs_F']:.3f}",
            fontsize=11,
        )
        fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        fig2.tight_layout()
        hm_path = out_path.with_name(out_path.stem + "_overlap.png")
        fig2.savefig(hm_path, dpi=150)
        plt.close(fig2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    bench = build_all_benchmarks()
    audit = audit_zero_overlap(bench)
    assert all(len(audit[r]["entity_overlap"]) == 0 for r in ("F", "R", "C_cons", "C_conf")), audit
    assert audit["L"]["ngram4_overlap"] == 0, audit
    assert len(audit["W_synth_rule_leaks"]) == 0, audit

    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    atlas = probe_activation_atlas(model, tok, bench, run_causal_scan=True)
    elapsed = time.perf_counter() - t0
    atlas["model_id"] = args.model
    atlas["tag"] = args.tag
    atlas["elapsed_s"] = round(elapsed, 2)

    out_json = REPORTS_DIR / f"exp01_atlas_{args.tag}.json"
    out_json.write_text(json.dumps(atlas, indent=2))
    out_png = FIGURES_DIR / f"exp01_atlas_{args.tag}.png"
    plot_atlas(atlas, args.tag, out_png)

    ent = atlas["entropy_h0"]
    cs = atlas["causal_scan"]
    pr = atlas["probes"]
    print(f"=== EXP01 COMPLETE ({args.tag}) in {elapsed:.1f}s ===")
    print(f"Base acc: {cs['base']}")
    print(f"Peak R_vs_F_mlp AUROC: {max(pr['R_vs_F_mlp']):.3f} at L{int(np.argmax(pr['R_vs_F_mlp']))}")
    print(f"Peak Conflict C_conf_vs_C_cons AUROC: MLP={max(pr['Cconf_vs_Ccons_mlp']):.3f} (L{int(np.argmax(pr['Cconf_vs_Ccons_mlp']))}), Attn={max(pr['Cconf_vs_Ccons_attn']):.3f} (L{int(np.argmax(pr['Cconf_vs_Ccons_attn']))})")
    print(f"Entropy H0 test: matched H(R)={ent['matched_mean_hR']:.4f} vs H(F)={ent['matched_mean_hF']:.4f}, diff={ent['matched_diff_hR_minus_hF']:+.4f}, t={ent['ttest_stat']:.2f}, p={ent['ttest_p']:.2e}")
    print(f"Best DB-specific window: {cs['best_window']} | Empirical L_DB: {cs['empirical_db_layers']}")
    if atlas.get("subtype_overlap"):
        ov = atlas["subtype_overlap"]
        print(f"Subtype Overlap (top {int(ov['top_frac']*100)}% pullback): within-F={ov['mean_within_F']:.3f}, within-R={ov['mean_within_R']:.3f}, R-vs-F={ov['mean_R_vs_F']:.3f}, R-vs-L={ov['mean_R_vs_L']:.3f}, F-vs-L={ov['mean_F_vs_L']:.3f}")
    print(f"Saved: {out_json} & {out_png}")


if __name__ == "__main__":
    main()
