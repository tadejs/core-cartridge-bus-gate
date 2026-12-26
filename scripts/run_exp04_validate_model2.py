#!/usr/bin/env python3
"""Cross-model comparison figure generator for Experiment 04 (Qwen2.5-0.5B vs SmolLM2-1.7B)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.env import FIGURES_DIR, REPORTS_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag1", default="qwen25_05b")
    ap.add_argument("--tag2", default="smollm2_1p7b")
    args = ap.parse_args()

    a1 = json.loads((REPORTS_DIR / f"exp01_atlas_{args.tag1}.json").read_text())
    a2 = json.loads((REPORTS_DIR / f"exp01_atlas_{args.tag2}.json").read_text())
    t1_base = json.loads((REPORTS_DIR / f"exp03_transplant_{args.tag1}.json").read_text())
    t1_d = json.loads((REPORTS_DIR / f"exp03d_clean_transplant_{args.tag1}.json").read_text())
    t2 = json.loads((REPORTS_DIR / f"exp03_transplant_{args.tag2}.json").read_text())
    d1 = json.loads((REPORTS_DIR / f"exp05_ontology_das_{args.tag1}_L18.json").read_text())
    d2 = json.loads((REPORTS_DIR / f"exp05_ontology_das_{args.tag2}.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.3))
    fig.suptitle(f"Cross-Pretrain Validation: {args.tag1} (494M, Qwen) vs. {args.tag2} (1.71B, FineWeb)", fontsize=13, fontweight="bold")

    # 1. Normalized depth probes (R vs F and Conflict C_conf vs C_cons)
    ax = axes[0]
    x1 = np.linspace(0, 1, a1["dims"]["num_layers"])
    x2 = np.linspace(0, 1, a2["dims"]["num_layers"])
    ax.plot(x1, a1["probes"]["R_vs_F_mlp"], color="#1f77b4", lw=2.0, label=f"{args.tag1}: R vs F")
    ax.plot(x2, a2["probes"]["R_vs_F_mlp"], color="#1f77b4", ls="--", lw=2.0, label=f"{args.tag2}: R vs F")
    ax.plot(x1, a1["probes"]["Cconf_vs_Ccons_mlp"], color="#ff7f0e", lw=2.0, label=f"{args.tag1}: Conflict")
    ax.plot(x2, a2["probes"]["Cconf_vs_Ccons_mlp"], color="#ff7f0e", ls="--", lw=2.0, label=f"{args.tag2}: Conflict")
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set_xlabel("Normalized Depth (ℓ / L)")
    ax.set_ylabel("Held-Out AUROC")
    ax.set_ylim(0.4, 1.05)
    ax.set_title("Linear & Conflict Probe Alignment")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    # 2. Matched-frequency firing entropy difference across normalized depth
    ax = axes[1]
    e1 = [r["matched_diff"] for r in a1["entropy_h0"]["per_layer"]]
    e2 = [r["matched_diff"] for r in a2["entropy_h0"]["per_layer"]]
    ax.plot(x1, e1, "o-", ms=4, color="#2ca02c", label=f"{args.tag1} (p={a1['entropy_h0']['ttest_p']:.1e})")
    ax.plot(x2, e2, "s--", ms=4, color="#9467bd", label=f"{args.tag2} (p={a2['entropy_h0']['ttest_p']:.1e})")
    ax.axhline(0.0, color="black", lw=1)
    ax.set_xlabel("Normalized Depth (ℓ / L)")
    ax.set_ylabel("H(R) − H(F) (freq-matched)")
    ax.set_title("Late-Layer Entropy Phase Transition")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 3. Side-by-side key validated metrics
    ax = axes[2]
    labels = ["R keep\n(Core)", "Sensor\nF vs R", "DB Atom\n(avg)", "CoT-BUS\nComp", "Hot-Swap\nFLIP", "DAS L18\nIIAcc"]
    m1_mid = [r for r in t1_d["results"] if r["band"] == "mid"][0]
    v1 = [
        t1_base["core"]["R_acc"] / max(t1_base["base"]["R_acc"], 1e-6),
        t1_base["epistemic_sensor"]["eval_F_vs_R_auroc"],
        0.5 * (m1_mid["atomA"] + m1_mid["atomB"]),
        0.5 * (m1_mid["cot_compA"] + m1_mid["cot_compB"]),
        m1_mid["cot_flip"]["clean_flip_rate"],
        d1["das"]["learned_eval_iiacc"],
    ]
    tr2 = t2["transplant_T2"]
    v2 = [
        t2["core"]["R_acc"] / max(t2["base"]["R_acc"], 1e-6),
        t2["epistemic_sensor"]["eval_F_vs_R_auroc"],
        0.5 * (tr2["dbA_atomic"]["acc"] + tr2["dbB_atomic"]["acc"]),
        0.5 * (tr2["dbA_cot_comp"]["acc"] + tr2["dbB_cot_comp"]["acc"]),
        tr2["hotswap_cot"]["clean_flip_rate"],
        d2["das"]["learned_eval_iiacc"],
    ]
    bx = np.arange(len(labels))
    ax.bar(bx - 0.18, v1, width=0.35, color="#1f77b4", label=args.tag1)
    ax.bar(bx + 0.18, v2, width=0.35, color="#ff7f0e", label=args.tag2)
    ax.set_xticks(bx)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_title("Cross-Model Key Metrics (T2b mid L04–08)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIGURES_DIR / "exp04_cross_model_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
