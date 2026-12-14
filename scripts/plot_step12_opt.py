"""Render Step 1 (KV Format Sweep) and Step 2 (40-Layer Sensitivity & MIX8-Opt) charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_kv_comparison(kld_path: Path, summary_path: Path, out_path: Path) -> None:
    """Plot KV format prefill/decode throughput vs KLD & 256K memory footprint."""
    kld = json.loads(kld_path.read_text(encoding="utf-8"))
    spd = json.loads(summary_path.read_text(encoding="utf-8"))

    fmts = ["int8", "k8v5", "k8v4", "nvfp4"]
    labels = ["INT8\n(1056 B/cell)", "K8V5\n(928 B/cell)", "K8V4\n(816 B/cell)", "NVFP4\n(544 B/cell)"]
    bench = spd["basalt_bench"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3), constrained_layout=True)

    # Panel 1: Prefill pp16k/32k/64k grouped bars + Decode mean line on secondary axis
    x = np.arange(len(fmts))
    w = 0.24
    pp16 = [float(bench[f]["pp16384"]["tps"]) for f in fmts]
    pp32 = [float(bench[f]["pp32768"]["tps"]) for f in fmts]
    pp64 = [float(bench[f]["pp65536"]["tps"]) for f in fmts]
    dec_m = [float(bench[f]["decode_mean_tps"]) for f in fmts]

    b1 = ax1.bar(x - w, pp16, width=w, color="#1f77b4", alpha=0.88, label="pp16k (tok/s)")
    b2 = ax1.bar(x, pp32, width=w, color="#ff7f0e", alpha=0.88, label="pp32k (tok/s)")
    b3 = ax1.bar(x + w, pp64, width=w, color="#2ca02c", alpha=0.88, label="pp64k (tok/s)")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 110, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_ylim(0, max(pp16 + pp32 + pp64) * 1.48)
    ax1.set_title("MIX8-32 KV Format Speed: Prefill Drops on k8v5/k8v4 (No Gated Kernel)")

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.plot(x, dec_m, color="#d62728", marker="o", linewidth=2.1, label="Decode Mean (conv/struct/prose)")
    for xi, dm in zip(x, dec_m):
        ax1b.annotate(
            f"{dm:.1f} t/s",
            xy=(xi, dm),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            color="#a31616",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "alpha": 0.9, "edgecolor": "#e6b8b8"},
        )
    ax1b.set_ylabel("Decode Mean Throughput (tok/s)", color="#a31616")
    ax1b.set_ylim(75, 162)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=True, fontsize=8.0)

    # Panel 2: KLD vs Q8_0 (int8) with 95% CI + Top-1 / NIAH notes
    k_means = [float(kld["vs_q8_int8"][f]["overall"]["kld"]["mean"]) for f in fmts]
    k_lo = [max(0.0, k_means[i] - float(kld["vs_q8_int8"][f]["overall"]["kld"]["ci95"][0])) for i, f in enumerate(fmts)]
    k_hi = [max(0.0, float(kld["vs_q8_int8"][f]["overall"]["kld"]["ci95"][1]) - k_means[i]) for i, f in enumerate(fmts)]
    top1s = [float(kld["vs_q8_int8"][f]["overall"]["top1_agree"]["mean"]) * 100.0 for f in fmts]
    bar_cols = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

    bk = ax2.bar(x, k_means, width=0.52, yerr=[k_lo, k_hi], capsize=4, color=bar_cols, alpha=0.88, edgecolor="black", linewidth=0.7)
    for rect, ehi, t1, f in zip(bk, k_hi, top1s, fmts):
        h = rect.get_height()
        niah_s = "256K NIAH 5/5" if f in ("int8", "k8v5", "k8v4") else "Not run"
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            h + ehi + 0.0014,
            f"KLD {h:.5f}\nTop1 {t1:.2f}%\n{niah_s}",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("KL Divergence vs Q8_0 (int8) Reference (nats)")
    ax2.set_ylim(0, max(h + eh for h, eh in zip(k_means, k_hi)) * 1.30)
    ax2.set_title("MIX8-32 KV Quality Drift (40,960 Tokens Across 4 Domains)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_layer_sensitivity(scan_path: Path, verify_path: Path, out_path: Path) -> None:
    """Plot 40-layer single-layer NVFP4->Q8_0 KLD gains and full 40-chunk MIX Pareto."""
    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    ver = json.loads(verify_path.read_text(encoding="utf-8"))

    rows = scan["layers_by_index"]
    layers = [int(r["layer"]) for r in rows]
    gains = [float(r["kld_gain"]) * 1000.0 for r in rows]  # milli-nats (1e-3 nats)

    naive8 = set(ver["naive8_q8_layers"])
    top8 = set(ver["top8_q8_layers"])
    top12 = set(ver["top12_q8_layers"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), gridspec_kw={"width_ratios": [1.45, 1.0]}, constrained_layout=True)

    colors = []
    for l in layers:
        if l in top8 and l in naive8:
            colors.append("#2ca02c")  # Selected by both (Layer 1)
        elif l in top8:
            colors.append("#d62728")  # Top-8 Opt (missed by naive MIX8-32)
        elif l in top12:
            colors.append("#ff7f0e")  # Top 9-12 in MIX12-Opt
        elif l in naive8:
            colors.append("#1f77b4")  # Only in naive MIX8-32
        else:
            colors.append("#b0b8c2")

    x = np.arange(len(layers))
    bars = ax1.bar(x, gains, color=colors, width=0.76, edgecolor="black", linewidth=0.45)
    ax1.axhline(0.0, color="black", linewidth=0.8)

    # Label top-8 and QSA markers cleanly without collisions
    for i, (l, g) in enumerate(zip(layers, gains)):
        if l in top8:
            ax1.text(i, g + 0.06, f"L{l}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222")
        elif l in (3, 38):
            ax1.text(i, g + 0.06, f"L{l}*", ha="center", va="bottom", fontsize=7.3, color="#1f77b4")

    # Legend patches
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#d62728", edgecolor="black", label="Top-8 Opt only (L4,10,14,15,19,21,24)"),
        Patch(facecolor="#2ca02c", edgecolor="black", label="In Top-8 & MIX8-32 (L1)"),
        Patch(facecolor="#ff7f0e", edgecolor="black", label="Top 9-12 in MIX12-Opt (L0,6,13,17)"),
        Patch(facecolor="#1f77b4", edgecolor="black", label="Naive MIX8-32 only (L2,3,36-39)"),
        Patch(facecolor="#b0b8c2", edgecolor="black", label="Remaining NVFP4 layers"),
    ]
    ax1.legend(handles=legend_handles, loc="upper right", fontsize=7.8, frameon=True)
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels([str(l) for l in layers[::2]], fontsize=8.5)
    ax1.set_xlabel("MoE Layer Index (0..39; QSA attention layers at 3 mod 4)")
    ax1.set_ylabel("Single-Layer Q8_0 Upgrade KLD Reduction (milli-nats, x10^-3)")
    ax1.set_ylim(min(-1.2, min(gains) - 0.3), max(gains) * 1.26)
    ax1.set_title("40-Layer Sensitivity Scan: Marginal KLD Reduction Over All-NVFP4")

    # Panel 2: Full 40-chunk Pareto (Model Size vs Overall KLD with 95% CI)
    cfg_order = [
        ("all_nvfp4", "All-NVFP4 (0 Q8)", "#7f7f7f", "v", (-10, -56)),
        ("mix4_opt", "MIX4-Opt (Top 4 Q8)", "#8c564b", "D", (-38, 36)),
        ("mix8_32", "MIX8-32 (Naive 0-3,36-39)", "#1f77b4", "s", (18, 30)),
        ("mix8_opt", "MIX8-Opt (Top 8 Q8)", "#d62728", "o", (-148, -32)),
        ("mix12_opt", "MIX12-Opt (Top 12 Q8)", "#2ca02c", "*", (16, -22)),
    ]
    xs, ys, elos, ehis = [], [], [], []
    for key, label, col, mk, offset in cfg_order:
        c = ver["configs"][key]
        sz = float(c["approx_model_size_gib"])
        k_ov = c["overall"]["kld"]
        ym = float(k_ov["mean"])
        elo = max(0.0, ym - float(k_ov["ci95"][0]))
        ehi = max(0.0, float(k_ov["ci95"][1]) - ym)
        xs.append(sz)
        ys.append(ym)
        elos.append(elo)
        ehis.append(ehi)
        ms = 140 if mk == "*" else 85
        ax2.scatter([sz], [ym], s=ms, color=col, marker=mk, edgecolors="black", linewidth=0.8, zorder=4, label=label)
        ax2.errorbar([sz], [ym], yerr=[[elo], [ehi]], fmt="none", ecolor=col, capsize=4, zorder=3)
        t1 = float(c["overall"]["top1_agree"]["mean"]) * 100.0
        ax2.annotate(
            f"{key}\nKLD {ym:.5f}\nTop1 {t1:.2f}%",
            xy=(sz, ym),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.6,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.94, "edgecolor": "#bbbbbb"},
            arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.8},
        )

    ax2.plot([xs[0], xs[1], xs[3], xs[4]], [ys[0], ys[1], ys[3], ys[4]], color="#555555", linestyle=":", linewidth=1.3, zorder=2)
    ax2.set_xlabel("Pack Size (GiB)")
    ax2.set_ylabel("40-Chunk Mean KLD vs Q8_0 (nats)")
    ax2.set_xlim(41.2, 49.6)
    ax2.set_ylim(0.031, max(y + eh for y, eh in zip(ys, ehis)) + 0.0055)
    ax2.set_title("40-Chunk Pareto: MIX8-Opt Ties; MIX12-Opt -9.2%", fontsize=11.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Step 1 and Step 2 optimization figures.")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()

    _configure_style()
    plot_kv_comparison(
        args.results_dir / "kv_sweep_kld.json",
        args.results_dir / "kv_sweep_summary.json",
        args.results_dir / "kv_sweep_comparison.png",
    )
    plot_layer_sensitivity(
        args.results_dir / "layer_sensitivity_40l.json",
        args.results_dir / "mix8_opt_kld_comparison.json",
        args.results_dir / "layer_sensitivity_40l.png",
    )
    print("Rendered charts in", args.results_dir)


if __name__ == "__main__":
    main()
