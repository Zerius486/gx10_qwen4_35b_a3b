"""Plot DDT (UBTree) GB10 SM121 empirical latency scaling and throughput comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    res_dir = repo / "results"
    lat_data = json.loads((res_dir / "ddt_latency_sweep.json").read_text(encoding="utf-8"))
    phase_a = json.loads((res_dir / "ddt_phase_a_summary.json").read_text(encoding="utf-8"))
    gate = json.loads((res_dir / "ddt_adaptive_gate.json").read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fbfcfd",
        }
    )

    fig, (ax_lat, ax_tp) = plt.subplots(1, 2, figsize=(15.0, 6.0), gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.subplots_adjust(left=0.06, right=0.985, top=0.83, bottom=0.14, wspace=0.20)

    # ------------------------------------------------------------------
    # Left Panel: Empirical GB10 Solo + Batch-Calibrated Window Latency
    # ------------------------------------------------------------------
    solo_curve = gate["solo_latency_curve_ms"]
    nonv_8 = float(solo_curve["8"]["median_non_verify_ms"])

    ts_direct = list(range(1, 9))
    ver_direct = [float(solo_curve[str(t)]["median_verify_ms"]) for t in ts_direct]
    tot_direct = [float(solo_curve[str(t)]["median_total_ms"]) for t in ts_direct]

    ts_cal = [8, 12, 16, 20, 24]
    ver_cal = [ver_direct[-1]] + [float(lat_data["window_latency_ms"][str(t)]["median_ms"]) for t in ts_cal[1:]]
    tot_cal = [tot_direct[-1]] + [float(lat_data["window_latency_ms"][str(t)]["median_ms"]) + nonv_8 for t in ts_cal[1:]]

    ax_lat.plot(ts_direct, tot_direct, "-o", color="#1b4f72", lw=2.3, ms=5.5, label="Total Round Latency (solo T=1..8)")
    ax_lat.plot(ts_cal, tot_cal, "--o", color="#2874a6", lw=2.0, ms=5.0, label="Total Round Latency (calibrated T=12..24)")
    ax_lat.plot(ts_direct, ver_direct, "-^", color="#c0392b", lw=1.7, ms=4.5, alpha=0.85, label="Verify Kernel Only (solo T=1..8)")
    ax_lat.plot(ts_cal, ver_cal, "--^", color="#c0392b", lw=1.5, ms=4.5, alpha=0.65, label="Verify Kernel Only (calibrated T=12..24)")

    ax_lat.annotate(
        "T=1: 16.2 ms\n(T>=2 adds +2.25 ms\nDFlash2 draft/commit)",
        xy=(1, tot_direct[0]),
        xytext=(2.8, 12.2),
        fontsize=8.3,
        color="#1b4f72",
        arrowprops={"arrowstyle": "->", "color": "#1b4f72", "lw": 0.9},
    )
    ax_lat.annotate(
        "T=4: 25.6 ms\n(DraftPolicy sweet spot\nfor conv/prose)",
        xy=(4, tot_direct[3]),
        xytext=(1.4, 34.5),
        fontsize=8.3,
        bbox={"boxstyle": "round,pad=0.32", "fc": "#eef5fb", "ec": "#85c1e9", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#2874a6", "lw": 0.9},
    )
    ax_lat.annotate(
        "T=16: 41.8 ms\n(1.63x cost vs T=4;\n+1.23 ms/node slope)",
        xy=(16, tot_cal[ts_cal.index(16)]),
        xytext=(10.2, 47.0),
        fontsize=8.3,
        color="#1b4f72",
        arrowprops={"arrowstyle": "->", "color": "#2874a6", "lw": 0.9},
    )

    ax_lat.set_title("Measured GB10 Verify & Total Window Latency (MIX8-32)")
    ax_lat.set_xlabel("Verify Window Size T (nodes)")
    ax_lat.set_ylabel("Latency per Window (ms)")
    ax_lat.set_xlim(0.4, 25.2)
    ax_lat.set_ylim(10.0, 56.0)
    ax_lat.grid(True, linestyle="--", alpha=0.35)
    ax_lat.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.94)

    # ------------------------------------------------------------------
    # Right Panel: Apples-to-Apples Throughput Comparison
    # ------------------------------------------------------------------
    sims = gate["simulation"]
    pa_fix = phase_a["fixtures"]

    fixtures = [
        ("conv_greedy", "Conv\n(greedy)"),
        ("conv_t06", "Conv\n(T=0.6)"),
        ("prose_greedy", "Prose\n(greedy)"),
        ("prose_t06", "Prose\n(T=0.6)"),
    ]

    strategies = [
        ("Fixed Chain(8)", "#95a5a6", lambda k: sims[k]["fixed_chain_curve"]["8"]["pred_tok_per_s"]),
        ("Adaptive Chain(1..8) [DraftPolicy]", "#1f618d", lambda k: sims[k]["adapt_chain_1_8_cal"]["pred_tok_per_s"]),
        ("Fixed Tree(8)", "#d35400", lambda k: sims[k]["fixed_tree_curve"]["8"]["pred_tok_per_s"]),
        ("Adaptive Tree(1..8)", "#1e8449", lambda k: sims[k]["adapt_tree_1_8_cal"]["pred_tok_per_s"]),
        (
            "Fixed Tree(16)",
            "#7d3c98",
            lambda k: round(
                float(pa_fix[k]["trees"]["16"]["mat_tokens_per_step"])
                * 1000.0
                / (float(lat_data["window_latency_ms"]["16"]["median_ms"]) + nonv_8),
                2,
            ),
        ),
    ]

    x = np.arange(len(fixtures), dtype=float)
    n_strat = len(strategies)
    width = 0.155
    offsets = (np.arange(n_strat) - (n_strat - 1) / 2.0) * width

    for idx, (label, color, getter) in enumerate(strategies):
        vals = [float(getter(fk)) for fk, _ in fixtures]
        bars = ax_tp.bar(x + offsets[idx], vals, width=width * 0.92, color=color, label=label, zorder=3)
        for b, v in zip(bars, vals):
            ax_tp.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.5,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#222222",
                fontweight="bold" if "Adaptive" in label else "normal",
            )

    ax_tp.set_xticks(x)
    ax_tp.set_xticklabels([lbl for _, lbl in fixtures], fontsize=9.5)
    ax_tp.set_ylabel("Decode Throughput (tok/s)")
    ax_tp.set_ylim(0, 148)
    ax_tp.set_title("Apples-to-Apples Throughput vs Adaptive DraftPolicy")
    ax_tp.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_tp.legend(loc="upper center", fontsize=7.9, ncol=2, frameon=True, framealpha=0.95)

    fig.suptitle(
        "DDT (UBTree) Feasibility on GB10 SM121 — Qwen4-35B-A3B MIX8-32 (DFlash2)",
        fontsize=13.2,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.025,
        "Measured on gx10 (GB10 273 GB/s, --kv int8 --mmap-experts); struct_greedy omits from bars: Adaptive Chain = 230.7 t/s vs Adaptive Tree(8) = 229.0 t/s (95% causal fallback).",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )

    out_png = res_dir / "ddt_gb10_feasibility.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()
