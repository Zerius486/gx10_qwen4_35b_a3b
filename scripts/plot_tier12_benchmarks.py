"""Plot Tier 1 (3-point Quantization Pareto & KLD) and Tier 2 (Public Benchmarks + 256K NIAH) charts."""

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


def plot_quant_kld_pareto(kld_path: Path, bench_3pack_path: Path, out_path: Path) -> None:
    """Plot 3-point Q8_0 -> MIX8-32 -> NVFP4 Pareto (KLD vs Decode tok/s & Size) + 4-domain KLD."""
    kld = json.loads(kld_path.read_text(encoding="utf-8"))
    bench_arms = json.loads(bench_3pack_path.read_text(encoding="utf-8"))["arms"] if bench_3pack_path.is_file() else {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)

    packs = [
        ("q8", "Q8_0-HCFP8 (Reference)", "#1f77b4", "o"),
        ("mix8", "MIX8-32 (Production)", "#2ca02c", "s"),
        ("nvfp4", "NVFP4-HCFP8 (Full 4-bit)", "#d62728", "^"),
    ]
    xs, ys, sizes, labels, cols, marks, err_lo, err_hi = [], [], [], [], [], [], [], []
    size_map: dict[str, float] = {}
    for key, label, color, marker in packs:
        if key == "q8":
            kld_mean = 0.0
            elo, ehi = 0.0, 0.0
            size_gib = float(kld["reference"]["model_size_gib"])
        else:
            ov = kld["models"][key]["overall"]["kld"]
            kld_mean = float(ov["mean"])
            elo = max(0.0, kld_mean - float(ov["ci95"][0]))
            ehi = max(0.0, float(ov["ci95"][1]) - kld_mean)
            size_gib = float(kld["models"][key]["model_size_gib"])
        size_map[key] = size_gib
        tps = float(bench_arms.get(key, {}).get("decode_mean_tps", 0.0))
        xs.append(tps)
        ys.append(kld_mean)
        sizes.append(size_gib)
        labels.append(f"{label}\n{size_gib:.1f} GiB | {tps:.1f} tok/s | KLD={kld_mean:.4f}")
        cols.append(color)
        marks.append(marker)
        err_lo.append(elo)
        err_hi.append(ehi)

    ax1.plot(xs, ys, color="#666666", linestyle=":", linewidth=1.4, zorder=1)
    for x, y, sz, col, mk, elo, ehi in zip(xs, ys, sizes, cols, marks, err_lo, err_hi):
        ax1.scatter([x], [y], s=sz * 6.5, color=col, marker=mk, alpha=0.88, edgecolors="black", linewidth=0.9, zorder=3)
        if elo > 0 or ehi > 0:
            ax1.errorbar([x], [y], yerr=[[elo], [ehi]], fmt="none", ecolor=col, capsize=4, zorder=2)

    # Non-overlapping annotation boxes well clear of markers and error caps
    offsets = [(14, 18), (-185, -56), (-180, 26)]
    for (x, y, lb), (dx, dy) in zip(zip(xs, ys, labels), offsets):
        ax1.annotate(
            lb,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.94, "edgecolor": "#bbbbbb"},
            arrowprops={"arrowstyle": "->", "color": "#777777", "lw": 0.9},
        )
    ax1.set_title("Quantization Pareto: Speed vs Distribution Drift")
    ax1.set_xlabel("Mean Decode Throughput over conv/struct/prose (tok/s)")
    ax1.set_ylabel("Mean KL Divergence vs Q8_0 (nats, lower is closer)")
    ax1.set_xlim(min(xs) - 5.0, max(xs) + 5.0)
    ax1.set_ylim(-0.008, max(y + eh for y, eh in zip(ys, err_hi)) * 1.24)

    # Panel 2: Per-domain KLD comparison (MIX8-32 vs NVFP4), labels placed ABOVE upper CI caps
    domains = sorted(kld["models"]["mix8"]["by_domain"].keys())
    dom_labels = {
        "wikitext2": "WikiText-2\n(16k tok)",
        "code": "Code\n(8k tok)",
        "math": "MATH-500\n(8k tok)",
        "zh_mixed": "ZH Docs\n(8k tok)",
    }
    x_pos = np.arange(len(domains))
    w = 0.36
    m_means = [float(kld["models"]["mix8"]["by_domain"][d]["kld"]["mean"]) for d in domains]
    n_means = [float(kld["models"]["nvfp4"]["by_domain"][d]["kld"]["mean"]) for d in domains]
    m_lo = [max(0.0, m_means[i] - float(kld["models"]["mix8"]["by_domain"][d]["kld"]["ci95"][0])) for i, d in enumerate(domains)]
    m_hi = [max(0.0, float(kld["models"]["mix8"]["by_domain"][d]["kld"]["ci95"][1]) - m_means[i]) for i, d in enumerate(domains)]
    n_lo = [max(0.0, n_means[i] - float(kld["models"]["nvfp4"]["by_domain"][d]["kld"]["ci95"][0])) for i, d in enumerate(domains)]
    n_hi = [max(0.0, float(kld["models"]["nvfp4"]["by_domain"][d]["kld"]["ci95"][1]) - n_means[i]) for i, d in enumerate(domains)]

    b1 = ax2.bar(x_pos - w / 2, m_means, width=w, yerr=[m_lo, m_hi], capsize=3, color="#2ca02c", alpha=0.88,
                 label=f"MIX8-32 ({size_map['mix8']:.1f} GiB)")
    b2 = ax2.bar(x_pos + w / 2, n_means, width=w, yerr=[n_lo, n_hi], capsize=3, color="#d62728", alpha=0.88,
                 label=f"NVFP4 ({size_map['nvfp4']:.1f} GiB)")

    for rect, err_top in zip(b1, m_hi):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + err_top + 0.0018, f"{h:.4f}", ha="center", va="bottom", fontsize=7.9)
    for rect, err_top in zip(b2, n_hi):
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + err_top + 0.0018, f"{h:.4f}", ha="center", va="bottom", fontsize=7.9)

    max_y2 = max(h + eh for h, eh in zip(n_means, n_hi))
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([dom_labels.get(d, d) for d in domains])
    ax2.set_ylabel("Mean KL Divergence vs Q8_0 (nats)")
    ax2.set_title("4-Domain Teacher-Forced KLD (95% Bootstrap CI)")
    ax2.set_ylim(0, max_y2 * 1.24)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.8)

    fig.suptitle("NVIDIA GB10 (SM121) MoE Quantization Fidelity & Speed Pareto", fontsize=13, fontweight="bold")
    fig.savefig(out_path)
    plt.close(fig)


def plot_public_benchmarks(he_path: Path, math_path: Path, out_path: Path) -> None:
    """Plot HumanEval / HumanEval+ and MATH-500 accuracy with Wilson 95% CIs."""
    he = json.loads(he_path.read_text(encoding="utf-8"))
    math = json.loads(math_path.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), constrained_layout=True)

    groups = ["HumanEval\n(164 tasks)", "HumanEval+\n(164 tasks)", "MATH-500\n(500 tasks)"]
    x = np.arange(len(groups))
    w = 0.26

    def _ci_err(entry: dict[str, object]) -> tuple[float, float, float]:
        val = float(entry["pass_at_1_pct"])
        lo, hi = entry["wilson_ci95_pct"]
        return val, max(0.0, val - float(lo)), max(0.0, float(hi) - val)

    q8_vals = [
        _ci_err(he["arms"]["q8_low"]["base"]),
        _ci_err(he["arms"]["q8_low"]["plus"]),
        _ci_err(math["arms"]["q8_low"]),
    ]
    mix_low_vals = [
        _ci_err(he["arms"]["mix8_low"]["base"]),
        _ci_err(he["arms"]["mix8_low"]["plus"]),
        _ci_err(math["arms"]["mix8_low"]),
    ]
    mix_high_val = _ci_err(math["arms"]["mix8_high"])

    # Center 2 bars around x[0], x[1] and 3 bars around x[2]
    x_q8 = np.array([x[0] - w / 2, x[1] - w / 2, x[2] - w])
    x_ml = np.array([x[0] + w / 2, x[1] + w / 2, x[2]])
    x_mh = np.array([x[2] + w])

    bars_q8 = ax1.bar(
        x_q8,
        [v[0] for v in q8_vals],
        width=w,
        yerr=[[v[1] for v in q8_vals], [v[2] for v in q8_vals]],
        capsize=3,
        color="#1f77b4",
        alpha=0.9,
        label="Q8_0-HCFP8 (low)",
    )
    bars_ml = ax1.bar(
        x_ml,
        [v[0] for v in mix_low_vals],
        width=w,
        yerr=[[v[1] for v in mix_low_vals], [v[2] for v in mix_low_vals]],
        capsize=3,
        color="#2ca02c",
        alpha=0.9,
        label="MIX8-32 (low)",
    )
    bars_mh = ax1.bar(
        x_mh,
        [mix_high_val[0]],
        width=w,
        yerr=[[mix_high_val[1]], [mix_high_val[2]]],
        capsize=3,
        color="#ff7f0e",
        alpha=0.9,
        label="MIX8-32 (high)",
    )

    for rect, (_, _, ehi) in zip(bars_q8, q8_vals):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + ehi + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0)
    for rect, (_, _, ehi) in zip(bars_ml, mix_low_vals):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + ehi + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0)
    for rect in bars_mh:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + mix_high_val[2] + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Pass@1 Accuracy (%, Wilson 95% CI)")
    ax1.set_title("Standard Public Benchmarks (Paired Equivalence)")
    ax1.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.5)

    # Panel 2: MATH-500 Difficulty Level 1-5 Breakdown
    levels = ["1", "2", "3", "4", "5"]
    lx = np.arange(len(levels))
    lw = 0.26
    for offset, arm_key, label, color in (
        (-lw, "q8_low", "Q8_0 (low)", "#1f77b4"),
        (0.0, "mix8_low", "MIX8-32 (low)", "#2ca02c"),
        (lw, "mix8_high", "MIX8-32 (high)", "#ff7f0e"),
    ):
        ys = [float(math["arms"][arm_key]["by_level"][lv]["pct"]) for lv in levels]
        b = ax2.bar(lx + offset, ys, width=lw, color=color, alpha=0.88, label=label)
        for rect in b:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.6)

    ax2.set_xticks(lx)
    ax2.set_xticklabels([f"Level {lv}" for lv in levels])
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("MATH-500 Breakdown by Competition Difficulty")
    ax2.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.5)

    fig.suptitle("Qwen4-35B-A3B Public Accuracy Verification on NVIDIA GB10", fontsize=13, fontweight="bold")
    fig.savefig(out_path)
    plt.close(fig)


def _ctx_label(ctx: int) -> str:
    if ctx == 256000:
        return "256K"
    if ctx % 1024 == 0:
        return f"{ctx // 1024}K"
    return f"{ctx / 1000:.0f}K"


def plot_niah_256k(niah_path: Path, out_path: Path) -> None:
    """Plot 5x5 256K NIAH recall heatmap + cold prefill latency & throughput curve."""
    data = json.loads(niah_path.read_text(encoding="utf-8"))
    contexts = [int(c) for c in data["contexts"]]
    depths = [int(d) for d in data["depths"]]
    cells = data["arms"]["mix8"]["cells"]
    cell_map = {(int(c["target_tokens"]), int(c["depth_pct"])): c for c in cells}

    grid = np.zeros((len(depths), len(contexts)), dtype=np.float64)
    annots = [["" for _ in contexts] for _ in depths]
    for i, d in enumerate(depths):
        for j, ctx in enumerate(contexts):
            c = cell_map[(ctx, d)]
            grid[i, j] = 100.0 if c["passed"] else 0.0
            mark = "OK" if c["passed"] else "FAIL"
            annots[i][j] = f"{mark}\n{float(c['ttft_s']):.1f}s"

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True
    )

    im = ax1.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(np.arange(len(contexts)))
    ax1.set_xticklabels([_ctx_label(c) for c in contexts])
    ax1.set_yticks(np.arange(len(depths)))
    ax1.set_yticklabels([f"{d}%" for d in depths])
    ax1.set_xlabel("Target Context Length (Actual Prompt >= Target, Uncached)")
    ax1.set_ylabel("Needle Depth in Haystack")
    ax1.set_title(f"MIX8-32 256K NIAH Recall ({data['arms']['mix8']['passed']}/{data['arms']['mix8']['n_cells']})")
    ax1.grid(False)
    for i in range(len(depths)):
        for j in range(len(contexts)):
            txt_color = "black" if grid[i, j] > 50 else "white"
            ax1.text(j, i, annots[i][j], ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.04)
    cbar.set_label("Exact Recall (%)", labelpad=8)

    mean_ttft = [float(np.mean([cell_map[(ctx, d)]["ttft_s"] for d in depths])) for ctx in contexts]
    mean_pp = [float(np.mean([cell_map[(ctx, d)]["prefill_tok_s"] for d in depths])) for ctx in contexts]
    mean_ptok_k = [float(np.mean([cell_map[(ctx, d)]["prompt_tokens"] for d in depths])) / 1024.0 for ctx in contexts]

    l1 = ax2.plot(mean_ptok_k, mean_ttft, color="#1f77b4", marker="o", linewidth=2.0, label="Cold TTFT (s)")
    ax2.set_xlabel("Actual Cold Prompt Length (x1024 tokens)")
    ax2.set_ylabel("Cold TTFT (seconds)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_ylim(0, max(mean_ttft) * 1.16)
    for xk, yt in zip(mean_ptok_k, mean_ttft):
        ax2.annotate(f"{yt:.1f}s", xy=(xk, yt), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.2, color="#1f77b4")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l2 = ax2_r.plot(mean_ptok_k, mean_pp, color="#d62728", marker="s", linestyle="--", linewidth=2.0, label="Prefill Rate (tok/s)")
    ax2_r.set_ylabel("Cold Prefill Throughput (tok/s)", color="#d62728")
    ax2_r.tick_params(axis="y", labelcolor="#d62728")
    ax2_r.set_ylim(0, max(mean_pp) * 1.25)
    for xk, yp in zip(mean_ptok_k, mean_pp):
        ax2_r.annotate(f"{yp:.0f}", xy=(xk, yp), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8.2, color="#d62728")

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", frameon=True, fontsize=8.8)
    ax2.set_title("Cold Uncached Prefill Scaling up to 256K")

    fig.suptitle("Full-Depth 256K Context Recall & Cold Prefill Latency (cached_tokens = 0)", fontsize=13, fontweight="bold")
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Tier 1 & Tier 2 benchmark figures.")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--only", default="", help="Comma-separated subset: kld,public,niah")
    args = parser.parse_args()

    _configure_style()
    r = args.results_dir
    want = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else {"kld", "public", "niah"}
    generated: list[str] = []

    if "kld" in want and (r / "kld_ppl_summary.json").is_file():
        plot_quant_kld_pareto(
            r / "kld_ppl_summary.json",
            r / "basalt_bench_3pack.json",
            r / "pareto_quant_kld_speed.png",
        )
        generated.append("pareto_quant_kld_speed.png")
    if "public" in want and (r / "humaneval_plus_summary.json").is_file() and (r / "math500_summary.json").is_file():
        plot_public_benchmarks(
            r / "humaneval_plus_summary.json",
            r / "math500_summary.json",
            r / "public_benchmarks_comparison.png",
        )
        generated.append("public_benchmarks_comparison.png")
    if "niah" in want and (r / "niah_256k_summary.json").is_file():
        plot_niah_256k(r / "niah_256k_summary.json", r / "niah_256k_heatmap.png")
        generated.append("niah_256k_heatmap.png")

    print("Generated charts in", r, "->", generated)


if __name__ == "__main__":
    main()
