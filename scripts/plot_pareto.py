"""Summarize benchmark & quality runs and plot clean Pareto frontier charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from tabulate import tabulate

_DISPLAY_NAMES: dict[str, str] = {
    "vllm_fp8_base": "vLLM FP8 (base)",
    "vllm_fp8_mtp3": "vLLM FP8 + MTP3",
    "sglang_fp8_mtp3": "SGLang FP8 + MTP3",
    "sglang_fp8_dflash2": "SGLang FP8 + DFlash2",
    "basalt_mxfp8_dflash2_opt": "Basalt MXFP8 + DFlash2 (int8 KV)",
    "basalt_mxfp8_dflash2_kvfp16": "Basalt MXFP8 + DFlash2 (fp16 KV)",
    "basalt_q8_0_dflash2": "Basalt Q8_0 + DFlash2 (int8 KV)",
}

_SHORT_NAMES: dict[str, str] = {
    "vllm_fp8_base": "vLLM base",
    "vllm_fp8_mtp3": "vLLM MTP3",
    "sglang_fp8_mtp3": "SGLang MTP3",
    "sglang_fp8_dflash2": "SGLang DFlash2",
    "basalt_mxfp8_dflash2_opt": "Basalt MXFP8 (int8)",
    "basalt_mxfp8_dflash2_kvfp16": "Basalt MXFP8 (fp16)",
    "basalt_q8_0_dflash2": "Basalt Q8_0 (int8)",
}

_ENGINE_STYLE: dict[str, tuple[str, str]] = {
    "basalt_q8_0_dflash2": ("#d62728", "o"),
    "basalt_mxfp8_dflash2_opt": ("#ff7f0e", "s"),
    "basalt_mxfp8_dflash2_kvfp16": ("#e6ab02", "D"),
    "sglang_fp8_mtp3": ("#1f77b4", "^"),
    "sglang_fp8_dflash2": ("#17becf", "v"),
    "vllm_fp8_mtp3": ("#9467bd", "P"),
    "vllm_fp8_base": ("#7f7f7f", "X"),
}


def _display_name(tag: str, short: bool = False) -> str:
    """Return human-readable label for a benchmark tag."""
    mapping = _SHORT_NAMES if short else _DISPLAY_NAMES
    return mapping.get(tag, tag)


def _style_for(tag: str) -> tuple[str, str]:
    """Return consistent (color, marker) pair for a tag."""
    return _ENGINE_STYLE.get(tag, ("#4c72b0", "o"))


def _spread_y(values: list[float], min_gap: float, y_lo: float, y_hi: float) -> list[float]:
    """Adjust sorted or arbitrary y-positions so adjacent labels stay at least min_gap apart."""
    if not values:
        return []
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    placed = [val for _, val in indexed]
    for i in range(1, len(placed)):
        if placed[i] - placed[i - 1] < min_gap:
            placed[i] = placed[i - 1] + min_gap
    if placed[-1] > y_hi:
        shift = placed[-1] - y_hi
        placed = [p - shift for p in placed]
        for i in range(len(placed) - 2, -1, -1):
            if placed[i + 1] - placed[i] < min_gap:
                placed[i] = placed[i + 1] - min_gap
    if placed[0] < y_lo:
        placed[0] = y_lo
        for i in range(1, len(placed)):
            if placed[i] - placed[i - 1] < min_gap:
                placed[i] = min(y_hi, placed[i - 1] + min_gap)
    out = [0.0] * len(values)
    for (orig_idx, _), y_val in zip(indexed, placed):
        out[orig_idx] = y_val
    return out


def _pareto_frontier_max_max(
    points: list[dict[str, float | str]], x_key: str, y_key: str
) -> list[dict[str, float | str]]:
    """Return non-dominated points maximizing both x_key and y_key."""
    ordered = sorted(points, key=lambda p: (-float(p[x_key]), -float(p[y_key])))
    frontier: list[dict[str, float | str]] = []
    best_y = float("-inf")
    for pt in ordered:
        y = float(pt[y_key])
        if y >= best_y:
            frontier.append(pt)
            best_y = y
    return sorted(frontier, key=lambda p: float(p[x_key]))


def _pareto_frontier_min_max(
    points: list[dict[str, float | str]], x_key: str, y_key: str
) -> list[dict[str, float | str]]:
    """Return non-dominated points minimizing x_key and maximizing y_key."""
    ordered = sorted(points, key=lambda p: (float(p[x_key]), -float(p[y_key])))
    frontier: list[dict[str, float | str]] = []
    best_y = float("-inf")
    for pt in ordered:
        y = float(pt[y_key])
        if y > best_y:
            frontier.append(pt)
            best_y = y
    return frontier


def _load_records(results_dir: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Load speed JSONs and quality JSONs from results_dir."""
    speed: list[dict[str, object]] = []
    quality: list[dict[str, object]] = []
    for path in sorted(results_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if path.name.startswith("quality_") and "eval_score" in data:
            quality.append(data)
        elif "tag" in data and "decode_tok_s_mean" in data:
            speed.append(data)
    return speed, quality


def _cold_ttft(record: dict[str, object]) -> float:
    """Return cold-start TTFT (request 0) when available, else ttft_p50_s."""
    per_req = record.get("per_request")
    if isinstance(per_req, list) and per_req:
        first = per_req[0]
        if isinstance(first, dict) and "ttft_s" in first:
            return float(first["ttft_s"])
    return float(record["ttft_p50_s"])


def _plot_speed_concurrency(speed_records: list[dict[str, object]], results_dir: Path) -> None:
    """Plot Chart 1: Single-stream decode vs peak concurrent throughput."""
    by_tag_c: dict[str, dict[int, float]] = {}
    for r in speed_records:
        if int(r.get("prompt_tokens_target", 0)) == 1024 and r.get("reasoning_effort") == "off":
            conc = int(r.get("concurrency", 1))
            by_tag_c.setdefault(str(r["tag"]), {})[conc] = float(
                r["aggregate_tok_s"] if conc > 1 else r["decode_tok_s_mean"]
            )
    pts_c = [
        {"tag": tag, "c1_decode": vals[1], "c_max_agg": max(vals.get(8, 0.0), vals.get(4, 0.0))}
        for tag, vals in by_tag_c.items()
        if 1 in vals and (4 in vals or 8 in vals)
    ]
    if not pts_c:
        return

    frontier = _pareto_frontier_max_max(pts_c, "c1_decode", "c_max_agg")
    frontier_tags = {str(p["tag"]) for p in frontier}

    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    for p in pts_c:
        tag = str(p["tag"])
        color, marker = _style_for(tag)
        is_frontier = tag in frontier_tags
        ax.scatter(
            float(p["c1_decode"]),
            float(p["c_max_agg"]),
            s=95 if is_frontier else 70,
            color=color,
            marker=marker,
            edgecolors="#d62728" if is_frontier else "white",
            linewidths=1.8 if is_frontier else 0.8,
            zorder=4,
        )

    ax.plot(
        [float(p["c1_decode"]) for p in frontier],
        [float(p["c_max_agg"]) for p in frontier],
        color="#d62728",
        linewidth=2.0,
        linestyle="-",
        zorder=3,
        label="Pareto Frontier",
    )

    label_coords: dict[str, tuple[float, float, str]] = {
        "vllm_fp8_base": (25.5, 134.0, "left"),
        "vllm_fp8_mtp3": (39.5, 100.0, "left"),
        "sglang_fp8_dflash2": (47.5, 123.0, "left"),
        "sglang_fp8_mtp3": (47.5, 152.0, "left"),
        "basalt_mxfp8_dflash2_opt": (65.5, 272.0, "right"),
        "basalt_q8_0_dflash2": (80.5, 250.0, "right"),
    }
    label_box = {"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#dddddd", "alpha": 0.90, "lw": 0.7}
    arrow_kw = {"arrowstyle": "-", "color": "#666666", "lw": 0.85, "shrinkA": 2, "shrinkB": 5}

    for p in pts_c:
        tag = str(p["tag"])
        x, y = float(p["c1_decode"]), float(p["c_max_agg"])
        tx, ty, ha = label_coords.get(tag, (x + 1.5, y + 6.0, "left"))
        label_txt = f"{_display_name(tag, short=True)}\n({x:.1f}, {y:.1f} tok/s)"
        ax.annotate(
            label_txt,
            xy=(x, y),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=8.5,
            fontweight="bold" if tag in frontier_tags else "normal",
            bbox=label_box,
            arrowprops=arrow_kw,
            zorder=5,
        )

    stress_rec = next(
        (
            r
            for r in speed_records
            if str(r.get("tag")) == "basalt_q8_0_dflash2"
            and int(r.get("concurrency", 0)) == 8
            and int(r.get("prompt_tokens_target", 0)) == 8192
            and r.get("reasoning_effort") == "off"
        ),
        None,
    )
    if stress_rec is not None:
        stress_agg = float(stress_rec["aggregate_tok_s"])
        stress_dec = float(stress_rec["decode_tok_s_mean"])
        stress_ttft = float(stress_rec["ttft_p50_s"])
        stress_gib = float(stress_rec["mem_used_peak_mib"]) / 1024.0
        swap_before = int(
            stress_rec.get("telemetry_before", {}).get("memory", {}).get("swap_used_mib", 0)
        )
        swap_growth = max(0, int(stress_rec.get("swap_used_peak_mib", swap_before)) - swap_before)
        stress_txt = (
            "Long-Context Stress (c=8, p=8192, effort=off):\n"
            f"Basalt Q8_0: {stress_agg:.1f} tok/s agg ({stress_dec:.1f} tok/s/req)\n"
            f"TTFT p50 = {stress_ttft:.3f}s | {stress_gib:.1f} GiB UMA | {swap_growth} MiB swap growth"
        )
        ax.text(
            0.025,
            0.82,
            stress_txt,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.35", "fc": "#f8f9fa", "ec": "#cccccc", "alpha": 0.95},
        )

    legend_handles = [
        Line2D([0], [0], color="#d62728", lw=2.0, marker="o", markerfacecolor="white", label="Pareto Frontier"),
        Line2D([0], [0], color="none", marker="o", markerfacecolor="#555555", markeredgecolor="#d62728", markeredgewidth=1.8, markersize=8, label="Pareto-Optimal Profile"),
        Line2D([0], [0], color="none", marker="o", markerfacecolor="#7f7f7f", markersize=7, label="Dominated Profile"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8.5, framealpha=0.92)
    ax.set_xlim(23.5, 91.0)
    ax.set_ylim(90.0, 318.0)
    ax.set_xlabel("Single-Stream Decode Speed (c=1, prompt=1024, tok/s)", fontsize=10)
    ax.set_ylabel("Peak Concurrent Throughput (c=4/8, tok/s)", fontsize=10)
    ax.set_title("Qwen4-35B-A3B (256K Ctx, GB10): Single-Stream vs Concurrent Throughput", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(results_dir / "pareto_speed_concurrency.png", dpi=180)
    plt.close(fig)


def _plot_context_scaling(speed_records: list[dict[str, object]], results_dir: Path) -> None:
    """Plot Chart 2: Cold Prefill TTFT and Decode Speed vs Context Length (2 panels)."""
    by_tag_ctx: dict[str, list[tuple[int, float, float]]] = {}
    for r in speed_records:
        if int(r.get("concurrency", 1)) == 1 and r.get("reasoning_effort") == "off":
            p_tok = int(r.get("prompt_tokens_target", 0))
            by_tag_ctx.setdefault(str(r["tag"]), []).append(
                (p_tok, _cold_ttft(r), float(r["decode_tok_s_mean"]))
            )
    if not by_tag_ctx:
        return

    fig, (ax_ttft, ax_dec) = plt.subplots(1, 2, figsize=(12.8, 5.8))
    series_order = [
        "basalt_q8_0_dflash2",
        "basalt_mxfp8_dflash2_opt",
        "basalt_mxfp8_dflash2_kvfp16",
        "sglang_fp8_mtp3",
        "sglang_fp8_dflash2",
        "vllm_fp8_mtp3",
        "vllm_fp8_base",
    ]
    ordered_tags = [t for t in series_order if t in by_tag_ctx] + [
        t for t in sorted(by_tag_ctx) if t not in series_order
    ]

    right_ttft: list[tuple[str, float, float, str]] = []
    right_dec: list[tuple[str, float, float, str]] = []
    handles = []
    labels = []

    for tag in ordered_tags:
        pts_sorted = sorted(by_tag_ctx[tag])
        xs = [p[0] for p in pts_sorted]
        ttfts = [p[1] for p in pts_sorted]
        decs = [p[2] for p in pts_sorted]
        color, marker = _style_for(tag)
        lw = 2.2 if tag.startswith("basalt_") and "kvfp16" not in tag else 1.7
        line, = ax_ttft.plot(xs, ttfts, color=color, marker=marker, linewidth=lw, markersize=5.5)
        ax_dec.plot(xs, decs, color=color, marker=marker, linewidth=lw, markersize=5.5)
        handles.append(line)
        labels.append(_display_name(tag))
        right_ttft.append((tag, float(xs[-1]), float(ttfts[-1]), color))
        right_dec.append((tag, float(xs[-1]), float(decs[-1]), color))

    for ax, title, ylabel, ylim in (
        (ax_ttft, "Cold Prefill TTFT vs Context Length", "Cold TTFT (s, lower is better)", (-1.0, 32.0)),
        (ax_dec, "Single-Stream Decode Speed vs Context Length", "Decode Speed (tok/s, higher is better)", (25.0, 93.0)),
    ):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024, 8192, 32768, 131072])
        ax.set_xticklabels(["1K", "8K", "32K", "131K"])
        ax.set_xlim(750, 290000)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Prompt Length (target tokens, log2 scale)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, alpha=0.25)

    # Spread end-of-line annotations vertically on both panels so zero labels touch.
    ttft_y = _spread_y([item[2] for item in right_ttft], min_gap=2.1, y_lo=1.5, y_hi=30.0)
    for (tag, lx, ly, color), ty in zip(right_ttft, ttft_y):
        x_off = 1.08 if tag == "vllm_fp8_base" else 1.12
        y_pos = ly - 1.6 if tag == "vllm_fp8_base" else ty
        ax_ttft.annotate(
            f"{_SHORT_NAMES.get(tag, tag)}: {ly:.1f}s",
            xy=(lx, ly),
            xytext=(lx * x_off, y_pos),
            ha="left",
            va="center",
            fontsize=7.6,
            color=color,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7, "shrinkB": 3},
        )

    dec_y = _spread_y([item[2] for item in right_dec], min_gap=4.2, y_lo=28.0, y_hi=89.0)
    for (tag, lx, ly, color), ty in zip(right_dec, dec_y):
        x_off = 1.08 if tag == "vllm_fp8_base" else 1.12
        y_pos = ly - 2.6 if tag == "vllm_fp8_base" else ty
        ax_dec.annotate(
            f"{_SHORT_NAMES.get(tag, tag)}: {ly:.1f}",
            xy=(lx, ly),
            xytext=(lx * x_off, y_pos),
            ha="left",
            va="center",
            fontsize=7.6,
            color=color,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7, "shrinkB": 3},
        )

    fig.suptitle("Qwen4-35B-A3B Context Scaling (c=1, reasoning_effort=off)", fontsize=12, fontweight="bold", y=0.98)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.935),
        fontsize=8.2,
        framealpha=0.95,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.83))
    fig.savefig(results_dir / "ttft_vs_context.png", dpi=180)
    plt.close(fig)


def _plot_quality_pareto(quality_records: list[dict[str, object]], results_dir: Path) -> None:
    """Plot Chart 3: Quality vs End-to-End Latency Pareto Frontier."""
    qpts = [
        {
            "tag": str(q["tag"]),
            "effort": str(q["reasoning_effort"]),
            "label": f"{q['tag']} ({q['reasoning_effort']})",
            "mean_latency_s": float(q["mean_latency_s"]),
            "eval_score": float(q["eval_score"]),
        }
        for q in quality_records
    ]
    if not qpts:
        return

    q_frontier = _pareto_frontier_min_max(qpts, "mean_latency_s", "eval_score")
    frontier_labels = {str(p["label"]) for p in q_frontier}
    effort_marker = {"off": "o", "low": "s", "high": "^"}

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    for p in qpts:
        tag = str(p["tag"])
        effort = str(p["effort"])
        lbl = str(p["label"])
        color, _ = _style_for(tag)
        marker = effort_marker.get(effort, "o")
        is_frontier = lbl in frontier_labels
        ax.scatter(
            float(p["mean_latency_s"]),
            float(p["eval_score"]),
            s=95 if is_frontier else 72,
            color=color,
            marker=marker,
            edgecolors="#d62728" if is_frontier else "white",
            linewidths=1.8 if is_frontier else 0.8,
            zorder=4,
        )

    ax.plot(
        [float(p["mean_latency_s"]) for p in q_frontier],
        [float(p["eval_score"]) for p in q_frontier],
        color="#d62728",
        linewidth=2.0,
        zorder=3,
    )

    label_coords: dict[str, tuple[float, float, str]] = {
        "sglang_fp8_mtp3 (low)": (6.15, 90.6, "left"),
        "basalt_q8_0_dflash2 (low)": (3.45, 88.2, "left"),
        "basalt_mxfp8_dflash2_kvfp16 (low)": (3.60, 84.8, "left"),
        "basalt_mxfp8_dflash2_opt (low)": (3.60, 82.0, "left"),
        "basalt_mxfp8_dflash2_opt (high)": (4.95, 79.4, "left"),
        "basalt_q8_0_dflash2 (high)": (4.95, 76.7, "left"),
        "basalt_q8_0_dflash2 (off)": (3.45, 75.5, "left"),
        "basalt_mxfp8_dflash2_opt (off)": (3.45, 72.8, "left"),
        "sglang_fp8_mtp3 (off)": (5.85, 75.0, "left"),
        "sglang_fp8_mtp3 (high)": (8.09, 75.5, "center"),
        "vllm_fp8_mtp3 (high)": (9.20, 84.0, "center"),
    }
    label_box = {"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#dddddd", "alpha": 0.90, "lw": 0.7}
    arrow_kw = {"arrowstyle": "-", "color": "#666666", "lw": 0.85, "shrinkA": 2, "shrinkB": 5}

    for p in qpts:
        tag = str(p["tag"])
        effort = str(p["effort"])
        lbl = str(p["label"])
        x, y = float(p["mean_latency_s"]), float(p["eval_score"])
        tx, ty, ha = label_coords.get(lbl, (x + 0.2, y + 0.8, "left"))
        star = "*" if lbl == "basalt_q8_0_dflash2 (low)" else ""
        text = f"{_display_name(tag, short=True)} ({effort}){star} [{x:.2f}s, {y:.1f}]"
        ax.annotate(
            text,
            xy=(x, y),
            xytext=(tx, ty),
            ha=ha,
            va="center",
            fontsize=8.2,
            fontweight="bold" if lbl in frontier_labels else "normal",
            bbox=label_box,
            arrowprops=arrow_kw,
            zorder=5,
        )

    legend_handles = [
        Line2D([0], [0], color="#d62728", lw=2.0, label="Pareto Frontier"),
        Line2D([0], [0], color="none", marker="o", markerfacecolor="#555555", markersize=7, label="effort = off"),
        Line2D([0], [0], color="none", marker="s", markerfacecolor="#555555", markersize=7, label="effort = low"),
        Line2D([0], [0], color="none", marker="^", markerfacecolor="#555555", markersize=7, label="effort = high"),
        Line2D([0], [0], color="none", marker="s", markerfacecolor="white", markeredgecolor="#d62728", markeredgewidth=1.8, markersize=7, label="Red outline = Pareto-Optimal"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8.3, framealpha=0.95)
    ax.set_xlim(2.1, 10.6)
    ax.set_ylim(71.5, 93.2)
    ax.set_xlabel("Mean End-to-End Latency per Task (s, lower is better)", fontsize=10)
    ax.set_ylabel("Composite Quality Score (0-100, higher is better)", fontsize=10)
    ax.set_title("Qwen4-35B-A3B (256K Ctx, GB10): Latency vs Quality Pareto Frontier", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.25)

    footnote = (
        "* Basalt Q8_0 (low, warmed up): 26/30 passed (87.5 score) — math 10/10 & NIAH 4/4 (100%), "
        "code 7/8 (87.5%), free-form JSON 5/8 (62.5%)."
    )
    fig.text(0.5, 0.012, footnote, ha="center", va="bottom", fontsize=7.8, color="#444444")
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    fig.savefig(results_dir / "pareto_effort_quality_latency.png", dpi=180)
    plt.close(fig)


def main() -> None:
    """Print summary tables and generate Pareto PNG charts."""
    parser = argparse.ArgumentParser(description="Plot Pareto charts from benchmark JSON files.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    speed_records, quality_records = _load_records(args.results_dir)
    if not speed_records and not quality_records:
        print(f"No benchmark JSON files found in {args.results_dir}")
        return

    if speed_records:
        rows = [
            [
                r["tag"],
                r.get("concurrency", 1),
                r.get("prompt_tokens_target", 0),
                r.get("reasoning_effort", "off"),
                f"{float(r['decode_tok_s_mean']):.2f}",
                f"{float(r['aggregate_tok_s']):.2f}",
                f"{float(r['ttft_p50_s']):.3f}",
                f"{_cold_ttft(r):.3f}",
                r.get("mem_used_peak_mib", "-"),
                r.get("swap_used_peak_mib", "-"),
            ]
            for r in speed_records
        ]
        print("=== SPEED BENCHMARKS ===")
        print(
            tabulate(
                rows,
                headers=[
                    "Tag",
                    "Conc",
                    "PromptTok",
                    "Effort",
                    "Decode(tok/s)",
                    "Agg(tok/s)",
                    "TTFT_p50(s)",
                    "ColdTTFT(s)",
                    "MemPeak(MiB)",
                    "Swap(MiB)",
                ],
                tablefmt="github",
            )
        )
        _plot_speed_concurrency(speed_records, args.results_dir)
        _plot_context_scaling(speed_records, args.results_dir)

    if quality_records:
        qrows = []
        for q in quality_records:
            cats = q.get("category_scores") or {}
            assert isinstance(cats, dict)
            qrows.append(
                [
                    q["tag"],
                    q["reasoning_effort"],
                    f"{q['items_passed']}/{q['items_total']}",
                    f"{float(q['eval_score']):.1f}",
                    f"{float(cats.get('math', 0.0)):.0f}",
                    f"{float(cats.get('code', 0.0)):.0f}",
                    f"{float(cats.get('tool_json', 0.0)):.0f}",
                    f"{float(cats.get('niah', 0.0)):.0f}",
                    f"{float(q['mean_latency_s']):.2f}",
                    f"{float(q['mean_completion_tokens']):.0f}",
                ]
            )
        print("\n=== QUALITY & REASONING EFFORT ===")
        print(
            tabulate(
                qrows,
                headers=[
                    "Tag",
                    "Effort",
                    "Pass",
                    "Score",
                    "Math%",
                    "Code%",
                    "JSON%",
                    "NIAH%",
                    "MeanLat(s)",
                    "MeanOutTok",
                ],
                tablefmt="github",
            )
        )
        _plot_quality_pareto(quality_records, args.results_dir)


if __name__ == "__main__":
    main()
