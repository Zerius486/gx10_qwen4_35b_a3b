"""Analyze DDT Phase A offline DFlash2 tree traces and measured GB10 verify latencies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_trace(path: Path) -> list[dict[str, object]]:
    """Load contiguous per-token DFlash2 trace records sorted cleanly by pos."""
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        raise ValueError(f"Empty trace: {path}")
    # Verify monotonic pos sequence; take longest contiguous run if multiple requests shared file
    best_run: list[dict[str, object]] = []
    cur_run: list[dict[str, object]] = []
    for r in rows:
        if not cur_run or int(r["pos"]) == int(cur_run[-1]["pos"]) + 1:
            cur_run.append(r)
        else:
            if len(cur_run) > len(best_run):
                best_run = cur_run
            cur_run = [r]
    if len(cur_run) > len(best_run):
        best_run = cur_run
    return best_run


def _simulate_chain(rows: list[dict[str, object]], max_draft: int = 7) -> dict[str, object]:
    """Simulate exact greedy chain speculative decoding trajectory along trace anchors."""
    anchors = {int(r["pos"]): int(r["anchor"]) for r in rows}
    pos0 = int(rows[0]["pos"])
    max_pos = int(rows[-1]["pos"])
    by_pos = {int(r["pos"]): r for r in rows}

    cur = pos0
    steps = 0
    matched_list: list[int] = []
    # Require full max_draft future ground-truth tokens so trajectory comparison is unbiased
    stop_at = max_pos - max_draft
    while cur <= stop_at:
        r = by_pos[cur]
        chain = r["chain"]
        m = 0
        for d in range(1, min(max_draft, len(chain)) + 1):
            if int(chain[d - 1]) == anchors[cur + d]:
                m = d
            else:
                break
        matched_list.append(m)
        steps += 1
        cur += 1 + m

    arr = np.asarray(matched_list, dtype=np.float64)
    return {
        "steps": steps,
        "tokens_covered": cur - pos0,
        "mean_drafts_accepted": float(arr.mean()),
        "mat_tokens_per_step": float(1.0 + arr.mean()),
        "matched_hist": {str(k): int((arr == k).sum()) for k in range(max_draft + 1)},
    }


def _simulate_tree(rows: list[dict[str, object]], tree_size: int, max_draft: int = 7) -> dict[str, object]:
    """Simulate exact UBTree speculative decoding trajectory vs chain on the same positions."""
    anchors = {int(r["pos"]): int(r["anchor"]) for r in rows}
    pos0 = int(rows[0]["pos"])
    max_pos = int(rows[-1]["pos"])
    by_pos = {int(r["pos"]): r for r in rows}

    key = str(tree_size)
    cur = pos0
    steps = 0
    matched_tree: list[int] = []
    matched_chain_same_step: list[int] = []
    tree_max_depths: list[int] = []
    tree_branch_nodes: list[int] = []

    # First pass: exact trajectory walk using tree[T]
    stop_at = max_pos - max_draft
    while cur <= stop_at:
        r = by_pos[cur]
        tr = r["trees"][key]
        toks = tr["tok"]
        pars = tr["par"]
        deps = tr["dep"]

        # Assert node 0 matches anchor
        if int(toks[0]) != int(r["anchor"]):
            raise ValueError(f"Anchor mismatch at pos={cur}: tree[0]={toks[0]} vs {r['anchor']}")

        # Walk greedy tree match starting from root node 0
        u = 0
        m = 0
        for d in range(1, max_draft + 1):
            tgt = anchors[cur + d]
            nxt = -1
            for idx in range(1, len(toks)):
                if int(pars[idx]) == u and int(toks[idx]) == tgt:
                    nxt = idx
                    break
            if nxt >= 0:
                u = nxt
                m = d
            else:
                break

        # Compare at this exact anchor against chain(8)
        mc = 0
        chain = r["chain"]
        for d in range(1, min(max_draft, len(chain)) + 1):
            if int(chain[d - 1]) == anchors[cur + d]:
                mc = d
            else:
                break

        matched_tree.append(m)
        matched_chain_same_step.append(mc)
        tree_max_depths.append(max(int(x) for x in deps))
        tree_branch_nodes.append(sum(1 for idx in range(1, len(pars)) if int(pars[idx]) != idx - 1))
        steps += 1
        cur += 1 + m

    arr_t = np.asarray(matched_tree, dtype=np.float64)
    arr_c = np.asarray(matched_chain_same_step, dtype=np.float64)
    beats = int((arr_t > arr_c).sum())
    return {
        "tree_size": tree_size,
        "steps": steps,
        "tokens_covered": cur - pos0,
        "mean_drafts_accepted": float(arr_t.mean()),
        "mat_tokens_per_step": float(1.0 + arr_t.mean()),
        "mean_tree_depth": float(np.mean(tree_max_depths)),
        "mean_nonchain_nodes": float(np.mean(tree_branch_nodes)),
        "steps_tree_gt_chain": beats,
        "pct_steps_tree_gt_chain": 100.0 * beats / max(1, steps),
        "matched_hist": {str(k): int((arr_t == k).sum()) for k in range(max_draft + 1)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze DDT Phase A traces and predict GB10 net speedup.")
    parser.add_argument("--trace", action="append", nargs=2, metavar=("NAME", "JSONL_PATH"), required=True)
    parser.add_argument("--latency", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    lat_data = json.loads(args.latency.read_text(encoding="utf-8"))
    lat_by_t = {int(k): float(v["median_ms"]) for k, v in lat_data["window_latency_ms"].items()}
    base_lat8 = lat_by_t[8]

    summary: dict[str, object] = {
        "benchmark": "ddt_phase_a_empirical_gate",
        "window_latency_ms": lat_data["window_latency_ms"],
        "fixtures": {},
    }

    for name, path_s in args.trace:
        rows = _load_trace(Path(path_s))
        chain_res = _simulate_chain(rows)
        base_mat = float(chain_res["mat_tokens_per_step"])

        trees_res: dict[str, object] = {}
        print(f"\n=== {name} ({len(rows)} tokens, chain8 MAT={base_mat:.3f}) ===")
        for t_sz in (8, 12, 16, 20, 24):
            tr = _simulate_tree(rows, t_sz)
            mat = float(tr["mat_tokens_per_step"])
            mat_ratio = mat / base_mat
            lat_ms = lat_by_t.get(t_sz)
            if lat_ms is not None:
                lat_ratio = lat_ms / base_lat8
                pred_speedup = mat_ratio / lat_ratio
                tr["latency_ms"] = lat_ms
                tr["latency_ratio_vs_8"] = round(lat_ratio, 4)
                tr["predicted_net_speedup"] = round(pred_speedup, 4)
                sp_str = f"{(pred_speedup - 1.0) * 100:+.1f}% (lat={lat_ms:.2f}ms, x{lat_ratio:.3f})"
            else:
                sp_str = "no latency entry"
            trees_res[str(t_sz)] = tr
            print(
                f"  Tree({t_sz:2d}): MAT={mat:.3f} ({(mat_ratio - 1.0)*100:+.1f}%), "
                f"max_dep={tr['mean_tree_depth']:.2f}, beats={tr['pct_steps_tree_gt_chain']:.1f}%, net={sp_str}"
            )

        summary["fixtures"][name] = {
            "n_tokens": len(rows),
            "chain8": chain_res,
            "trees": trees_res,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
