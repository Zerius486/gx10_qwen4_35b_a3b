"""DDT Phase A2: Apples-to-apples empirical gate comparing Adaptive Chain (DraftPolicy) vs Adaptive Tree."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

CHANCE_EDGES = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)
CHANCE_DECAY = 0.98
CHANCE_PRIOR_N = 10.0

DEFAULT_FLAGS = (
    "--kv",
    "int8",
    "--mmap-experts",
    "--prompt-cache",
    "0",
    "--max-context",
    "16384",
    "--exp",
    "q8_tile_min=256",
)


def _chance_bin(p: float) -> int:
    b = 0
    while b < len(CHANCE_EDGES) and p >= CHANCE_EDGES[b]:
        b += 1
    return b


class OnlineCalibrator:
    """Replicate DraftPolicy's 9-bin empirical acceptance estimator for chain conf or tree edge_p."""

    def __init__(self, online: bool = True) -> None:
        self.online = online
        self.ok = [0.0] * (len(CHANCE_EDGES) + 1)
        self.n = [0.0] * (len(CHANCE_EDGES) + 1)

    def rate(self, p: float) -> float:
        c = min(1.0, max(0.0, float(p)))
        if not self.online:
            return c
        b = _chance_bin(c)
        return (self.ok[b] + CHANCE_PRIOR_N * c) / (self.n[b] + CHANCE_PRIOR_N)

    def observe(self, p: float, accepted: bool) -> None:
        if not self.online:
            return
        b = _chance_bin(min(1.0, max(0.0, float(p))))
        self.ok[b] = CHANCE_DECAY * self.ok[b] + (1.0 if accepted else 0.0)
        self.n[b] = CHANCE_DECAY * self.n[b] + 1.0


def _start_serve(
    basalt_bin: Path,
    expert_profile: Path,
    model_path: Path,
    spec: int,
    suffix_draft: int,
    exp_flag: str,
    draft_log: Path | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.Popen[str]:
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    cmd = [
        str(basalt_bin),
        "--serve",
        "--model",
        str(model_path),
        "--expert-profile",
        str(expert_profile),
        "--drafter",
        "dflash2",
        "--kv",
        "int8",
        "--mmap-experts",
        "--prompt-cache",
        "0",
        "--max-context",
        "16384",
        "--spec",
        str(spec),
        "--suffix-draft",
        str(suffix_draft),
        "--exp",
        exp_flag,
    ]
    if draft_log is not None:
        if draft_log.exists():
            draft_log.unlink()
        cmd.extend(["--draft-log", str(draft_log)])
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith("READY"):
            return proc
    err_tail = proc.stderr.read() if proc.stderr else ""
    proc.kill()
    raise RuntimeError(f"Engine exited before READY (spec={spec}, exp={exp_flag}): {err_tail[-500:]}")


def _run_gen(proc: subprocess.Popen[str], max_new: int, prompt_ids: str, gen_keys: str = "") -> tuple[int, float]:
    assert proc.stdin is not None and proc.stdout is not None
    cmd = f"GEN {max_new} {gen_keys} {prompt_ids}".replace("  ", " ").strip()
    t0 = time.perf_counter()
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    out_toks = 0
    for line in proc.stdout:
        if line.startswith("ERR"):
            raise RuntimeError(f"GEN failed ({cmd[:40]}...): {line.strip()}")
        if line.startswith("DONE"):
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1].isdigit():
                out_toks = int(parts[1])
            break
    elapsed = time.perf_counter() - t0
    return out_toks, elapsed


def _stop_serve(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.stdin and proc.poll() is None:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()


def _parse_w_lines(lines: list[str]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 7 and parts[0] == "W":
            prep = float(parts[4])
            ver = float(parts[5])
            post = float(parts[6])
            rows.append(
                {
                    "T": int(parts[1]),
                    "a": int(parts[2]),
                    "from_sfx": int(parts[3]),
                    "prep_ms": prep,
                    "verify_ms": ver,
                    "post_ms": post,
                    "total_ms": prep + ver + post,
                }
            )
    return rows


def _summarize_rows(rows: list[dict[str, float]], wall_s: float | None = None, wall_toks: int | None = None) -> dict[str, object]:
    n = len(rows)
    if n == 0:
        return {"windows": 0}
    ts = [float(r["T"]) for r in rows]
    acc = [float(r["a"]) for r in rows]
    mats = [1.0 + float(r["a"]) for r in rows]
    vers = [float(r["verify_ms"]) for r in rows]
    tots = [float(r["total_ms"]) for r in rows]
    nonv = [float(r["prep_ms"]) + float(r["post_ms"]) for r in rows]
    sum_toks = sum(mats)
    sum_ms = sum(tots)
    hist = {str(k): sum(1 for a in acc if int(a) == k) for k in range(8)}
    res: dict[str, object] = {
        "windows": n,
        "tokens": int(sum_toks),
        "avg_T": round(statistics.mean(ts), 3),
        "mat_tokens_per_step": round(statistics.mean(mats), 3),
        "mean_verify_ms": round(statistics.mean(vers), 3),
        "mean_non_verify_ms": round(statistics.mean(nonv), 3),
        "mean_total_ms": round(statistics.mean(tots), 3),
        "window_tok_per_s": round(sum_toks / (sum_ms / 1000.0), 2) if sum_ms > 0 else 0.0,
        "a_hist": hist,
    }
    if wall_s is not None and wall_s > 0:
        res["wall_s"] = round(wall_s, 3)
        if wall_toks:
            res["wall_toks"] = wall_toks
            res["wall_tok_per_s"] = round(wall_toks / wall_s, 2)
    return res


def _load_contiguous_trace(path: Path) -> list[dict[str, object]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    best: list[dict[str, object]] = []
    cur: list[dict[str, object]] = []
    for r in rows:
        if not cur or int(r["pos"]) == int(cur[-1]["pos"]) + 1:
            cur.append(r)
        else:
            if len(cur) > len(best):
                best = cur
            cur = [r]
    if len(cur) > len(best):
        best = cur
    return best


def _eval_fixed_chain(rows: list[dict[str, object]], t_win: int, total_ms: dict[int, float]) -> dict[str, object]:
    by_pos = {int(r["pos"]): r for r in rows}
    anchors = {int(r["pos"]): int(r["anchor"]) for r in rows}
    cur = int(rows[0]["pos"])
    stop_at = int(rows[-1]["pos"]) - 7
    accepted_list: list[int] = []
    max_d = max(0, t_win - 1)
    while cur <= stop_at:
        r = by_pos[cur]
        chain = r["chain"]
        m = 0
        for d in range(1, min(max_d, len(chain)) + 1):
            if int(chain[d - 1]) == anchors[cur + d]:
                m = d
            else:
                break
        accepted_list.append(m)
        cur += 1 + m
    mat = 1.0 + (statistics.mean(accepted_list) if accepted_list else 0.0)
    ms = total_ms[t_win]
    return {
        "T": t_win,
        "steps": len(accepted_list),
        "tokens": cur - int(rows[0]["pos"]),
        "mat_tokens_per_step": round(mat, 4),
        "mean_total_ms": round(ms, 3),
        "pred_tok_per_s": round(mat * 1000.0 / ms, 2),
    }


def _eval_adaptive_chain(rows: list[dict[str, object]], total_ms: dict[int, float], online_cal: bool) -> dict[str, object]:
    by_pos = {int(r["pos"]): r for r in rows}
    anchors = {int(r["pos"]): int(r["anchor"]) for r in rows}
    cur = int(rows[0]["pos"])
    stop_at = int(rows[-1]["pos"]) - 7
    cal = OnlineCalibrator(online=online_cal)

    chosen_t: list[int] = []
    accepted_list: list[int] = []
    step_ms: list[float] = []
    while cur <= stop_at:
        r = by_pos[cur]
        conf = r["conf"]
        chain = r["chain"]

        # DraftPolicy::window on 1..8
        e = 1.0
        joint = 1.0
        best_r = 1.0 / total_ms[1]
        best_t = 1
        for t in range(2, min(8, len(conf) + 1) + 1):
            joint *= cal.rate(float(conf[t - 2]))
            e += joint
            ratio = e / total_ms[t]
            if ratio > best_r:
                best_r = ratio
                best_t = t

        m = 0
        for d in range(1, min(best_t - 1, len(chain)) + 1):
            if int(chain[d - 1]) == anchors[cur + d]:
                m = d
            else:
                break

        tested = min(best_t - 1, m + 1)
        for i in range(tested):
            cal.observe(float(conf[i]), i < m)

        chosen_t.append(best_t)
        accepted_list.append(m)
        step_ms.append(total_ms[best_t])
        cur += 1 + m

    mat = 1.0 + statistics.mean(accepted_list)
    mean_ms = statistics.mean(step_ms)
    return {
        "steps": len(accepted_list),
        "tokens": cur - int(rows[0]["pos"]),
        "avg_T": round(statistics.mean(chosen_t), 3),
        "mat_tokens_per_step": round(mat, 4),
        "mean_total_ms": round(mean_ms, 3),
        "pred_tok_per_s": round(mat * 1000.0 / mean_ms, 2),
        "T_hist": {str(t): sum(1 for x in chosen_t if x == t) for t in range(1, 9)},
    }


def _eval_fixed_tree(rows: list[dict[str, object]], tree_key: str, prefix_t: int, total_ms: dict[int, float]) -> dict[str, object]:
    by_pos = {int(r["pos"]): r for r in rows}
    anchors = {int(r["pos"]): int(r["anchor"]) for r in rows}
    cur = int(rows[0]["pos"])
    stop_at = int(rows[-1]["pos"]) - 7

    accepted_list: list[int] = []
    max_depths: list[int] = []
    causal_fallback = 0
    while cur <= stop_at:
        r = by_pos[cur]
        tr = r["trees"][tree_key]
        toks = tr["tok"][:prefix_t]
        pars = tr["par"][:prefix_t]
        deps = tr["dep"][:prefix_t]

        u = 0
        m = 0
        for d in range(1, 8):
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

        max_dep = max(int(x) for x in deps)
        if (max_dep + 1) * 8 >= len(toks) * 7:
            causal_fallback += 1
        max_depths.append(max_dep)
        accepted_list.append(m)
        cur += 1 + m

    mat = 1.0 + statistics.mean(accepted_list)
    ms = total_ms[prefix_t]
    return {
        "T": prefix_t,
        "steps": len(accepted_list),
        "tokens": cur - int(rows[0]["pos"]),
        "mat_tokens_per_step": round(mat, 4),
        "mean_max_depth": round(statistics.mean(max_depths), 2),
        "pct_causal_fallback": round(100.0 * causal_fallback / max(1, len(accepted_list)), 1),
        "mean_total_ms": round(ms, 3),
        "pred_tok_per_s": round(mat * 1000.0 / ms, 2),
    }


def _eval_adaptive_tree(
    rows: list[dict[str, object]],
    tree_key: str,
    max_t: int,
    total_ms: dict[int, float],
    online_cal: bool,
    oracle_rates: dict[int, float] | None = None,
) -> dict[str, object]:
    by_pos = {int(r["pos"]): r for r in rows}
    anchors = {int(r["pos"]): int(r["anchor"]) for r in rows}
    cur = int(rows[0]["pos"])
    stop_at = int(rows[-1]["pos"]) - 7
    cal = OnlineCalibrator(online=online_cal)

    chosen_t: list[int] = []
    accepted_list: list[int] = []
    step_ms: list[float] = []
    causal_fallback = 0
    edge_obs: dict[int, list[int]] = {b: [] for b in range(len(CHANCE_EDGES) + 1)}

    while cur <= stop_at:
        r = by_pos[cur]
        tr = r["trees"][tree_key]
        toks = tr["tok"]
        pars = tr["par"]
        deps = tr["dep"]
        edge_p = tr["p"]
        limit = min(max_t, len(toks))

        joint = [0.0] * limit
        joint[0] = 1.0
        exp_acc = 1.0
        best_r = 1.0 / total_ms[1]
        best_t = 1
        for u in range(1, limit):
            ep = float(edge_p[u])
            if oracle_rates is not None:
                rate = oracle_rates[_chance_bin(min(1.0, max(0.0, ep)))]
            else:
                rate = cal.rate(ep)
            joint[u] = joint[int(pars[u])] * rate
            exp_acc += joint[u]
            t_cand = u + 1
            ratio = exp_acc / total_ms[t_cand]
            if ratio > best_r:
                best_r = ratio
                best_t = t_cand

        # Verify against anchors inside subtree 0..best_t-1
        sub_toks = toks[:best_t]
        sub_pars = pars[:best_t]
        sub_deps = deps[:best_t]
        u = 0
        m = 0
        for d in range(1, 8):
            tgt = anchors[cur + d]
            nxt = -1
            # Observe all tested children of current accepted node u inside best_t
            children = [idx for idx in range(1, len(sub_toks)) if int(sub_pars[idx]) == u]
            for idx in children:
                hit = int(sub_toks[idx]) == tgt
                cal.observe(float(edge_p[idx]), hit)
                edge_obs[_chance_bin(min(1.0, max(0.0, float(edge_p[idx]))))].append(1 if hit else 0)
                if hit and nxt < 0:
                    nxt = idx
            if nxt >= 0:
                u = nxt
                m = d
            else:
                break

        max_dep = max(int(x) for x in sub_deps)
        if best_t == 1 or (max_dep + 1) * 8 >= best_t * 7:
            causal_fallback += 1

        chosen_t.append(best_t)
        accepted_list.append(m)
        step_ms.append(total_ms[best_t])
        cur += 1 + m

    mat = 1.0 + statistics.mean(accepted_list)
    mean_ms = statistics.mean(step_ms)
    bin_fit = {
        str(b): round(statistics.mean(v), 4) if v else None for b, v in edge_obs.items()
    }
    raw_bin_means = {b: statistics.mean(v) if len(v) >= 5 else (CHANCE_EDGES[b] if b < len(CHANCE_EDGES) else 1.0) for b, v in edge_obs.items()}
    return {
        "steps": len(accepted_list),
        "tokens": cur - int(rows[0]["pos"]),
        "avg_T": round(statistics.mean(chosen_t), 3),
        "mat_tokens_per_step": round(mat, 4),
        "pct_causal_or_single": round(100.0 * causal_fallback / max(1, len(accepted_list)), 1),
        "mean_total_ms": round(mean_ms, 3),
        "pred_tok_per_s": round(mat * 1000.0 / mean_ms, 2),
        "T_hist": {str(t): sum(1 for x in chosen_t if x == t) for t in range(1, max_t + 1)},
        "empirical_edge_bin_acc": bin_fit,
        "_raw_bin_means": raw_bin_means,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DDT Phase A2 Adaptive Gate on gx10.")
    parser.add_argument("--basalt-dir", type=Path, default=Path("~/Projects/basalt").expanduser())
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt").expanduser(),
    )
    parser.add_argument("--max-new", type=int, default=300)
    args = parser.parse_args()

    basalt_bin = args.basalt_dir / "bin" / "basalt"
    expert_profile = args.basalt_dir / "data" / "profiles" / "qwen4exp-40x256.prof"
    bench_dir = args.basalt_dir / "data" / "bench"
    res_dir = args.repo_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    lat_prev_path = res_dir / "ddt_latency_sweep.json"
    out_path = res_dir / "ddt_adaptive_gate.json"

    fixtures = [
        ("conv_greedy", "conv.ids", ""),
        ("conv_t06", "conv.ids", "temperature=0.6 top_p=0.95 top_k=20 seed=42"),
        ("struct_greedy", "struct.ids", ""),
        ("prose_greedy", "prose.ids", ""),
        ("prose_t06", "prose.ids", "temperature=0.6 top_p=0.95 top_k=20 seed=42"),
    ]
    prompts = {fname: (bench_dir / fname).read_text(encoding="utf-8").strip() for _, fname, _ in fixtures}

    subprocess.run(["systemctl", "--user", "stop", "basalt-qwen4.service"], check=False)
    time.sleep(2)

    tmp_files: list[Path] = []
    try:
        # ------------------------------------------------------------------
        # Part 1: Full Solo Window Latency Curve T=1..8 (--suffix-draft 0)
        # ------------------------------------------------------------------
        raw_by_t: dict[int, list[dict[str, float]]] = {}
        struct_ids = prompts["struct.ids"]
        for spec in (0, 2, 3, 4, 5, 6, 7, 8):
            log_p = Path(f"/tmp/ddt_lat_s{spec}.log")
            tmp_files.append(log_p)
            print(f"[Part 1] Measuring solo window cost --spec {spec} (--suffix-draft 0)...", flush=True)
            proc = _start_serve(basalt_bin, expert_profile, args.model_path, spec, 0, "q8_tile_min=256", log_p)
            try:
                _run_gen(proc, 220, struct_ids)
            finally:
                _stop_serve(proc)
            rows = _parse_w_lines(log_p.read_text(encoding="utf-8").splitlines())
            for r in rows[3:]:
                raw_by_t.setdefault(int(r["T"]), []).append(r)

        solo_curve: dict[int, dict[str, float]] = {}
        total_ms_map: dict[int, float] = {}
        verify_ms_map: dict[int, float] = {}
        for t_val in range(1, 9):
            vals = raw_by_t.get(t_val, [])
            if len(vals) < 3:
                raise RuntimeError(f"Missing sufficient samples for T={t_val}: got {len(vals)}")
            med_ver = statistics.median(r["verify_ms"] for r in vals)
            med_nonv = statistics.median(r["prep_ms"] + r["post_ms"] for r in vals)
            med_tot = statistics.median(r["total_ms"] for r in vals)
            solo_curve[t_val] = {
                "count": len(vals),
                "median_verify_ms": round(med_ver, 3),
                "median_non_verify_ms": round(med_nonv, 3),
                "median_total_ms": round(med_tot, 3),
                "mean_total_ms": round(statistics.mean(r["total_ms"] for r in vals), 3),
            }
            verify_ms_map[t_val] = med_ver
            total_ms_map[t_val] = med_tot

        # Extend to T=9..12 using Phase A calibrated T=12 delta (verify_ms_12 - verify_ms_8)
        lat_prev = json.loads(lat_prev_path.read_text(encoding="utf-8"))
        prev_v8 = float(lat_prev["window_latency_ms"]["8"]["median_ms"])
        prev_v12 = float(lat_prev["window_latency_ms"]["12"]["median_ms"])
        delta_8_to_12 = prev_v12 - prev_v8
        nonv_8 = solo_curve[8]["median_non_verify_ms"]
        for t_val in range(9, 13):
            frac = (t_val - 8) / 4.0
            ver_est = verify_ms_map[8] + frac * delta_8_to_12
            tot_est = total_ms_map[8] + frac * delta_8_to_12
            solo_curve[t_val] = {
                "count": 0,
                "median_verify_ms": round(ver_est, 3),
                "median_non_verify_ms": nonv_8,
                "median_total_ms": round(tot_est, 3),
                "source": "extrapolated_from_solo8_plus_phase_a_r12_delta",
            }
            verify_ms_map[t_val] = ver_est
            total_ms_map[t_val] = tot_est

        print("Solo latency curve total_ms(T):", {t: solo_curve[t]["median_total_ms"] for t in range(1, 13)}, flush=True)

        # ------------------------------------------------------------------
        # Part 2: Live Production Adaptive DraftPolicy Baseline
        # ------------------------------------------------------------------
        live_baselines: dict[str, dict[str, object]] = {}
        for mode_name, sfx_val in (("no_sfx", 0), ("with_sfx", 2)):
            log_p = Path(f"/tmp/ddt_prod_adapt_{mode_name}.log")
            tmp_files.append(log_p)
            print(f"[Part 2] Running live production DraftPolicy ({mode_name}, --spec 8)...", flush=True)
            proc = _start_serve(basalt_bin, expert_profile, args.model_path, 8, sfx_val, "q8_tile_min=256", log_p)
            mode_res: dict[str, object] = {}
            try:
                # Warm DraftPolicy costs & confidence bins inside same engine instance
                _run_gen(proc, 120, prompts["conv.ids"])
                _run_gen(proc, 120, prompts["struct.ids"])
                line_idx = len(log_p.read_text(encoding="utf-8").splitlines()) if log_p.is_file() else 0

                run_list = fixtures if sfx_val == 0 else [f for f in fixtures if not f[2]]
                for name, fname, keys in run_list:
                    out_toks, wall_s = _run_gen(proc, args.max_new, prompts[fname], keys)
                    all_lines = log_p.read_text(encoding="utf-8").splitlines()
                    seg_rows = _parse_w_lines(all_lines[line_idx:])
                    line_idx = len(all_lines)
                    mode_res[name] = _summarize_rows(seg_rows, wall_s=wall_s, wall_toks=out_toks)
                    print(
                        f"  [{mode_name}] {name}: avg_T={mode_res[name]['avg_T']}, "
                        f"MAT={mode_res[name]['mat_tokens_per_step']}, "
                        f"ms/win={mode_res[name]['mean_total_ms']}, "
                        f"win_tok/s={mode_res[name]['window_tok_per_s']} "
                        f"(wall={mode_res[name].get('wall_tok_per_s')})",
                        flush=True,
                    )
            finally:
                _stop_serve(proc)
            live_baselines[mode_name] = mode_res

        # ------------------------------------------------------------------
        # Part 3: Capture Traces & Simulate Adaptive Chain vs Adaptive Tree
        # ------------------------------------------------------------------
        sim_results: dict[str, object] = {}
        for name, fname, keys in fixtures:
            tr_path = Path(f"/tmp/ddt_trace_gate_{name}.jsonl")
            tmp_files.append(tr_path)
            if tr_path.exists():
                tr_path.unlink()
            print(f"[Part 3] Capturing trace for {name}...", flush=True)
            proc = _start_serve(
                basalt_bin,
                expert_profile,
                args.model_path,
                8,
                0,
                "ddt_study=1,q8_tile_min=256",
                extra_env={"BASALT_DDT_STUDY_OUT": str(tr_path)},
            )
            try:
                _run_gen(proc, args.max_new, prompts[fname], keys)
            finally:
                _stop_serve(proc)

            rows = _load_contiguous_trace(tr_path)
            fixed_chain_curve = {str(t): _eval_fixed_chain(rows, t, total_ms_map) for t in range(1, 9)}
            fixed_tree_curve = {
                **{str(t): _eval_fixed_tree(rows, "8", t, total_ms_map) for t in range(2, 9)},
                "12": _eval_fixed_tree(rows, "12", 12, total_ms_map),
            }
            adapt_chain_raw = _eval_adaptive_chain(rows, total_ms_map, online_cal=False)
            adapt_chain_cal = _eval_adaptive_chain(rows, total_ms_map, online_cal=True)
            adapt_tree_8_raw = _eval_adaptive_tree(rows, "8", 8, total_ms_map, online_cal=False)
            adapt_tree_8_cal = _eval_adaptive_tree(rows, "8", 8, total_ms_map, online_cal=True)
            oracle_bins = adapt_tree_8_cal.pop("_raw_bin_means")
            adapt_tree_8_raw.pop("_raw_bin_means", None)
            adapt_tree_8_oracle = _eval_adaptive_tree(
                rows, "8", 8, total_ms_map, online_cal=False, oracle_rates=oracle_bins
            )
            adapt_tree_8_oracle.pop("_raw_bin_means", None)
            adapt_tree_12_cal = _eval_adaptive_tree(rows, "12", 12, total_ms_map, online_cal=True)
            adapt_tree_12_cal.pop("_raw_bin_means", None)

            sim_results[name] = {
                "n_trace_tokens": len(rows),
                "fixed_chain_curve": fixed_chain_curve,
                "fixed_tree_curve": fixed_tree_curve,
                "adapt_chain_1_8_raw": adapt_chain_raw,
                "adapt_chain_1_8_cal": adapt_chain_cal,
                "adapt_tree_1_8_raw": adapt_tree_8_raw,
                "adapt_tree_1_8_cal": adapt_tree_8_cal,
                "adapt_tree_1_8_oracle": adapt_tree_8_oracle,
                "adapt_tree_1_12_cal": adapt_tree_12_cal,
            }

            base_live = float(live_baselines["no_sfx"][name]["window_tok_per_s"])
            base_sim = float(adapt_chain_cal["pred_tok_per_s"])
            t8_cal = float(adapt_tree_8_cal["pred_tok_per_s"])
            t8_fix = float(fixed_tree_curve["8"]["pred_tok_per_s"])
            t12_cal = float(adapt_tree_12_cal["pred_tok_per_s"])
            print(
                f"  => {name}: live_DraftPolicy={base_live:.2f} | sim_adapt_chain={base_sim:.2f} | "
                f"fixed_tree8={t8_fix:.2f} ({(t8_fix/base_sim-1)*100:+.1f}%) | "
                f"adapt_tree8={t8_cal:.2f} ({(t8_cal/base_sim-1)*100:+.1f}%) | "
                f"adapt_tree12={t12_cal:.2f} ({(t12_cal/base_sim-1)*100:+.1f}%)",
                flush=True,
            )

        payload = {
            "benchmark": "ddt_phase_a2_adaptive_gate",
            "solo_latency_curve_ms": {str(k): v for k, v in solo_curve.items()},
            "live_production_draft_policy": live_baselines,
            "simulation": sim_results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {out_path}", flush=True)
    finally:
        for p in tmp_files:
            p.unlink(missing_ok=True)
        print("Restoring basalt-qwen4.service...", flush=True)
        subprocess.run(["systemctl", "--user", "start", "basalt-qwen4.service"], check=False)


if __name__ == "__main__":
    main()
