"""Orchestrate DDT Phase A on gx10: latency sweep (solo + batch rows) & DFlash2 tree capture."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_niah_256k import _resolve_api_key


def _run_solo_draft_log(basalt_bin: Path, model_path: Path, prompt_ids: str, spec: int, max_new: int, out_log: Path) -> list[dict[str, float]]:
    """Run solo `basalt --serve` with --draft-log and parse per-window verify latencies."""
    if out_log.exists():
        out_log.unlink()
    cmd = [
        str(basalt_bin),
        "--serve",
        "--model",
        str(model_path),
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
        "--draft-log",
        str(out_log),
        "--exp",
        "q8_tile_min=256",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    try:
        assert proc.stdout is not None and proc.stdin is not None
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError(f"Engine exited before READY (spec={spec})")
        proc.stdin.write(f"GEN {max_new} {prompt_ids}\n")
        proc.stdin.flush()
        for line in proc.stdout:
            if line.startswith("ERR"):
                raise RuntimeError(f"GEN failed: {line.strip()}")
            if line.startswith("DONE"):
                break
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()

    rows: list[dict[str, float]] = []
    if out_log.is_file():
        for ln in out_log.read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) >= 7 and parts[0] == "W":
                rows.append(
                    {
                        "T": float(parts[1]),
                        "a": float(parts[2]),
                        "prep_ms": float(parts[4]),
                        "verify_ms": float(parts[5]),
                        "post_ms": float(parts[6]),
                    }
                )
    return rows


def _fire_chat_req(url: str, headers: dict[str, str], max_tokens: int, seed: int) -> None:
    """Send deterministic high-acceptance structured generation request to saturate batch rows."""
    prompt = (
        f"[ID={seed}] Continue this exact repetitive Python dataclass list cleanly up to item 200 without stopping early:\n"
        "item_001 = {'id': 1, 'status': 'ok', 'code': 100}\n"
        "item_002 = {'id': 2, 'status': 'ok', 'code': 100}\n"
        "item_003 = {'id': 3, 'status': 'ok', 'code': 100}\n"
    )
    payload = {
        "model": "Qwen4-35B-A3B-FP8",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
        "seed": seed,
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json", **headers}, method="POST"
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=300) as resp:
        resp.read()


def _measure_batch_rows(serve_sh: Path, model_path: Path, spec_per_slot: int, concurrency: int, max_tokens: int = 240) -> dict[str, object]:
    """Measure shared verify latency across concurrent structured slots (R ~ concurrency * spec_per_slot)."""
    log_path = Path("/tmp/basalt_serve_8000.log")
    if log_path.exists():
        log_path.unlink()
    env = dict(os.environ)
    env.update(
        {
            "MODEL": str(model_path),
            "HOST": "127.0.0.1",
            "PORT": "8000",
            "MAX_CONTEXT": "32768",
            "MAX_RUNNING": "8",
            "VISION_MODE": "off",
            "KV_CACHE": "int8",
            "EXP_FLAGS": "q8_tile_min=256",
            "PROMPT_CACHE": "0",
            "EXTRA_ARGS": f"--decode-timing --spec {spec_per_slot}",
        }
    )
    subprocess.run([str(serve_sh), "restart", "240"], env=env, check=True)
    try:
        api_key = _resolve_api_key(None)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        url = "http://127.0.0.1:8000/v1/chat/completions"

        # Locate child engine.log printed in /tmp/basalt_serve_8000.log
        srv_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        eng_m = re.search(r"engine log:\s*(\S+)", srv_txt)
        eng_log = Path(eng_m.group(1)) if eng_m else log_path

        # Warm CUDA graphs at concurrency=1 first, then record line offset in engine.log
        _fire_chat_req(url, headers, 64, 9000 + spec_per_slot * 100 + concurrency)
        offset = len(eng_log.read_text(encoding="utf-8", errors="replace").splitlines()) if eng_log.is_file() else 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [
                ex.submit(_fire_chat_req, url, headers, max_tokens, spec_per_slot * 1000 + concurrency * 50 + i)
                for i in range(concurrency)
            ]
            for fut in futs:
                fut.result()

        lines = eng_log.read_text(encoding="utf-8", errors="replace").splitlines()[offset:]
        entries = []
        pat = re.compile(r"(\d+) windows, slot (\d+), avg T ([0-9.]+), ([0-9.]+) tokens/window, ([0-9.]+) ms/window: shared verify ([0-9.]+)")
        for ln in lines:
            m = pat.search(ln)
            if m:
                entries.append(
                    {
                        "windows": int(m.group(1)),
                        "slot": int(m.group(2)),
                        "avg_T_per_slot": float(m.group(3)),
                        "tok_per_win_per_slot": float(m.group(4)),
                        "ms_per_win": float(m.group(5)),
                        "shared_verify_ms": float(m.group(6)),
                    }
                )
        return {
            "spec_per_slot": spec_per_slot,
            "concurrency": concurrency,
            "approx_batch_rows": round(sum(e["avg_T_per_slot"] for e in entries), 2),
            "median_shared_verify_ms": round(statistics.median(e["shared_verify_ms"] for e in entries), 3) if entries else None,
            "entries": entries,
        }
    finally:
        subprocess.run([str(serve_sh), "stop"], env={**os.environ, "HOST": "127.0.0.1", "PORT": "8000"}, check=False)


def _capture_ddt_trace(
    study_bin: Path,
    expert_profile: Path,
    model_path: Path,
    prompt_ids: str,
    gen_keys: str,
    max_new: int,
    out_jsonl: Path,
) -> int:
    """Run instrumented study binary at --spec 1 --exp ddt_study=1 to record all DFlash2 trees."""
    if out_jsonl.exists():
        out_jsonl.unlink()
    env = dict(os.environ)
    env["BASALT_DDT_STUDY_OUT"] = str(out_jsonl)
    cmd = [
        str(study_bin),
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
        "8",
        "--suffix-draft",
        "0",
        "--exp",
        "ddt_study=1,q8_tile_min=256",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
    try:
        assert proc.stdout is not None and proc.stdin is not None
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            err_tail = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"Study engine exited before READY: {err_tail[-500:]}")
        cmd_line = f"GEN {max_new} {gen_keys} {prompt_ids}".replace("  ", " ").strip()
        proc.stdin.write(cmd_line + "\n")
        proc.stdin.flush()
        for line in proc.stdout:
            if line.startswith("ERR"):
                raise RuntimeError(f"GEN failed: {line.strip()}")
            if line.startswith("DONE"):
                break
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
    n_lines = len([x for x in out_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]) if out_jsonl.is_file() else 0
    return n_lines


def _interp_batch_curve(points: list[tuple[float, float]], target_r: float) -> float:
    """Piecewise-linear interpolation on sorted measured (approx_batch_rows, shared_verify_ms) curve."""
    pts = sorted(points, key=lambda x: x[0])
    if target_r <= pts[0][0]:
        return pts[0][1]
    if target_r >= pts[-1][0]:
        x0, y0 = pts[-2]
        x1, y1 = pts[-1]
        return y1 + (y1 - y0) * (target_r - x1) / max(1e-6, x1 - x0)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= target_r <= x1:
            return y0 + (y1 - y0) * (target_r - x0) / max(1e-6, x1 - x0)
    return pts[-1][1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute DDT Phase A experiments on gx10.")
    parser.add_argument("--basalt-dir", type=Path, default=Path("~/Projects/basalt").expanduser())
    parser.add_argument("--study-bin", type=Path, default=Path("~/Projects/basalt/bin/basalt").expanduser())
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt").expanduser(),
    )
    parser.add_argument("--max-new", type=int, default=300)
    parser.add_argument("--skip-a1", action="store_true", help="Reuse results/ddt_latency_sweep.json and recompute piecewise interpolation")
    args = parser.parse_args()

    prod_bin = args.basalt_dir / "bin" / "basalt"
    expert_profile = args.basalt_dir / "data" / "profiles" / "qwen4exp-40x256.prof"
    serve_sh = args.repo_dir / "scripts" / "serve.sh"
    bench_dir = args.basalt_dir / "data" / "bench"
    res_dir = args.repo_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    lat_out = res_dir / "ddt_latency_sweep.json"

    # Stop production service cleanly
    subprocess.run(["systemctl", "--user", "stop", "basalt-qwen4.service"], check=False)
    time.sleep(2)

    try:
        if args.skip_a1 and lat_out.is_file():
            lat_payload = json.loads(lat_out.read_text(encoding="utf-8"))
            solo_summary = lat_payload["solo_by_T"]
            batch_probes = lat_payload["batch_probes"]
        else:
            # Part A1: Solo & Batch Verify Window Latency Sweep
            struct_ids = (bench_dir / "struct.ids").read_text(encoding="utf-8").strip()
            solo_raw: dict[str, list[float]] = {}
            for spec in (0, 4, 6, 8):
                print(f"[A1] Measuring solo verify latency --spec {spec}...", flush=True)
                rows = _run_solo_draft_log(prod_bin, args.model_path, struct_ids, spec, 240, Path(f"/tmp/ddt_solo_{spec}.log"))
                for row in rows[3:]:
                    tk = str(int(row["T"]))
                    solo_raw.setdefault(tk, []).append(row["verify_ms"])

            solo_summary = {}
            for tk in sorted(solo_raw, key=int):
                vals = solo_raw[tk]
                if len(vals) >= 3:
                    solo_summary[tk] = {
                        "count": len(vals),
                        "median_ms": round(statistics.median(vals), 3),
                        "mean_ms": round(statistics.mean(vals), 3),
                    }
            print("Solo verify_ms summary:", solo_summary, flush=True)

            batch_probes = {}
            for name, spec_s, conc in (("R8", 8, 1), ("R12", 6, 2), ("R16", 8, 2), ("R20", 5, 4), ("R24", 8, 3)):
                print(f"[A1] Measuring batch rows {name} (spec={spec_s}, conc={conc})...", flush=True)
                batch_probes[name] = _measure_batch_rows(serve_sh, args.model_path, spec_s, conc, max_tokens=220)
                print(f"  -> {name}: approx_rows={batch_probes[name]['approx_batch_rows']}, shared_verify_ms={batch_probes[name]['median_shared_verify_ms']}", flush=True)

        # Calibrate piecewise-linear curve anchored at solo8
        solo8 = float(solo_summary["8"]["median_ms"])
        batch_pts = [
            (float(v["approx_batch_rows"]), float(v["median_shared_verify_ms"]))
            for v in batch_probes.values()
            if v.get("approx_batch_rows") and v.get("median_shared_verify_ms")
        ]
        b_at_8 = _interp_batch_curve(batch_pts, 8.0)
        window_lat: dict[str, object] = {
            "1": {"median_ms": solo_summary["1"]["median_ms"], "source": "solo_direct"},
            "5": {"median_ms": solo_summary.get("5", {}).get("median_ms"), "source": "solo_direct"},
            "6": {"median_ms": solo_summary.get("6", {}).get("median_ms"), "source": "solo_direct"},
            "8": {"median_ms": solo8, "source": "solo_direct", "batch_interp_8_ms": round(b_at_8, 3)},
        }
        for t_val in (12, 16, 20, 24):
            bms = _interp_batch_curve(batch_pts, float(t_val))
            calibrated = round(solo8 + (bms - b_at_8), 3)
            window_lat[str(t_val)] = {
                "median_ms": calibrated,
                "batch_interp_ms": round(bms, 3),
                "source": "solo8_plus_piecewise_batch_delta",
            }

        lat_out.write_text(
            json.dumps(
                {
                    "solo_by_T": solo_summary,
                    "batch_probes": batch_probes,
                    "window_latency_ms": window_lat,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {lat_out}", flush=True)

        # Part A2: Capture DFlash2 trees across conv, struct, prose
        fixtures = [
            ("conv_greedy", "conv.ids", ""),
            ("conv_t06", "conv.ids", "temperature=0.6 top_p=0.95 top_k=20 seed=42"),
            ("struct_greedy", "struct.ids", ""),
            ("prose_greedy", "prose.ids", ""),
            ("prose_t06", "prose.ids", "temperature=0.6 top_p=0.95 top_k=20 seed=42"),
        ]
        trace_args: list[str] = []
        trace_paths: list[Path] = []
        for name, fname, keys in fixtures:
            pids = (bench_dir / fname).read_text(encoding="utf-8").strip()
            tpath = Path(f"/tmp/ddt_trace_{name}.jsonl")
            print(f"[A2] Capturing {name} ({args.max_new} tokens)...", flush=True)
            n = _capture_ddt_trace(args.study_bin, expert_profile, args.model_path, pids, keys, args.max_new, tpath)
            print(f"  -> {name}: {n} trace lines", flush=True)
            trace_args.extend(["--trace", name, str(tpath)])
            trace_paths.append(tpath)

        subprocess.run(
            [
                sys.executable,
                str(args.repo_dir / "scripts" / "analyze_ddt_study.py"),
                *trace_args,
                "--latency",
                str(lat_out),
                "--out",
                str(res_dir / "ddt_phase_a_summary.json"),
            ],
            check=True,
        )

        # Clean up temporary trace & draft logs
        for p in trace_paths:
            p.unlink(missing_ok=True)
        for p in Path("/tmp").glob("ddt_solo_*.log"):
            p.unlink(missing_ok=True)
    finally:
        print("Restoring basalt-qwen4.service...", flush=True)
        subprocess.run(["systemctl", "--user", "start", "basalt-qwen4.service"], check=False)


if __name__ == "__main__":
    main()
