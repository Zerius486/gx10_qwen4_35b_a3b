"""Orchestrate Route 2 sampler benchmarks (dynatemp + min_p vs static sampling) over SSH tunnel."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path


def _mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n))


def _resolve_remote_api_key(remote_host: str) -> str:
    local_key = Path.home() / ".basalt_api_key"
    if local_key.is_file():
        return local_key.read_text(encoding="utf-8").splitlines()[0].strip()
    env_key = os.environ.get("BASALT_API_KEY", "").strip()
    if env_key:
        return env_key
    res = subprocess.run(
        ["ssh", remote_host, "head -n 1 ~/.basalt_api_key 2>/dev/null || true"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Route 2 dynatemp + min_p benchmarks against gx10.")
    parser.add_argument("--remote-host", default="gx10")
    parser.add_argument("--remote-repo", default="~/Projects/gx10_qwen4_35b_a3b")
    parser.add_argument("--local-port", type=int, default=18000)
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--datasets-dir", type=Path, default=Path("/tmp/bench_datasets"))
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args()

    repo = args.repo_dir
    res_dir = repo / "results"
    work_effort = Path("/tmp/route2_effort")
    work_eval = Path("/tmp/route2_eval")
    work_effort.mkdir(parents=True, exist_ok=True)
    work_eval.mkdir(parents=True, exist_ok=True)

    api_key = _resolve_remote_api_key(args.remote_host)
    child_env = dict(os.environ)
    if api_key:
        child_env["BASALT_API_KEY"] = api_key

    base_url = f"http://127.0.0.1:{args.local_port}/v1"

    # Stop systemd production service and launch serve.sh with MORE_SAMPLERS=on, KV_CACHE=int8, VISION_MODE=off
    print("[Setup] Stopping basalt-qwen4.service and starting benchmark serve.sh (MORE_SAMPLERS=on, KV=int8)...", flush=True)
    subprocess.run(["ssh", args.remote_host, "systemctl --user stop basalt-qwen4.service || true"], check=False)
    time.sleep(2)
    subprocess.run(
        [
            "ssh",
            args.remote_host,
            f"cd {args.remote_repo} && MODEL_PROFILE=mix8 KV_CACHE=int8 MORE_SAMPLERS=on VISION_MODE=off HOST=127.0.0.1 PORT=8000 ./scripts/serve.sh restart 240",
        ],
        check=True,
    )

    tunnel = subprocess.Popen(
        [
            "ssh",
            "-N",
            "-o",
            "ExitOnForwardFailure=yes",
            "-L",
            f"{args.local_port}:127.0.0.1:8000",
            args.remote_host,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(2)
    if tunnel.poll() is not None:
        err = tunnel.stderr.read().decode("utf-8", errors="replace") if tunnel.stderr else ""
        raise RuntimeError(f"SSH port forward failed: {err}")

    try:
        # ------------------------------------------------------------------
        # Stage 1: 28-Task suite_effort.json (low & high, 4 presets)
        # ------------------------------------------------------------------
        stage1_presets = {
            "static_prod": {
                "low": ["--temperature", "0.2", "--thinking-temperature", "0.6", "--top-p", "0.9", "--top-k", "20", "--presence-penalty", "0.2"],
                "high": ["--temperature", "0.2", "--thinking-temperature", "0.7", "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "0.3"],
            },
            "static_minp005": {
                "low": ["--temperature", "0.2", "--thinking-temperature", "0.6", "--top-p", "0.9", "--top-k", "20", "--presence-penalty", "0.2", "--min-p", "0.05"],
                "high": ["--temperature", "0.2", "--thinking-temperature", "0.7", "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "0.3", "--min-p", "0.05"],
            },
            "dynatemp_bal": {
                "low": ["--temperature", "0.2", "--min-p", "0.05", "--dynatemp-min", "0.05", "--dynatemp-max", "0.75", "--dynatemp-exponent", "1.0", "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "0.2"],
                "high": ["--temperature", "0.2", "--min-p", "0.05", "--dynatemp-min", "0.05", "--dynatemp-max", "0.75", "--dynatemp-exponent", "1.0", "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "0.2"],
            },
            "dynatemp_sharp": {
                "low": ["--temperature", "0.2", "--min-p", "0.05", "--dynatemp-min", "0.02", "--dynatemp-max", "0.85", "--dynatemp-exponent", "1.5", "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "0.2"],
                "high": ["--temperature", "0.2", "--min-p", "0.05", "--dynatemp-min", "0.02", "--dynatemp-max", "0.85", "--dynatemp-exponent", "1.5", "--top-p", "0.95", "--top-k", "20", "--presence-penalty", "0.2"],
            },
        }

        effort_runs: dict[str, dict[str, object]] = {}
        for pname, by_eff in stage1_presets.items():
            effort_runs[pname] = {}
            for eff, flags in by_eff.items():
                out_json = work_effort / f"{pname}_{eff}.json"
                print(f"[Stage 1] Running suite_effort preset={pname}, effort={eff}...", flush=True)
                subprocess.run(
                    [
                        "uv",
                        "run",
                        "--no-project",
                        "--with",
                        "httpx",
                        "--with",
                        "numpy",
                        "python",
                        str(repo / "scripts" / "bench_effort.py"),
                        "--base-url",
                        base_url,
                        "--suite",
                        str(repo / "benchmarks" / "suite_effort.json"),
                        "--tag",
                        f"{pname}_{eff}",
                        "--reasoning-effort",
                        eff,
                        "--seed",
                        "42",
                        *flags,
                        "--out",
                        str(out_json),
                    ],
                    env=child_env,
                    check=True,
                )
                data = json.loads(out_json.read_text(encoding="utf-8"))
                # Omit verbose raw per-item records for compact repo summary; keep compact stats
                effort_runs[pname][eff] = {
                    k: v
                    for k, v in data.items()
                    if k != "records"
                }

        effort_out = res_dir / "sampler_route2_effort.json"
        effort_out.write_text(
            json.dumps({"benchmark": "sampler_route2_effort", "presets": effort_runs}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {effort_out}", flush=True)

        # Pick best dynatemp preset (dynatemp_bal vs dynatemp_sharp)
        def _rank_key(name: str) -> tuple[float, float, int]:
            lo = effort_runs[name]["low"]
            hi = effort_runs[name]["high"]
            sum_strict = float(lo["strict_score"]) + float(hi["strict_score"])
            sum_spd = float(lo["mean_think_tok_s"]) + float(lo["mean_answer_tok_s"]) + float(hi["mean_think_tok_s"]) + float(hi["mean_answer_tok_s"])
            prefer_bal = 1 if name == "dynatemp_bal" else 0
            return (round(sum_strict, 6), sum_spd, prefer_bal)

        best_dyna = max(("dynatemp_bal", "dynatemp_sharp"), key=_rank_key)
        best_dyna_flags = stage1_presets[best_dyna]["low"]
        print(f"[Stage 1 Winner] Selected {best_dyna} for Stage 2 public benchmarks!", flush=True)

        # ------------------------------------------------------------------
        # Stage 2A: HumanEval+ (164 tasks, low effort, c=6, seed=42)
        # ------------------------------------------------------------------
        he_arms = {
            "static_prod_low": stage1_presets["static_prod"]["low"],
            f"{best_dyna}_low": best_dyna_flags,
        }
        he_sum_args: list[str] = []
        for arm_name, flags in he_arms.items():
            samples_p = work_eval / f"he_{arm_name}.jsonl"
            tel_p = work_eval / f"he_{arm_name}_tel.jsonl"
            if samples_p.exists():
                samples_p.unlink()
            if tel_p.exists():
                tel_p.unlink()
            print(f"[Stage 2A] Generating HumanEval+ arm={arm_name}...", flush=True)
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--no-project",
                    "--with",
                    "httpx",
                    "--with",
                    "evalplus",
                    "python",
                    str(repo / "scripts" / "bench_humaneval_plus.py"),
                    "generate",
                    "--dataset",
                    str(args.datasets_dir / "humaneval_plus.jsonl"),
                    "--base-url",
                    base_url,
                    "--out-samples",
                    str(samples_p),
                    "--out-telemetry",
                    str(tel_p),
                    "--concurrency",
                    str(args.concurrency),
                    "--reasoning-effort",
                    "low",
                    "--seed",
                    "42",
                    *flags,
                ],
                env=child_env,
                check=True,
            )
            eval_json = work_eval / f"he_{arm_name}_eval_results.json"
            if eval_json.exists():
                eval_json.unlink()
            print(f"[Stage 2A] Evaluating HumanEval+ arm={arm_name} via evalplus...", flush=True)
            subprocess.run(
                [
                    "uv",
                    "run",
                    "--no-project",
                    "--with",
                    "evalplus",
                    "evalplus.evaluate",
                    "--dataset",
                    "humaneval",
                    "--samples",
                    str(samples_p),
                ],
                env=child_env,
                check=True,
            )
            he_sum_args.extend(["--arm", arm_name, str(eval_json), str(tel_p)])

        he_tmp_summary = work_eval / "he_route2_summary.json"
        subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "python",
                str(repo / "scripts" / "bench_humaneval_plus.py"),
                "summarize",
                *he_sum_args,
                "--out",
                str(he_tmp_summary),
            ],
            env=child_env,
            check=True,
        )
        he_new = json.loads(he_tmp_summary.read_text(encoding="utf-8"))
        he_prev = json.loads((res_dir / "humaneval_plus_summary.json").read_text(encoding="utf-8"))

        # Exact paired McNemar vs recorded greedy mix8_low
        all_he_ids = [f"HumanEval/{i}" for i in range(164)]
        greedy_base_fail = set(he_prev["arms"]["mix8_low"]["base"]["failed_task_ids"])
        greedy_plus_fail = set(he_prev["arms"]["mix8_low"]["plus"]["failed_task_ids"])
        he_paired: dict[str, object] = {}
        for arm_name, arm_d in he_new["arms"].items():
            he_paired[arm_name] = {}
            for kind, g_fail in (("base", greedy_base_fail), ("plus", greedy_plus_fail)):
                a_fail = set(arm_d[kind]["failed_task_ids"])
                a_only = sorted(g_fail - a_fail)
                g_only = sorted(a_fail - g_fail)
                he_paired[arm_name][kind] = {
                    "both_pass": sum(1 for t in all_he_ids if t not in g_fail and t not in a_fail),
                    "cand_only_pass": len(a_only),
                    "greedy_only_pass": len(g_only),
                    "both_fail": sum(1 for t in all_he_ids if t in g_fail and t in a_fail),
                    "cand_only_ids": a_only,
                    "greedy_only_ids": g_only,
                    "mcnemar_exact_p": _mcnemar_exact(len(a_only), len(g_only)),
                }

        # ------------------------------------------------------------------
        # Stage 2B: Full MATH-500 (500 tasks, low effort, c=6, seed=42)
        # ------------------------------------------------------------------
        math_arm_name = f"{best_dyna}_low"
        math_raw = work_eval / f"math500_{math_arm_name}.jsonl"
        if math_raw.exists():
            math_raw.unlink()
        print(f"[Stage 2B] Generating MATH-500 arm={math_arm_name}...", flush=True)
        subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "httpx",
                "python",
                str(repo / "scripts" / "bench_math500.py"),
                "generate",
                "--dataset",
                str(args.datasets_dir / "math500_test.jsonl"),
                "--base-url",
                base_url,
                "--out-jsonl",
                str(math_raw),
                "--concurrency",
                str(args.concurrency),
                "--reasoning-effort",
                "low",
                "--seed",
                "42",
                *best_dyna_flags,
            ],
            env=child_env,
            check=True,
        )
        math_tmp_summary = work_eval / "math500_route2_summary.json"
        print(f"[Stage 2B] Grading MATH-500 arm={math_arm_name} with sympy + math-verify...", flush=True)
        subprocess.run(
            [
                "uv",
                "run",
                "--no-project",
                "--with",
                "sympy",
                "--with",
                "math-verify",
                "python",
                str(repo / "scripts" / "bench_math500.py"),
                "grade",
                "--arm",
                math_arm_name,
                str(math_raw),
                "--out",
                str(math_tmp_summary),
            ],
            env=child_env,
            check=True,
        )
        math_new = json.loads(math_tmp_summary.read_text(encoding="utf-8"))
        math_prev = json.loads((res_dir / "math500_summary.json").read_text(encoding="utf-8"))

        # Exact paired McNemar vs recorded mix8_low & mix8_high (all 500 IDs)
        all_math_ids = [str(json.loads(ln)["unique_id"]) for ln in (args.datasets_dir / "math500_test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        cand_m_fail = {str(x["unique_id"]) for x in math_new["arms"][math_arm_name]["sample_failures"]}
        if len(cand_m_fail) < (500 - int(math_new["arms"][math_arm_name]["passed"])):
            # If >30 failures occurred, sample_failures was capped at 30; mark count flag accurately
            math_paired: dict[str, object] = {"note": "candidate failures exceeded 30 so full failure ID list was capped"}
        else:
            math_paired = {}
            for ref_name in ("mix8_low", "mix8_high"):
                ref_fail = {str(x["unique_id"]) for x in math_prev["arms"][ref_name]["sample_failures"]}
                c_only = sorted(ref_fail - cand_m_fail)
                r_only = sorted(cand_m_fail - ref_fail)
                math_paired[f"{math_arm_name}_vs_{ref_name}"] = {
                    "both_pass": sum(1 for uid in all_math_ids if uid not in ref_fail and uid not in cand_m_fail),
                    "cand_only_pass": len(c_only),
                    "ref_only_pass": len(r_only),
                    "both_fail": sum(1 for uid in all_math_ids if uid in ref_fail and uid in cand_m_fail),
                    "mcnemar_exact_p": _mcnemar_exact(len(c_only), len(r_only)),
                }

        combined = {
            "benchmark": "sampler_route2_dynatemp_minp",
            "selected_stage1_preset": best_dyna,
            "stage1_suite_effort": effort_runs,
            "stage2_humaneval_plus": {
                "baseline_mix8_greedy_low": he_prev["arms"]["mix8_low"],
                "baseline_q8_greedy_low": he_prev["arms"]["q8_low"],
                "route2_arms": he_new["arms"],
                "paired_vs_mix8_greedy_low": he_paired,
            },
            "stage2_math500": {
                "baseline_mix8_greedy_low": math_prev["arms"]["mix8_low"],
                "baseline_mix8_high": math_prev["arms"]["mix8_high"],
                "route2_arms": math_new["arms"],
                "paired_vs_baselines": math_paired,
            },
        }
        out_path = res_dir / "sampler_route2_summary.json"
        out_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {out_path}", flush=True)

        # Sync Stage 1 & Stage 2 summaries to gx10
        subprocess.run(
            ["scp", str(effort_out), str(out_path), f"{args.remote_host}:{args.remote_repo}/results/"],
            check=True,
        )
    finally:
        if tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(timeout=5)
            except subprocess.TimeoutExpired:
                tunnel.kill()
        shutil.rmtree(work_effort, ignore_errors=True)
        shutil.rmtree(work_eval, ignore_errors=True)
        print("[Cleanup] Stopping temporary serve.sh and restoring basalt-qwen4.service on gx10...", flush=True)
        subprocess.run(
            ["ssh", args.remote_host, f"cd {args.remote_repo} && HOST=127.0.0.1 PORT=8000 ./scripts/serve.sh stop >/dev/null 2>&1 || true; systemctl --user start basalt-qwen4.service"],
            check=False,
        )


if __name__ == "__main__":
    main()
