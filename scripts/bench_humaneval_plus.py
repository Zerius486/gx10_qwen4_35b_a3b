"""Run HumanEval+ (164 tasks) via OpenAI-compatible Basalt API and summarize EvalPlus results."""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import math
import os
import re
import time
from pathlib import Path


def _resolve_api_key(cli_key: str | None) -> str:
    """Resolve API key from CLI flag, BASALT_API_KEY env var, or ~/.basalt_api_key."""
    if cli_key:
        return cli_key.strip()
    env_key = os.environ.get("BASALT_API_KEY", "").strip()
    if env_key:
        return env_key
    key_file = Path.home() / ".basalt_api_key"
    if key_file.is_file():
        return key_file.read_text(encoding="utf-8").splitlines()[0].strip()
    return ""


def _extract_python_code(text: str, prompt: str, entry_point: str) -> str:
    """Extract clean complete Python solution suitable for EvalPlus execution."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = blocks[-1].strip() if blocks else text.strip()
    if not code:
        return prompt
    if not re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", code):
        # Model omitted header; treat output as indented function body if needed.
        indented = "\n".join(("    " + ln if ln.strip() and not ln.startswith("    ") else ln) for ln in code.splitlines())
        return prompt + indented + "\n"

    # Strip top-level demo prints/asserts/main blocks cleanly via AST if valid Python.
    try:
        tree = ast.parse(code)
        kept = []
        for stmt in tree.body:
            if isinstance(stmt, (ast.Assert, ast.Expr)):
                continue
            if isinstance(stmt, ast.If) and "__name__" in ast.unparse(stmt.test):
                continue
            kept.append(stmt)
        if len(kept) != len(tree.body) and kept:
            tree.body = kept
            code = ast.unparse(tree)
    except SyntaxError:
        pass

    # Preserve leading header imports from prompt if model omitted them.
    prompt_imports = [ln for ln in prompt.splitlines() if ln.startswith(("import ", "from "))]
    missing_imports = [ln for ln in prompt_imports if ln not in code]
    if missing_imports:
        code = "\n".join(missing_imports) + "\n\n" + code
    return code + "\n"


async def _run_one(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    url: str,
    item: dict[str, object],
    args: argparse.Namespace,
) -> dict[str, object]:
    """Query one HumanEval+ problem with streaming telemetry."""
    prompt_text = str(item["prompt"])
    user_msg = (
        "Complete the following Python function. Return the full working Python implementation "
        "(preserving any required imports and the exact function signature) inside a single "
        "```python code block.\n\n```python\n"
        f"{prompt_text}```"
    )
    payload: dict[str, object] = {
        "model": args.model,
        "messages": [{"role": "user", "content": user_msg}],
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": args.reasoning_effort,
        "chat_template_kwargs": {
            "preserve_thinking": True,
            "reasoning_effort": args.reasoning_effort,
            "enable_thinking": args.reasoning_effort != "off",
        },
    }
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if args.thinking_temperature is not None:
        payload["thinking_temperature"] = args.thinking_temperature
    if args.top_p is not None:
        payload["top_p"] = args.top_p
    if args.top_k is not None:
        payload["top_k"] = args.top_k
    if args.presence_penalty is not None:
        payload["presence_penalty"] = args.presence_penalty
    if args.min_p is not None:
        payload["min_p"] = args.min_p
    if args.dynatemp_min is not None:
        payload["dynatemp_min"] = args.dynatemp_min
    if args.dynatemp_max is not None:
        payload["dynatemp_max"] = args.dynatemp_max
    if args.dynatemp_exponent is not None:
        payload["dynatemp_exponent"] = args.dynatemp_exponent
    if args.seed is not None:
        payload["seed"] = args.seed

    async with sem:
        t0 = time.perf_counter()
        t_first: float | None = None
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        finish_reason = ""
        usage: dict[str, object] = {}

        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices", []):
                    if ch.get("finish_reason"):
                        finish_reason = str(ch["finish_reason"])
                    delta = ch.get("delta") or {}
                    r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    c_txt = delta.get("content") or ""
                    now = time.perf_counter()
                    if r_txt:
                        if t_first is None:
                            t_first = now
                        reasoning_parts.append(r_txt)
                    if c_txt:
                        if t_first is None:
                            t_first = now
                        content_parts.append(c_txt)

        total_s = time.perf_counter() - t0
        ttft_s = (t_first - t0) if t_first is not None else total_s
        comp_toks = int(usage.get("completion_tokens") or 0)
        comp_det = usage.get("completion_tokens_details") or {}
        reason_toks = int(comp_det.get("reasoning_tokens") or 0)
        ans_toks = max(0, comp_toks - reason_toks)
        decode_window = max(total_s - ttft_s, 1e-4)
        decode_tok_s = (comp_toks / decode_window) if comp_toks > 1 else 0.0

        content = "".join(content_parts)
        reasoning = "".join(reasoning_parts)
        solution = _extract_python_code(content, prompt_text, str(item["entry_point"]))
        return {
            "task_id": item["task_id"],
            "solution": solution,
            "telemetry": {
                "task_id": item["task_id"],
                "latency_s": total_s,
                "ttft_s": ttft_s,
                "completion_tokens": comp_toks,
                "reasoning_tokens": reason_toks,
                "answer_tokens": ans_toks,
                "decode_tok_s": decode_tok_s,
                "think_codeblocks": len(re.findall(r"```", reasoning)) // 2,
                "finish_reason": finish_reason,
                "truncated": finish_reason == "length",
            },
        }


async def _run_generate(args: argparse.Namespace) -> None:
    import httpx
    dataset = [json.loads(ln) for ln in args.dataset.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        dataset = dataset[: args.limit]

    done_ids: set[str] = set()
    if args.out_samples.is_file():
        for ln in args.out_samples.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(str(json.loads(ln)["task_id"]))
    todo = [x for x in dataset if str(x["task_id"]) not in done_ids]
    print(f"HumanEval+ total={len(dataset)}, already_done={len(done_ids)}, todo={len(todo)}", flush=True)
    if not todo:
        return

    args.out_samples.parent.mkdir(parents=True, exist_ok=True)
    args.out_telemetry.parent.mkdir(parents=True, exist_ok=True)

    url = args.base_url.rstrip("/") + "/chat/completions"
    api_key = _resolve_api_key(args.api_key)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sem = asyncio.Semaphore(args.concurrency)
    timeout = httpx.Timeout(args.timeout_s, connect=15.0)
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=timeout, headers=headers, trust_env=False) as client:
        tasks = [_run_one(sem, client, url, item, args) for item in todo]
        completed = 0
        with args.out_samples.open("a", encoding="utf-8") as sf, args.out_telemetry.open(
            "a", encoding="utf-8"
        ) as tf:
            for fut in asyncio.as_completed(tasks):
                res = await fut
                sf.write(json.dumps({"task_id": res["task_id"], "solution": res["solution"]}) + "\n")
                sf.flush()
                tf.write(json.dumps(res["telemetry"]) + "\n")
                tf.flush()
                completed += 1
                if completed % 20 == 0 or completed == len(todo):
                    tel = res["telemetry"]
                    print(
                        f"  [{completed}/{len(todo)}] last={res['task_id']} "
                        f"tok={tel['completion_tokens']} trunc={tel['truncated']} "
                        f"elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (pct, ci_low_pct, ci_high_pct) via Wilson score interval."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return 100.0 * p, max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half))


def _mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_one_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * p_one_tail)


def summarize_evalplus(
    eval_results_files: dict[str, Path],
    telemetry_files: dict[str, Path],
    out_path: Path,
    sampling_meta: dict[str, object],
) -> None:
    """Summarize EvalPlus *_eval_results.json files with Wilson CIs and McNemar tests."""
    arms: dict[str, object] = {}
    task_pass_maps: dict[str, dict[str, tuple[bool, bool]]] = {}

    for name, rpath in eval_results_files.items():
        data = json.loads(rpath.read_text(encoding="utf-8"))
        eval_dict = data["eval"]
        n = len(eval_dict)
        base_pass = 0
        plus_pass = 0
        base_fails: list[str] = []
        plus_fails: list[str] = []
        tmap: dict[str, tuple[bool, bool]] = {}

        for tid in sorted(eval_dict):
            entry = eval_dict[tid][0]
            b_ok = entry["base_status"] == "pass"
            p_ok = entry["plus_status"] == "pass"
            tmap[tid] = (b_ok, p_ok)
            if b_ok:
                base_pass += 1
            else:
                base_fails.append(tid)
            if p_ok:
                plus_pass += 1
            else:
                plus_fails.append(tid)
        task_pass_maps[name] = tmap

        b_pct, b_lo, b_hi = _wilson_ci(base_pass, n)
        p_pct, p_lo, p_hi = _wilson_ci(plus_pass, n)

        tel_rows = [
            json.loads(ln)
            for ln in telemetry_files[name].read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        n_trunc = sum(1 for r in tel_rows if r.get("truncated"))
        n_cb = sum(1 for r in tel_rows if int(r.get("think_codeblocks", 0)) >= 6)
        lats = sorted(float(r["latency_s"]) for r in tel_rows)
        toks = [int(r["completion_tokens"]) for r in tel_rows]
        spds = [float(r["decode_tok_s"]) for r in tel_rows if float(r.get("decode_tok_s", 0)) > 0]

        arms[name] = {
            "n_tasks": n,
            "base": {
                "passed": base_pass,
                "pass_at_1_pct": b_pct,
                "wilson_ci95_pct": [b_lo, b_hi],
                "failed_task_ids": base_fails,
            },
            "plus": {
                "passed": plus_pass,
                "pass_at_1_pct": p_pct,
                "wilson_ci95_pct": [p_lo, p_hi],
                "failed_task_ids": plus_fails,
            },
            "telemetry": {
                "truncated_count": n_trunc,
                "max_think_cb_hits": n_cb,
                "mean_completion_tokens": sum(toks) / max(1, len(toks)),
                "mean_latency_s": sum(lats) / max(1, len(lats)),
                "p95_latency_s": lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0,
                "mean_decode_tok_s": sum(spds) / max(1, len(spds)),
            },
        }

    paired: dict[str, object] = {}
    if "mix8_low" in task_pass_maps and "q8_low" in task_pass_maps:
        m_map = task_pass_maps["mix8_low"]
        q_map = task_pass_maps["q8_low"]
        for metric_idx, label in ((0, "base"), (1, "plus")):
            both_pass = sum(1 for k in m_map if m_map[k][metric_idx] and q_map[k][metric_idx])
            mix8_only = [k for k in m_map if m_map[k][metric_idx] and not q_map[k][metric_idx]]
            q8_only = [k for k in m_map if not m_map[k][metric_idx] and q_map[k][metric_idx]]
            both_fail = sum(1 for k in m_map if not m_map[k][metric_idx] and not q_map[k][metric_idx])
            paired[label] = {
                "both_pass": both_pass,
                "mix8_only_pass": len(mix8_only),
                "q8_only_pass": len(q8_only),
                "both_fail": both_fail,
                "mix8_only_ids": mix8_only,
                "q8_only_ids": q8_only,
                "mcnemar_exact_p": _mcnemar_exact(len(mix8_only), len(q8_only)),
            }

    payload = {
        "benchmark": "humaneval_plus",
        "sampling": sampling_meta,
        "arms": arms,
        "paired_mix8_vs_q8": paired,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or summarize HumanEval+ benchmarks.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--dataset", type=Path, default=Path("/tmp/bench_datasets/humaneval_plus.jsonl"))
    g.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    g.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    g.add_argument("--api-key", default=None)
    g.add_argument("--out-samples", type=Path, required=True)
    g.add_argument("--out-telemetry", type=Path, required=True)
    g.add_argument("--concurrency", type=int, default=6)
    g.add_argument("--max-tokens", type=int, default=4096)
    g.add_argument("--reasoning-effort", default="low")
    g.add_argument("--temperature", type=float, default=None)
    g.add_argument("--thinking-temperature", type=float, default=None)
    g.add_argument("--top-p", type=float, default=None)
    g.add_argument("--top-k", type=int, default=None)
    g.add_argument("--presence-penalty", type=float, default=None)
    g.add_argument("--min-p", type=float, default=None)
    g.add_argument("--dynatemp-min", type=float, default=None)
    g.add_argument("--dynatemp-max", type=float, default=None)
    g.add_argument("--dynatemp-exponent", type=float, default=None)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--timeout-s", type=float, default=300.0)
    g.add_argument("--limit", type=int, default=0)

    s = sub.add_parser("summarize")
    s.add_argument("--arm", action="append", nargs=3, metavar=("NAME", "EVAL_JSON", "TELEM_JSONL"), required=True)
    s.add_argument("--sampling-json", type=str, default="{}")
    s.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "generate":
        asyncio.run(_run_generate(args))
    else:
        eval_files = {n: Path(ej) for n, ej, _ in args.arm}
        tel_files = {n: Path(tj) for n, _, tj in args.arm}
        summarize_evalplus(eval_files, tel_files, args.out, json.loads(args.sampling_json))


if __name__ == "__main__":
    main()
