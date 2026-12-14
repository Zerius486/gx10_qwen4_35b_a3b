"""Streaming phase-aware effort profiler for off / low / high / xhigh tuning."""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np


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


def _extract_boxed_or_int(text: str) -> str:
    """Extract the final \\boxed{...} answer or fallback to the last integer."""
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return boxed[-1].strip().replace(",", "")
    nums = re.findall(r"-?\d+", text)
    return nums[-1] if nums else ""


def _extract_python_code(text: str) -> str:
    """Extract Python code block from markdown response."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _node_is_demo_loop(node: ast.stmt) -> bool:
    """Return True for top-level loops that run assertions or print demos."""
    if not isinstance(node, (ast.For, ast.While)):
        return False
    for child in ast.walk(node):
        if isinstance(child, ast.Assert):
            return True
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id == "print":
            return True
    return False


def _node_is_main_guard(node: ast.stmt) -> bool:
    """Return True for `if __name__ == '__main__':` blocks."""
    return isinstance(node, ast.If) and "__name__" in ast.unparse(node.test)


def _strip_top_level_demos(code: str) -> tuple[str, int]:
    """Strip model-appended top-level assert/print/__main__ demo blocks before grading."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, 0
    kept: list[ast.stmt] = []
    stripped = 0
    for stmt in tree.body:
        if (
            isinstance(stmt, (ast.Assert, ast.Expr))
            or _node_is_main_guard(stmt)
            or _node_is_demo_loop(stmt)
        ):
            stripped += 1
            continue
        kept.append(stmt)
    if stripped == 0:
        return code, 0
    tree.body = kept
    return ast.unparse(tree), stripped


def _grade_code(response_text: str, test_code: str) -> tuple[bool, str, int]:
    """Execute generated code + assertions in an isolated Python subprocess."""
    raw_code = _extract_python_code(response_text)
    code, stripped_count = _strip_top_level_demos(raw_code)
    script = f"{code}\n\n{test_code}\nprint('PASS')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        tmp_path = Path(f.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        ok = proc.returncode == 0 and "PASS" in proc.stdout
        detail = proc.stderr.strip() or proc.stdout.strip()
        return ok, detail[:240], stripped_count
    except subprocess.TimeoutExpired:
        return False, "timeout", stripped_count
    finally:
        tmp_path.unlink(missing_ok=True)


def _grade_json(response_text: str, check: dict[str, object]) -> tuple[bool, bool, str]:
    """Return (strict_no_fence_passed, semantic_passed, detail)."""
    raw = response_text.strip()
    fenced = re.match(r"^```(?:json)?\s*\n(.*?)```$", raw, flags=re.DOTALL | re.IGNORECASE)
    strict_no_fence = fenced is None
    candidate = fenced.group(1).strip() if fenced else raw
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return False, False, f"json_error: {exc}"
    expected = check["expected"]
    semantic_ok = parsed == expected
    strict_ok = strict_no_fence and semantic_ok
    if not strict_no_fence and semantic_ok:
        return False, True, "wrapped_in_markdown_fence"
    return strict_ok, semantic_ok, "" if strict_ok else f"mismatch: got {parsed!r}"


async def _stream_item(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    item: dict[str, object],
    cat: str,
    args: argparse.Namespace,
) -> dict[str, object]:
    """Send one streaming request and collect phase-split latency & token telemetry."""
    payload: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": str(item["prompt"])}],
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
    if args.reasoning_budget_tokens is not None:
        payload["reasoning_budget_tokens"] = args.reasoning_budget_tokens
    if args.seed is not None:
        payload["seed"] = args.seed
    if args.use_grammar and cat == "fast_json" and "schema" in item:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": str(item["id"]),
                "strict": True,
                "schema": item["schema"],
            },
        }

    t0 = time.perf_counter()
    t_first: float | None = None
    t_think_first: float | None = None
    t_think_last: float | None = None
    t_ans_first: float | None = None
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
                    if t_think_first is None:
                        t_think_first = now
                    t_think_last = now
                    reasoning_parts.append(r_txt)
                if c_txt:
                    if t_first is None:
                        t_first = now
                    if t_ans_first is None:
                        t_ans_first = now
                    content_parts.append(c_txt)

    t_end = time.perf_counter()
    total_s = t_end - t0
    ttft_s = (t_first - t0) if t_first is not None else total_s
    think_s = (t_think_last - t_think_first) if (t_think_first is not None and t_think_last is not None) else 0.0
    answer_s = (t_end - t_ans_first) if t_ans_first is not None else 0.0

    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_det = usage.get("completion_tokens_details") or {}
    prompt_det = usage.get("prompt_tokens_details") or {}
    reason_toks = int(comp_det.get("reasoning_tokens") or 0)
    cached_toks = int(prompt_det.get("cached_tokens") or 0)
    ans_toks = max(0, comp_toks - reason_toks)

    decode_window = max(total_s - ttft_s, 1e-4)
    decode_tok_s = (comp_toks / decode_window) if comp_toks > 1 else 0.0
    think_tok_s = (reason_toks / think_s) if (think_s > 0.02 and reason_toks >= 4) else None
    answer_tok_s = (ans_toks / answer_s) if (answer_s > 0.02 and ans_toks >= 4) else None

    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts).strip()
    think_codeblocks = len(re.findall(r"```", reasoning)) // 2

    return {
        "content": content,
        "reasoning_len_chars": len(reasoning),
        "think_codeblocks": think_codeblocks,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "ttft_s": ttft_s,
        "think_s": think_s,
        "answer_s": answer_s,
        "total_s": total_s,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "reasoning_tokens": reason_toks,
        "answer_tokens": ans_toks,
        "decode_tok_s": decode_tok_s,
        "think_tok_s": think_tok_s,
        "answer_tok_s": answer_tok_s,
    }


async def _run_suite(args: argparse.Namespace) -> dict[str, object]:
    """Run all 28 multi-difficulty items and summarize per-phase and per-category telemetry."""
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    url = args.base_url.rstrip("/") + "/chat/completions"
    timeout = httpx.Timeout(args.timeout_s, connect=15.0)
    api_key = _resolve_api_key(args.api_key)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    all_cats = ("fast_json", "hard_math", "hard_code", "hard_logic")
    selected_cats = tuple(c.strip() for c in args.cats.split(",") if c.strip()) if args.cats else all_cats
    for c in selected_cats:
        if c not in all_cats:
            raise ValueError(f"Unknown category in --cats: {c!r}")

    records: list[dict[str, object]] = []
    async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
        for cat in selected_cats:
            for item in suite.get(cat, []):
                res = await _stream_item(client, url, args.model, item, cat, args)
                content = str(res["content"])
                stripped_demo_nodes = 0
                if cat == "fast_json":
                    passed, semantic_ok, detail = _grade_json(content, item["check"])
                elif cat in ("hard_math", "hard_logic"):
                    extracted = _extract_boxed_or_int(content)
                    passed = extracted == str(item["answer"])
                    semantic_ok = passed
                    detail = f"extracted={extracted}, expected={item['answer']}"
                else:
                    passed, detail, stripped_demo_nodes = _grade_code(content, str(item["test"]))
                    semantic_ok = passed

                rec = {
                    "id": item["id"],
                    "category": cat,
                    "passed": passed,
                    "semantic_passed": semantic_ok,
                    "stripped_demo_nodes": stripped_demo_nodes,
                    "detail": detail,
                    "ttft_s": res["ttft_s"],
                    "think_s": res["think_s"],
                    "answer_s": res["answer_s"],
                    "latency_s": res["total_s"],
                    "prompt_tokens": res["prompt_tokens"],
                    "cached_tokens": res["cached_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "reasoning_tokens": res["reasoning_tokens"],
                    "answer_tokens": res["answer_tokens"],
                    "decode_tok_s": res["decode_tok_s"],
                    "think_tok_s": res["think_tok_s"],
                    "answer_tok_s": res["answer_tok_s"],
                    "think_codeblocks": res["think_codeblocks"],
                    "finish_reason": res["finish_reason"],
                    "truncated": res["truncated"],
                }
                records.append(rec)
                t_rate = f"{res['think_tok_s']:.1f}" if res["think_tok_s"] is not None else "-"
                a_rate = f"{res['answer_tok_s']:.1f}" if res["answer_tok_s"] is not None else "-"
                flag = "PASS" if passed else ("FENCE" if semantic_ok else "FAIL")
                trunc = " TRUNC" if res["truncated"] else ""
                print(
                    f"  [{cat:10s}] {item['id']:9s} -> {flag:5s} "
                    f"({float(res['total_s']):6.2f}s, tok={res['reasoning_tokens']:4d}+{res['answer_tokens']:4d}, "
                    f"spd={t_rate}/{a_rate} t/s, cb={res['think_codeblocks']}{trunc})"
                )

    strict_cats: dict[str, float] = {}
    semantic_cats: dict[str, float] = {}
    for cat in selected_cats:
        sub = [r for r in records if r["category"] == cat]
        if sub:
            strict_cats[cat] = 100.0 * sum(1 for r in sub if r["passed"]) / len(sub)
            semantic_cats[cat] = 100.0 * sum(1 for r in sub if r["semantic_passed"]) / len(sub)

    strict_score = float(np.mean(list(strict_cats.values()))) if strict_cats else 0.0
    semantic_score = float(np.mean(list(semantic_cats.values()))) if semantic_cats else 0.0
    lats = [float(r["latency_s"]) for r in records]
    r_toks = [int(r["reasoning_tokens"]) for r in records]
    a_toks = [int(r["answer_tokens"]) for r in records]
    d_spds = [float(r["decode_tok_s"]) for r in records if float(r["decode_tok_s"]) > 0]
    t_spds = [float(r["think_tok_s"]) for r in records if r["think_tok_s"] is not None]
    a_spds = [float(r["answer_tok_s"]) for r in records if r["answer_tok_s"] is not None]

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tag": args.tag,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "sampling": {
            "temperature": args.temperature,
            "thinking_temperature": args.thinking_temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "presence_penalty": args.presence_penalty,
            "min_p": args.min_p,
            "dynatemp_min": args.dynatemp_min,
            "dynatemp_max": args.dynatemp_max,
            "dynatemp_exponent": args.dynatemp_exponent,
            "reasoning_budget_tokens": args.reasoning_budget_tokens,
            "seed": args.seed,
            "use_grammar": args.use_grammar,
        },
        "items_total": len(records),
        "items_passed": sum(1 for r in records if r["passed"]),
        "items_semantic_passed": sum(1 for r in records if r["semantic_passed"]),
        "strict_score": strict_score,
        "semantic_score": semantic_score,
        "category_scores": strict_cats,
        "category_semantic_scores": semantic_cats,
        "truncated_count": sum(1 for r in records if r["truncated"]),
        "truncation_rate": sum(1 for r in records if r["truncated"]) / max(1, len(records)),
        "total_think_codeblocks": sum(int(r["think_codeblocks"]) for r in records),
        "mean_latency_s": float(np.mean(lats)) if lats else 0.0,
        "p95_latency_s": float(np.percentile(lats, 95)) if lats else 0.0,
        "total_latency_s": float(np.sum(lats)) if lats else 0.0,
        "mean_reasoning_tokens": float(np.mean(r_toks)) if r_toks else 0.0,
        "mean_answer_tokens": float(np.mean(a_toks)) if a_toks else 0.0,
        "mean_decode_tok_s": float(np.mean(d_spds)) if d_spds else 0.0,
        "mean_think_tok_s": float(np.mean(t_spds)) if t_spds else 0.0,
        "mean_answer_tok_s": float(np.mean(a_spds)) if a_spds else 0.0,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-aware multi-effort benchmark runner.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--suite", type=Path, default=Path("benchmarks/suite_effort.json"))
    parser.add_argument("--reasoning-effort", required=True, choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--thinking-temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument("--dynatemp-min", type=float, default=None)
    parser.add_argument("--dynatemp-max", type=float, default=None)
    parser.add_argument("--dynatemp-exponent", type=float, default=None)
    parser.add_argument("--reasoning-budget-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-grammar", action="store_true")
    parser.add_argument("--cats", default=None, help="Comma-separated category subset (e.g. hard_code,fast_json)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    summary = asyncio.run(_run_suite(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Saved {args.out}: strict={summary['strict_score']:.2f} ({summary['items_passed']}/{summary['items_total']}), "
        f"sem={summary['semantic_score']:.2f} ({summary['items_semantic_passed']}/{summary['items_total']}), "
        f"trunc={summary['truncated_count']}, cb={summary['total_think_codeblocks']}, "
        f"lat={summary['mean_latency_s']:.2f}s (p95={summary['p95_latency_s']:.2f}s), "
        f"think/ans={summary['mean_think_tok_s']:.1f}/{summary['mean_answer_tok_s']:.1f} tok/s, "
        f"cats={summary['category_scores']}"
    )


if __name__ == "__main__":
    main()
