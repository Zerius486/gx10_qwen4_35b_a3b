"""Deterministic 4-category quality & end-to-end latency evaluator."""

from __future__ import annotations

import argparse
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


def _grade_code(response_text: str, test_code: str) -> tuple[bool, str]:
    """Execute generated code + assertions in an isolated Python subprocess."""
    code = _extract_python_code(response_text)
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
        return ok, detail[:240]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        tmp_path.unlink(missing_ok=True)


def _grade_json(response_text: str, check: dict[str, object]) -> tuple[bool, str]:
    """Parse strict JSON (allowing accidental markdown fences as stripped check) and compare."""
    raw = response_text.strip()
    fenced = re.match(r"^```(?:json)?\s*\n(.*?)```$", raw, flags=re.DOTALL | re.IGNORECASE)
    strict_no_fence = fenced is None
    candidate = fenced.group(1).strip() if fenced else raw
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return False, f"json_error: {exc}"
    expected = check["expected"]
    ok = strict_no_fence and (parsed == expected)
    if not strict_no_fence and parsed == expected:
        return False, "wrapped_in_markdown_fence"
    return ok, "" if ok else f"mismatch: got {parsed!r}"


def _build_niah_prompt(target_tokens: int, depth: float, needle: str) -> str:
    """Construct deterministic NIAH prompt with embedded passkey at target depth."""
    filler_unit = (
        "The telemetry subsystem records cache hit ratios, attention head entropy, "
        "and memory controller queue depths across scheduled batch intervals. "
    )
    approx_chars = max(512, target_tokens * 4)
    total_units = max(10, approx_chars // len(filler_unit))
    insert_idx = max(1, min(total_units - 1, int(total_units * depth)))
    needle_line = (
        f"\n[CRITICAL PASSKEY RECORD] The secret verification passkey is {needle}. "
        "Remember this exact string.\n"
    )
    chunks = [filler_unit] * total_units
    chunks.insert(insert_idx, needle_line)
    haystack = "".join(chunks)
    return (
        "Read the entire log carefully and find the secret verification passkey.\n\n"
        f"{haystack}\n\n"
        "What is the exact secret verification passkey? Output ONLY the passkey string."
    )


async def _call_model(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str,
) -> dict[str, object]:
    """Send a non-streaming request and record content, usage, and e2e latency."""
    payload: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    if reasoning_effort in {"off", "low", "high", "xhigh"}:
        payload["chat_template_kwargs"] = {
            "preserve_thinking": True,
            "reasoning_effort": reasoning_effort,
            "enable_thinking": reasoning_effort != "off",
        }

    t0 = time.perf_counter()
    resp = await client.post(url, json=payload)
    latency_s = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    usage = data.get("usage") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "latency_s": latency_s,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
    }


async def _run_suite(args: argparse.Namespace) -> dict[str, object]:
    """Evaluate all 4 categories sequentially to capture accurate per-item latency."""
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    url = args.base_url.rstrip("/") + "/chat/completions"
    timeout = httpx.Timeout(args.timeout_s, connect=10.0)
    api_key = _resolve_api_key(args.api_key)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    records: list[dict[str, object]] = []
    async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
        for cat in ("math", "code", "tool_json", "niah"):
            for item in suite.get(cat, []):
                if cat == "niah" and int(item["target_tokens"]) > args.max_niah_tokens:
                    continue
                prompt = (
                    _build_niah_prompt(
                        int(item["target_tokens"]), float(item["depth"]), str(item["needle"])
                    )
                    if cat == "niah"
                    else str(item["prompt"])
                )
                res = await _call_model(
                    client, url, args.model, prompt, args.max_tokens, args.reasoning_effort
                )
                content = str(res["content"])
                if cat == "math":
                    extracted = _extract_boxed_or_int(content)
                    passed = extracted == str(item["answer"])
                    detail = f"extracted={extracted}, expected={item['answer']}"
                elif cat == "code":
                    passed, detail = _grade_code(content, str(item["test"]))
                elif cat == "tool_json":
                    passed, detail = _grade_json(content, item["check"])
                else:
                    needle = str(item["needle"])
                    passed = needle in content
                    detail = f"found={passed}"

                records.append(
                    {
                        "id": item["id"],
                        "category": cat,
                        "passed": passed,
                        "latency_s": res["latency_s"],
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "detail": detail,
                    }
                )
                print(
                    f"  [{cat:9s}] {item['id']:8s} -> {'PASS' if passed else 'FAIL'} "
                    f"({float(res['latency_s']):.2f}s, out={res['completion_tokens']} tok)"
                )

    cat_scores: dict[str, float] = {}
    for cat in ("math", "code", "tool_json", "niah"):
        cat_items = [r for r in records if r["category"] == cat]
        if cat_items:
            cat_scores[cat] = 100.0 * sum(1 for r in cat_items if r["passed"]) / len(cat_items)

    eval_score = float(np.mean(list(cat_scores.values()))) if cat_scores else 0.0
    latencies = [float(r["latency_s"]) for r in records]
    out_toks = [int(r["completion_tokens"]) for r in records]

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tag": args.tag,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_tokens": args.max_tokens,
        "items_total": len(records),
        "items_passed": sum(1 for r in records if r["passed"]),
        "eval_score": eval_score,
        "category_scores": cat_scores,
        "mean_latency_s": float(np.mean(latencies)) if latencies else 0.0,
        "total_latency_s": float(np.sum(latencies)) if latencies else 0.0,
        "mean_completion_tokens": float(np.mean(out_toks)) if out_toks else 0.0,
        "records": records,
    }


def main() -> None:
    """Run quality evaluation suite and save JSON report."""
    parser = argparse.ArgumentParser(description="Evaluate Qwen4 quality and e2e latency.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--suite", type=Path, default=Path("benchmarks/suite_v1.json"))
    parser.add_argument(
        "--reasoning-effort",
        default="high",
        choices=["default", "off", "low", "high", "xhigh"],
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-niah-tokens", type=int, default=200000)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    summary = asyncio.run(_run_suite(args))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"quality_{args.tag}_r{args.reasoning_effort}.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Saved {out_file}: eval_score={summary['eval_score']:.2f}, "
        f"passed={summary['items_passed']}/{summary['items_total']}, "
        f"mean_lat={summary['mean_latency_s']:.2f}s, cats={summary['category_scores']}"
    )


if __name__ == "__main__":
    main()
