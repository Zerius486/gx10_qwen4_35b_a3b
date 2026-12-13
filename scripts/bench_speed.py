"""OpenAI-compatible streaming speed and host telemetry benchmark."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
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


def _read_host_telemetry() -> dict[str, object]:
    """Capture host memory/swap and NVIDIA GPU metrics."""
    mem_info: dict[str, int] = {}
    free_out = subprocess.run(
        ["free", "-m"], capture_output=True, text=True, check=False
    ).stdout
    for line in free_out.splitlines():
        parts = line.split()
        if parts and parts[0].startswith(("Mem:", "内存")):
            mem_info["mem_total_mib"] = int(parts[1])
            mem_info["mem_used_mib"] = int(parts[2])
            mem_info["mem_avail_mib"] = int(parts[-1])
        elif parts and parts[0].startswith(("Swap:", "交换")):
            mem_info["swap_total_mib"] = int(parts[1])
            mem_info["swap_used_mib"] = int(parts[2])

    gpu_out = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,temperature.gpu,power.draw,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {"memory": mem_info, "gpu_csv": gpu_out}


def _build_prompt(target_tokens: int) -> str:
    """Create a deterministic filler prompt approximating target token count."""
    unit = "Analyze modular arithmetic, cache locality, and state-space attention. "
    approx_chars = max(64, target_tokens * 4)
    repeats = (approx_chars // len(unit)) + 1
    return (
        "Summarize the technical constraints below and output 128 concise tokens.\n\n"
        + (unit * repeats)[:approx_chars]
    )


async def _run_single_request(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: str,
    temperature: float,
) -> dict[str, float | int]:
    """Send one streaming chat completion request and record latency metrics."""
    payload: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature > 0.0:
        payload["top_p"] = 0.95
    if reasoning_effort in {"off", "low", "high", "xhigh"}:
        payload["chat_template_kwargs"] = {
            "preserve_thinking": True,
            "reasoning_effort": reasoning_effort,
            "enable_thinking": reasoning_effort != "off",
        }

    t_start = time.perf_counter()
    t_first: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    chunks = 0

    async with client.stream("POST", url, json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                ):
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
            usage = event.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)

    t_end = time.perf_counter()
    ttft = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_elapsed = max(1e-6, t_end - (t_first or t_end))
    out_tokens = completion_tokens if completion_tokens > 0 else chunks
    prefill_tok_s = prompt_tokens / max(1e-6, ttft) if prompt_tokens > 0 else 0.0
    decode_tok_s = (
        max(0, out_tokens - 1) / decode_elapsed
        if out_tokens > 1
        else out_tokens / decode_elapsed
    )

    return {
        "ttft_s": ttft,
        "total_s": t_end - t_start,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": out_tokens,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
    }


async def _run_benchmark(args: argparse.Namespace) -> dict[str, object]:
    """Run warmup and concurrent request batches across configured concurrency."""
    url = args.base_url.rstrip("/") + "/chat/completions"
    prompt = _build_prompt(args.prompt_tokens)
    timeout = httpx.Timeout(args.timeout_s, connect=10.0)
    api_key = _resolve_api_key(args.api_key)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
        # Warmup request before timing.
        await _run_single_request(
            client,
            url,
            args.model,
            _build_prompt(128),
            min(32, args.max_tokens),
            args.reasoning_effort,
            args.temperature,
        )

        tel_before = _read_host_telemetry()
        t_batch_start = time.perf_counter()
        sem = asyncio.Semaphore(args.concurrency)

        async def _bounded() -> dict[str, float | int]:
            async with sem:
                return await _run_single_request(
                    client,
                    url,
                    args.model,
                    prompt,
                    args.max_tokens,
                    args.reasoning_effort,
                    args.temperature,
                )

        results = await asyncio.gather(
            *[_bounded() for _ in range(args.concurrency * args.rounds)]
        )
        batch_elapsed = max(1e-6, time.perf_counter() - t_batch_start)
        tel_after = _read_host_telemetry()

    ttfts = [float(r["ttft_s"]) for r in results]
    decodes = [float(r["decode_tok_s"]) for r in results]
    prefills = [float(r["prefill_tok_s"]) for r in results]
    total_out = sum(int(r["completion_tokens"]) for r in results)
    mem_before = tel_before["memory"]
    mem_after = tel_after["memory"]
    assert isinstance(mem_before, dict) and isinstance(mem_after, dict)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tag": args.tag,
        "model": args.model,
        "base_url": args.base_url,
        "concurrency": args.concurrency,
        "prompt_tokens_target": args.prompt_tokens,
        "prompt_tokens_actual_mean": float(
            np.mean([int(r["prompt_tokens"]) for r in results])
        ),
        "max_tokens": args.max_tokens,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "requests": len(results),
        "ttft_p50_s": float(np.percentile(ttfts, 50)),
        "ttft_p95_s": float(np.percentile(ttfts, 95)),
        "prefill_tok_s_mean": float(np.mean(prefills)),
        "decode_tok_s_mean": float(np.mean(decodes)),
        "aggregate_tok_s": float(total_out / batch_elapsed),
        "mem_used_peak_mib": max(
            int(mem_before.get("mem_used_mib", 0)),
            int(mem_after.get("mem_used_mib", 0)),
        ),
        "swap_used_peak_mib": max(
            int(mem_before.get("swap_used_mib", 0)),
            int(mem_after.get("swap_used_mib", 0)),
        ),
        "telemetry_before": tel_before,
        "telemetry_after": tel_after,
        "per_request": results,
    }


def main() -> None:
    """Parse CLI arguments, run benchmark, and write JSON summary."""
    parser = argparse.ArgumentParser(description="Benchmark OpenAI-compatible LLM serving.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--reasoning-effort",
        default="off",
        choices=["default", "off", "low", "high", "xhigh"],
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    summary = asyncio.run(_run_benchmark(args))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = (
        args.out_dir
        / f"{args.tag}_c{args.concurrency}_p{args.prompt_tokens}_r{args.reasoning_effort}.json"
    )
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Saved {out_file}: decode={summary['decode_tok_s_mean']:.2f} tok/s, "
        f"agg={summary['aggregate_tok_s']:.2f} tok/s, ttft_p50={summary['ttft_p50_s']:.3f}s, "
        f"mem_peak={summary['mem_used_peak_mib']}MiB, swap_peak={summary['swap_used_peak_mib']}MiB"
    )


if __name__ == "__main__":
    main()
