"""Run MATH-500 (500 problems) via Basalt OpenAI API and grade with brace-depth LaTeX + sympy/math-verify."""

from __future__ import annotations

import argparse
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


def extract_boxed_answer(text: str) -> str:
    """Extract the last \\boxed{...} or \\fbox{...} expression respecting arbitrary brace nesting."""
    last_ans = ""
    for tag in ("\\boxed", "\\fbox"):
        idx = 0
        while True:
            pos = text.find(tag, idx)
            if pos < 0:
                break
            j = pos + len(tag)
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and text[j] == "{":
                depth = 1
                k = j + 1
                while k < len(text) and depth > 0:
                    if text[k] == "{":
                        depth += 1
                    elif text[k] == "}":
                        depth -= 1
                    k += 1
                if depth == 0:
                    last_ans = text[j + 1 : k - 1].strip()
                    idx = k
                    continue
            idx = pos + len(tag)
    if last_ans:
        return last_ans
    # Fallback: final line after "Final Answer" or bare expression
    m = re.findall(r"(?:final answer\s*(?:is|:)?\s*)([^\n]+)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().strip("$. ")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines[-1].strip("$. ") if lines else ""


def _normalize_latex_text(s: str) -> str:
    """Normalize LaTeX wrappers for reliable string/symbolic equivalence checks."""
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("$", "").strip()
    # Unwrap \text{...} / \mathrm{...} if wrapping the entire string
    for cmd in ("\\text{", "\\mathrm{", "\\textbf{"):
        if s.startswith(cmd) and s.endswith("}"):
            s = s[len(cmd) : -1].strip()
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    return re.sub(r"\s+", "", s)


def _strip_tex_units(s: str) -> str:
    """Strip common trailing TeX unit/degree suffixes like ^\\circ or \\text{ cm}."""
    s = re.sub(r"\^\\circ$", "", s)
    s = re.sub(r"\\circ$", "", s)
    s = re.sub(r"\\degrees?$", "", s)
    return s.strip()


def grade_math_answer(pred_raw: str, gold_raw: str) -> tuple[bool, str]:
    """Compare extracted model answer against MATH-500 gold answer via exact/math_verify/sympy."""
    pred_norm = _normalize_latex_text(pred_raw)
    gold_norm = _normalize_latex_text(gold_raw)
    if not pred_norm:
        return False, "empty"
    if pred_norm == gold_norm or _strip_tex_units(pred_norm) == _strip_tex_units(gold_norm):
        return True, "exact_norm"

    # Try HuggingFace math_verify if installed
    try:
        from math_verify import parse, verify

        if verify(parse(f"${gold_raw}$"), parse(f"${pred_raw}$")):
            return True, "math_verify"
    except Exception:
        pass

    # Fallback: sympy latex / tuple / expression comparison
    try:
        import sympy as sp
        from sympy.parsing.latex import parse_latex

        def _parse_expr(raw: str):
            cleaned = _strip_tex_units(_normalize_latex_text(raw))
            cleaned = re.sub(r"\\text\{[^{}]*\}", "", cleaned)
            return parse_latex(cleaned)

        p_s = _strip_tex_units(pred_norm)
        g_s = _strip_tex_units(gold_norm)
        # Handle comma-separated lists / ordered pairs
        if (p_s.startswith("(") and p_s.endswith(")") and g_s.startswith("(") and g_s.endswith(")")) or (
            "," in p_s and "," in g_s
        ):
            p_parts = p_s.strip("()[]").split(",")
            g_parts = g_s.strip("()[]").split(",")
            if len(p_parts) == len(g_parts):
                all_ok = True
                for pp, gp in zip(p_parts, g_parts):
                    if sp.simplify(_parse_expr(pp) - _parse_expr(gp)) != 0:
                        all_ok = False
                        break
                if all_ok:
                    return True, "sympy_tuple"

        pe = _parse_expr(pred_raw)
        ge = _parse_expr(gold_raw)
        diff = sp.simplify(pe - ge)
        if diff == 0:
            return True, "sympy_diff"
        if abs(complex(pe.evalf()) - complex(ge.evalf())) < 1e-7:
            return True, "sympy_evalf"
    except Exception:
        pass

    return False, f"mismatch(pred={pred_norm[:60]},gold={gold_norm[:60]})"


async def _run_one(
    sem: asyncio.Semaphore,
    client: httpx.AsyncClient,
    url: str,
    idx: int,
    item: dict[str, object],
    args: argparse.Namespace,
) -> dict[str, object]:
    """Send one MATH-500 query with streaming telemetry."""
    prompt_text = (
        f"{item['problem']}\n\n"
        "Solve the problem carefully step by step and put ONLY your final simplified answer "
        "inside \\boxed{...}."
    )
    payload: dict[str, object] = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt_text}],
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
        content = "".join(content_parts).strip()
        reasoning = "".join(reasoning_parts)

        extracted = extract_boxed_answer(content if content else reasoning)
        return {
            "unique_id": item.get("unique_id", f"math_{idx:03d}"),
            "idx": idx,
            "subject": item["subject"],
            "level": int(item["level"]),
            "gold": str(item["answer"]),
            "extracted": extracted,
            "content_tail": content[-400:],
            "latency_s": total_s,
            "ttft_s": ttft_s,
            "completion_tokens": comp_toks,
            "reasoning_tokens": reason_toks,
            "answer_tokens": ans_toks,
            "decode_tok_s": decode_tok_s,
            "think_codeblocks": len(re.findall(r"```", reasoning)) // 2,
            "finish_reason": finish_reason,
            "truncated": finish_reason == "length",
        }


async def _run_generate(args: argparse.Namespace) -> None:
    import httpx
    dataset = [json.loads(ln) for ln in args.dataset.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        dataset = dataset[: args.limit]

    done_ids: set[str] = set()
    if args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(str(json.loads(ln)["unique_id"]))

    todo = [
        (i, item)
        for i, item in enumerate(dataset)
        if str(item.get("unique_id", f"math_{i:03d}")) not in done_ids
    ]
    print(f"MATH-500 total={len(dataset)}, already_done={len(done_ids)}, todo={len(todo)}", flush=True)
    if not todo:
        return

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    url = args.base_url.rstrip("/") + "/chat/completions"
    api_key = _resolve_api_key(args.api_key)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sem = asyncio.Semaphore(args.concurrency)
    timeout = httpx.Timeout(args.timeout_s, connect=15.0)
    t0 = time.perf_counter()

    async with httpx.AsyncClient(timeout=timeout, headers=headers, trust_env=False) as client:
        tasks = [_run_one(sem, client, url, i, item, args) for i, item in todo]
        completed = 0
        with args.out_jsonl.open("a", encoding="utf-8") as f:
            for fut in asyncio.as_completed(tasks):
                res = await fut
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                completed += 1
                if completed % 25 == 0 or completed == len(todo):
                    print(
                        f"  [{completed}/{len(todo)}] last={res['unique_id']} "
                        f"tok={res['completion_tokens']} trunc={res['truncated']} "
                        f"elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return 100.0 * p, max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half))


def _mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n))


def grade_and_summarize(arm_files: dict[str, Path], out_path: Path, sampling_meta: dict[str, object]) -> None:
    """Grade raw JSONL outputs symbolically and save summary with CIs & McNemar tests."""
    arms_summary: dict[str, object] = {}
    pass_maps: dict[str, dict[str, bool]] = {}

    for name, path in arm_files.items():
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows.sort(key=lambda r: int(r["idx"]))
        n = len(rows)
        passed_cnt = 0
        by_level: dict[str, list[bool]] = {}
        by_subj: dict[str, list[bool]] = {}
        pmap: dict[str, bool] = {}
        mismatches: list[dict[str, object]] = []

        for r in rows:
            ok, reason = grade_math_answer(str(r["extracted"]), str(r["gold"]))
            uid = str(r["unique_id"])
            pmap[uid] = ok
            if ok:
                passed_cnt += 1
            else:
                mismatches.append(
                    {
                        "unique_id": uid,
                        "level": r["level"],
                        "subject": r["subject"],
                        "gold": r["gold"],
                        "extracted": r["extracted"],
                        "reason": reason,
                        "truncated": r["truncated"],
                    }
                )
            by_level.setdefault(str(r["level"]), []).append(ok)
            by_subj.setdefault(str(r["subject"]), []).append(ok)

        pass_maps[name] = pmap
        pct, ci_lo, ci_hi = _wilson_ci(passed_cnt, n)
        lats = sorted(float(r["latency_s"]) for r in rows)
        rtoks = [int(r["reasoning_tokens"]) for r in rows]
        atoks = [int(r["answer_tokens"]) for r in rows]
        ctoks = [int(r["completion_tokens"]) for r in rows]
        spds = [float(r["decode_tok_s"]) for r in rows if float(r.get("decode_tok_s", 0)) > 0]
        n_trunc = sum(1 for r in rows if r.get("truncated"))

        arms_summary[name] = {
            "n_tasks": n,
            "passed": passed_cnt,
            "pass_at_1_pct": pct,
            "wilson_ci95_pct": [ci_lo, ci_hi],
            "by_level": {
                lv: {
                    "passed": sum(vals),
                    "total": len(vals),
                    "pct": 100.0 * sum(vals) / len(vals),
                }
                for lv, vals in sorted(by_level.items())
            },
            "by_subject": {
                sb: {
                    "passed": sum(vals),
                    "total": len(vals),
                    "pct": 100.0 * sum(vals) / len(vals),
                }
                for sb, vals in sorted(by_subj.items())
            },
            "telemetry": {
                "truncated_count": n_trunc,
                "truncated_pct": 100.0 * n_trunc / max(1, n),
                "mean_reasoning_tokens": sum(rtoks) / max(1, n),
                "mean_answer_tokens": sum(atoks) / max(1, n),
                "mean_completion_tokens": sum(ctoks) / max(1, n),
                "mean_latency_s": sum(lats) / max(1, n),
                "p95_latency_s": lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0,
                "mean_decode_tok_s": sum(spds) / max(1, len(spds)),
            },
            "sample_failures": mismatches[:30],
        }

    paired: dict[str, object] = {}
    for label, a_name, b_name in (
        ("mix8_low_vs_q8_low", "mix8_low", "q8_low"),
        ("mix8_high_vs_mix8_low", "mix8_high", "mix8_low"),
    ):
        if a_name in pass_maps and b_name in pass_maps:
            am, bm = pass_maps[a_name], pass_maps[b_name]
            common = sorted(set(am) & set(bm))
            both_pass = sum(1 for k in common if am[k] and bm[k])
            a_only = sum(1 for k in common if am[k] and not bm[k])
            b_only = sum(1 for k in common if not am[k] and bm[k])
            both_fail = sum(1 for k in common if not am[k] and not bm[k])
            paired[label] = {
                "n_common": len(common),
                "both_pass": both_pass,
                f"{a_name}_only": a_only,
                f"{b_name}_only": b_only,
                "both_fail": both_fail,
                "mcnemar_exact_p": _mcnemar_exact(a_only, b_only),
            }

    payload = {
        "benchmark": "math500",
        "sampling": sampling_meta,
        "arms": arms_summary,
        "paired_comparisons": paired,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or grade MATH-500 benchmarks.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--dataset", type=Path, default=Path("/tmp/bench_datasets/math500_test.jsonl"))
    g.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    g.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    g.add_argument("--api-key", default=None)
    g.add_argument("--out-jsonl", type=Path, required=True)
    g.add_argument("--concurrency", type=int, default=6)
    g.add_argument("--max-tokens", type=int, default=8192)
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
    g.add_argument("--timeout-s", type=float, default=600.0)
    g.add_argument("--limit", type=int, default=0)

    s = sub.add_parser("grade")
    s.add_argument("--arm", action="append", nargs=2, metavar=("NAME", "RAW_JSONL"), required=True)
    s.add_argument("--sampling-json", type=str, default="{}")
    s.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "generate":
        asyncio.run(_run_generate(args))
    else:
        grade_and_summarize({n: Path(p) for n, p in args.arm}, args.out, json.loads(args.sampling_json))


if __name__ == "__main__":
    main()
