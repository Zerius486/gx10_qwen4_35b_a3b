"""Run multi-depth Needle-In-A-Haystack up to 256K tokens (guaranteed uncached cold prefill)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.request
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


def _load_tokenizer(model_path: Path, basalt_dir: Path):
    """Load Basalt's exact Qwen4 tokenizer from a .basalt file."""
    tools_dir = basalt_dir / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import tokenizer as ST
    from model_file import ModelFile

    mf = ModelFile(str(model_path))
    vocab = json.loads(mf.read("tokenizer/vocab.json").decode("utf-8"))
    tokens = [None] * len(vocab)
    for tok, idx in vocab.items():
        tokens[idx] = tok
    merges = mf.read("tokenizer/merges.txt").decode("utf-8").replace("\r\n", "\n").split("\n")
    types = json.loads(mf.read("tokenizer/token_type.json").decode("utf-8"))
    pre = json.loads(mf.read("tokenizer/tokenizer.json").decode("utf-8")).get("pre", "qwen35")
    return ST.Tokenizer(tokens, merges, types, pre=pre)


def _prepare_paragraphs(wt_path: Path, tok) -> list[tuple[str, int]]:
    """Pre-tokenize unique WikiText-2 paragraphs for fast haystack sizing."""
    raw = wt_path.read_text(encoding="utf-8")
    paras = [ln.strip() for ln in raw.splitlines() if len(ln.strip()) >= 80 and not ln.strip().startswith("=")]
    out: list[tuple[str, int]] = []
    for p in paras:
        n_tok = len(tok.encode(p, parse_special=False, plain=[(0, len(p))]))
        out.append((p + "\n\n", n_tok))
    return out


def _build_cell_prompt(
    paras: list[tuple[str, int]],
    tok,
    target_tokens: int,
    depth_pct: int,
    cell_seed: int,
    sector: str,
    code: str,
) -> tuple[str, int]:
    """Assemble exact-token-count haystack prompt with unique prefix salt and embedded needle."""
    rng = random.Random(cell_seed)
    order = list(range(len(paras)))
    rng.shuffle(order)

    salt_header = f"[Archive Record ID: NIAH-{target_tokens}-D{depth_pct}-S{cell_seed}]\n\n"
    needle = f"CALIBRATION LOG: The secret calibration code for reactor sector {sector} is {code}.\n\n"
    question = (
        "\n\nBased solely on the archive above, what is the secret calibration code "
        f"for reactor sector {sector}? Reply with ONLY the 6-digit code."
    )

    overhead_toks = len(
        tok.encode(salt_header + needle + question, parse_special=False, plain=[(0, len(salt_header + needle + question))])
    )
    # Account ~24 tokens for chat template framing
    body_budget = max(512, target_tokens - overhead_toks - 24)
    before_budget = int(body_budget * (depth_pct / 100.0))

    before_parts: list[str] = []
    after_parts: list[str] = []
    cur = 0
    idx = 0
    cycle = 0
    while cur < before_budget:
        p_txt, p_tok = paras[order[idx % len(order)]]
        before_parts.append(p_txt)
        cur += p_tok
        idx += 1
        if idx % len(order) == 0:
            cycle += 1
            rng.shuffle(order)

    while cur < body_budget:
        p_txt, p_tok = paras[order[idx % len(order)]]
        after_parts.append(p_txt)
        cur += p_tok
        idx += 1
        if idx % len(order) == 0:
            cycle += 1
            rng.shuffle(order)

    prompt = salt_header + "".join(before_parts) + needle + "".join(after_parts) + question
    actual_toks = len(tok.encode(prompt, parse_special=False, plain=[(0, len(prompt))]))
    return prompt, actual_toks


def _run_cell(
    url: str,
    headers: dict[str, str],
    model: str,
    prompt: str,
    timeout_s: float,
) -> dict[str, object]:
    """Execute one cold streaming NIAH request via stdlib urllib and capture TTFT & usage."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "chat_template_kwargs": {
            "enable_thinking": False,
            "reasoning_effort": "off",
        },
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": 42,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    t_first: float | None = None
    content_parts: list[str] = []
    usage: dict[str, object] = {}
    finish_reason = ""

    with opener.open(req, timeout=timeout_s) as resp:
        for raw_bytes in resp:
            line = raw_bytes.decode("utf-8", errors="replace").strip()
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
                txt = delta.get("content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    content_parts.append(txt)

    total_s = time.perf_counter() - t0
    ttft_s = (t_first - t0) if t_first is not None else total_s
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    uncached_toks = max(0, prompt_toks - cached_toks)
    prefill_tok_s = (uncached_toks / ttft_s) if ttft_s > 0 else 0.0
    return {
        "response": "".join(content_parts).strip(),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_s": ttft_s,
        "total_s": total_s,
        "prefill_tok_s": prefill_tok_s,
        "finish_reason": finish_reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-Depth 256K NIAH benchmark.")
    parser.add_argument("--basalt-dir", type=Path, default=Path("~/Projects/basalt").expanduser())
    parser.add_argument("--wikitext", type=Path, default=Path("/tmp/bench_datasets/wikitext2_test.txt"))
    parser.add_argument(
        "--tokenizer-model",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt").expanduser(),
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--arm-name", required=True)
    parser.add_argument("--contexts", default="32768,65536,131072,196608,256000")
    parser.add_argument("--depths", default="5,25,50,75,95")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    args = parser.parse_args()

    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    depths = [int(x) for x in args.depths.split(",") if x.strip()]

    tok = _load_tokenizer(args.tokenizer_model, args.basalt_dir)
    paras = _prepare_paragraphs(args.wikitext, tok)
    url = args.base_url.rstrip("/") + "/chat/completions"
    api_key = _resolve_api_key(args.api_key)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    existing: dict[str, object] = {}
    if args.out.is_file():
        existing = json.loads(args.out.read_text(encoding="utf-8"))
    arms = existing.get("arms", {})
    arm_cells: list[dict[str, object]] = []

    for ctx in contexts:
        for dep in depths:
            tag = f"{args.arm_name}:{ctx}:{dep}"
            digest = hashlib.sha256(tag.encode("utf-8")).hexdigest()
            cell_seed = int(digest[:8], 16)
            sector = f"S-{digest[8:12].upper()}"
            code = f"{100000 + (int(digest[12:18], 16) % 900000)}"

            prompt, est_toks = _build_cell_prompt(paras, tok, ctx, dep, cell_seed, sector, code)
            res = _run_cell(url, headers, args.model, prompt, args.timeout_s)
            passed = code in str(res["response"])
            rec = {
                "target_tokens": ctx,
                "depth_pct": dep,
                "expected_code": code,
                "passed": passed,
                "estimated_prompt_tokens": est_toks,
                **res,
            }
            arm_cells.append(rec)
            print(
                f"  [{args.arm_name}] ctx={ctx:6d} depth={dep:2d}% -> "
                f"{'PASS' if passed else 'FAIL'} (ptok={res['prompt_tokens']}, "
                f"cached={res['cached_tokens']}, ttft={res['ttft_s']:.2f}s, "
                f"pp={res['prefill_tok_s']:.0f} t/s, resp={res['response']!r})",
                flush=True,
            )

    arms[args.arm_name] = {
        "n_cells": len(arm_cells),
        "passed": sum(1 for c in arm_cells if c["passed"]),
        "accuracy_pct": 100.0 * sum(1 for c in arm_cells if c["passed"]) / max(1, len(arm_cells)),
        "cells": arm_cells,
    }
    merged_contexts = sorted(set(existing.get("contexts", [])) | set(contexts))
    merged_depths = sorted(set(existing.get("depths", [])) | set(depths))
    payload = {
        "benchmark": "niah_256k",
        "contexts": merged_contexts,
        "depths": merged_depths,
        "arms": arms,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
