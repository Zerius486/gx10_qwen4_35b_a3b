"""Benchmark KV cache formats for speed, memory footprint, 128K/256K decode, and 256K NIAH."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_niah_256k import _load_tokenizer, _prepare_paragraphs, _resolve_api_key
from parse_basalt_bench import parse_bench_file


def _stream_long_prompt(
    url: str,
    headers: dict[str, str],
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 900.0,
) -> dict[str, object]:
    """Run one cold long-context prompt + multi-token generation and measure TTFT & decode speed."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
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
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    t_first: float | None = None
    t_last: float | None = None
    usage: dict[str, object] = {}
    out_chars = 0

    with opener.open(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                txt = (ch.get("delta") or {}).get("content") or ""
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    out_chars += len(txt)

    t_end = t_last or time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(1e-6, t_end - (t_first or t_end))
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    uncached = max(0, prompt_toks - cached_toks)
    decode_toks = max(0, comp_toks - 1)
    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 3),
        "decode_s": round(decode_s, 3),
        "prefill_tok_s": round(uncached / max(1e-6, ttft_s), 2),
        "decode_tok_s": round(decode_toks / decode_s, 2) if decode_toks > 0 else 0.0,
        "out_chars": out_chars,
    }


def _build_repeat_prompt(paras: list[tuple[str, int]], tok, target_tokens: int, salt: str) -> str:
    """Build deterministic cold long-context continuation prompt."""
    header = f"[Benchmark Salt: {salt}]\nSummarize the key historical themes and write a structured multi-point analysis (~250 words) of the following archive:\n\n"
    footer = "\n\nProvide a detailed multi-paragraph analysis now."
    budget = target_tokens - len(tok.encode(header + footer, parse_special=False, plain=[(0, len(header + footer))])) - 24
    parts = [header]
    cur = 0
    idx = 0
    while cur < budget:
        txt, n_tok = paras[idx % len(paras)]
        parts.append(txt)
        cur += n_tok
        idx += 1
    parts.append(footer)
    return "".join(parts)


def _extract_server_kv_info(log_path: Path, pid_file: Path) -> dict[str, object]:
    """Parse KV cache / memory lines from Basalt server log and /proc/<pid>/status."""
    info: dict[str, object] = {"kv_log_lines": [], "rss_mib": None}
    if log_path.is_file():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        kv_lines = [ln.strip() for ln in lines if re.search(r"\bkv\b|bytes/cell|k8v5|k8v4|paged|pool", ln, re.I)]
        info["kv_log_lines"] = kv_lines[:20]
    if pid_file.is_file():
        pid_txt = pid_file.read_text().strip()
        if pid_txt.isdigit():
            st_path = Path(f"/proc/{pid_txt}/status")
            if st_path.is_file():
                for ln in st_path.read_text().splitlines():
                    if ln.startswith("VmRSS:"):
                        kb = int(ln.split()[1])
                        info["rss_mib"] = round(kb / 1024.0, 1)
                        break
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark KV formats for speed, RAM, and 256K NIAH.")
    parser.add_argument("--basalt-dir", type=Path, default=Path("~/Projects/basalt").expanduser())
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--wikitext", type=Path, default=Path("/tmp/bench_datasets/wikitext2_test.txt"))
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt").expanduser(),
    )
    parser.add_argument("--bench-kvs", nargs="+", default=["int8", "k8v5", "k8v4", "nvfp4"])
    parser.add_argument("--serve-kvs", nargs="+", default=["int8", "k8v5", "k8v4"])
    parser.add_argument("--niah-kvs", nargs="+", default=["k8v5", "k8v4"])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "kv_sweep_summary.json",
    )
    args = parser.parse_args()

    bench_bin = args.basalt_dir / "bin" / "basalt-bench"
    serve_sh = args.repo_dir / "scripts" / "serve.sh"
    niah_py = args.repo_dir / "scripts" / "bench_niah_256k.py"
    raw_dir = args.repo_dir / "results"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. basalt-bench sweep
    bench_results: dict[str, object] = {}
    for kv in args.bench_kvs:
        txt_path = raw_dir / f"kv_bench_{kv}.txt"
        cmd = [
            str(bench_bin),
            "--model",
            str(args.model_path),
            "-p",
            "16384,32768,65536",
            "-t",
            "conv,struct,prose",
            "--",
            "--drafter",
            "dflash2",
            "--kv",
            kv,
            "--mmap-experts",
            "--exp",
            "q8_tile_min=256",
        ]
        print(f"Running basalt-bench --kv {kv}...", flush=True)
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        txt_path.write_text(res.stdout, encoding="utf-8")
        bench_results[kv] = parse_bench_file(txt_path)
        print(f"  {kv}: {bench_results[kv]}", flush=True)

    # 2. Factual --route-tail-skip check on GB10 UMA
    tail_txt = raw_dir / "kv_bench_int8_tailskip5.txt"
    print("Verifying --route-tail-skip 5 under --mmap-experts...", flush=True)
    tail_res = subprocess.run(
        [
            str(bench_bin),
            "--model",
            str(args.model_path),
            "-p",
            "16384",
            "-t",
            "conv,struct,prose",
            "--",
            "--drafter",
            "dflash2",
            "--kv",
            "int8",
            "--mmap-experts",
            "--route-tail-skip",
            "5",
            "--exp",
            "q8_tile_min=256",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    tail_txt.write_text(tail_res.stdout, encoding="utf-8")
    route_tail_check = parse_bench_file(tail_txt)

    # 3. Live 256K server long-context throughput + NIAH
    tok = _load_tokenizer(args.model_path, args.basalt_dir)
    paras = _prepare_paragraphs(args.wikitext, tok)
    api_key = _resolve_api_key(None)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = "http://127.0.0.1:8000/v1/chat/completions"

    server_results: dict[str, object] = {}
    niah_tmp = raw_dir / "kv_niah_tmp.json"
    if niah_tmp.exists():
        niah_tmp.unlink()

    try:
        for kv in args.serve_kvs:
            print(f"\nStarting serve.sh (KV_CACHE={kv}, MAX_CONTEXT=262144, VISION_MODE=off)...", flush=True)
            env = dict(os.environ)
            env.update(
                {
                    "MODEL": str(args.model_path),
                    "HOST": "127.0.0.1",
                    "PORT": "8000",
                    "MAX_CONTEXT": "262144",
                    "MAX_RUNNING": "8",
                    "VISION_MODE": "off",
                    "KV_CACHE": kv,
                    "EXP_FLAGS": "q8_tile_min=256",
                }
            )
            subprocess.run([str(serve_sh), "restart", "240"], env=env, check=True)
            sys_info = _extract_server_kv_info(Path("/tmp/basalt_serve_8000.log"), Path("/tmp/basalt_serve_8000.pid"))

            long_ctx_runs: dict[str, object] = {}
            for ctx_len in (131072, 256000):
                prompt = _build_repeat_prompt(paras, tok, ctx_len, f"kv-{kv}-{ctx_len}-{time.time_ns()}")
                print(f"  [{kv}] long-context prompt={ctx_len}, max_tokens=256...", flush=True)
                res = _stream_long_prompt(url, headers, "Qwen4-35B-A3B-FP8", prompt, max_tokens=256)
                long_ctx_runs[str(ctx_len)] = res
                print(f"    -> {res}", flush=True)

            niah_res = None
            if kv in args.niah_kvs:
                print(f"  [{kv}] Running 256K 5-depth NIAH...", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        str(niah_py),
                        "--basalt-dir",
                        str(args.basalt_dir),
                        "--wikitext",
                        str(args.wikitext),
                        "--tokenizer-model",
                        str(args.model_path),
                        "--arm-name",
                        f"mix8_{kv}",
                        "--contexts",
                        "256000",
                        "--depths",
                        "5,25,50,75,95",
                        "--out",
                        str(niah_tmp),
                    ],
                    check=True,
                )
                niah_data = json.loads(niah_tmp.read_text(encoding="utf-8"))
                niah_res = niah_data["arms"][f"mix8_{kv}"]

            server_results[kv] = {
                "server_info": sys_info,
                "long_context_decode": long_ctx_runs,
                "niah_256k": niah_res,
            }
    finally:
        subprocess.run([str(serve_sh), "stop"], env={**os.environ, "HOST": "127.0.0.1", "PORT": "8000"}, check=False)

    payload = {
        "benchmark": "basalt_kv_longctx_and_niah",
        "model": args.model_path.name,
        "basalt_bench": bench_results,
        "route_tail_skip_5_p16k": route_tail_check,
        "server_256k": server_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
