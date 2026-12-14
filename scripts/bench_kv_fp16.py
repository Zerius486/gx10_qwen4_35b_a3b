"""Benchmark --kv fp16 vs --kv int8 on Qwen4-35B-A3B (10 QSA layers): 4-domain KLD, speed, concurrency & 256K."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bench_kld_ppl import (
    _bootstrap_summary,
    _load_tokenizer as _load_kld_tok,
    build_four_domain_corpus,
    compute_pair_rows,
    score_model_chunks,
)
from bench_kv_longctx import _build_repeat_prompt, _extract_server_kv_info, _stream_long_prompt
from bench_kv_sweep import _paired_kld_diff
from bench_niah_256k import _load_tokenizer as _load_niah_tok, _prepare_paragraphs, _resolve_api_key
from parse_basalt_bench import parse_bench_file


def _free_mem_mib() -> dict[str, int]:
    """Read MemUsed and MemAvailable from `free -m`."""
    res = subprocess.run(["free", "-m"], capture_output=True, text=True, check=True)
    for ln in res.stdout.splitlines():
        if ln.startswith("Mem:"):
            parts = ln.split()
            return {"total_mib": int(parts[1]), "used_mib": int(parts[2]), "available_mib": int(parts[6])}
    return {}


def _run_c4_batch(
    url: str,
    headers: dict[str, str],
    paras: list[tuple[str, int]],
    tok,
    prompt_len: int,
    max_tokens: int,
    tag: str,
) -> dict[str, object]:
    """Run 4 concurrent requests at cold prompt_len and report aggregate + per-request tok/s."""
    prompts = [
        _build_repeat_prompt(paras, tok, prompt_len, f"{tag}-slot{i}-{time.time_ns()}")
        for i in range(4)
    ]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(_stream_long_prompt, url, headers, "Qwen4-35B-A3B-FP8", p, max_tokens)
            for p in prompts
        ]
        items = [f.result() for f in futs]
    wall_s = max(1e-6, time.perf_counter() - t0)
    tot_comp = sum(int(x["completion_tokens"]) for x in items)
    return {
        "concurrency": 4,
        "target_prompt_tokens": prompt_len,
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": tot_comp,
        "agg_total_tok_s": round(tot_comp / wall_s, 2),
        "mean_per_req_decode_tok_s": round(statistics.mean(float(x["decode_tok_s"]) for x in items), 2),
        "mean_ttft_s": round(statistics.mean(float(x["ttft_s"]) for x in items), 3),
        "mean_cached_tokens": round(statistics.mean(int(x["cached_tokens"]) for x in items), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark --kv fp16 vs --kv int8 on gx10.")
    parser.add_argument("--basalt-dir", type=Path, default=Path("~/Projects/basalt").expanduser())
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--datasets-dir", type=Path, default=Path("/tmp/bench_datasets"))
    parser.add_argument("--wikitext", type=Path, default=Path("/tmp/bench_datasets/wikitext2_test.txt"))
    parser.add_argument(
        "--q8-model",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt").expanduser(),
    )
    parser.add_argument(
        "--mix8-model",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt").expanduser(),
    )
    parser.add_argument("--chunk-tokens", type=int, default=1024)
    parser.add_argument("--ppl-t", type=int, default=16)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--exp-flags", type=str, default="q8_tile_min=256")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "kv_fp16_comparison.json",
    )
    args = parser.parse_args()

    engine_bin = args.basalt_dir / "bin" / "basalt"
    bench_bin = args.basalt_dir / "bin" / "basalt-bench"
    serve_sh = args.repo_dir / "scripts" / "serve.sh"

    subprocess.run(["systemctl", "--user", "stop", "basalt-qwen4.service"], check=False)
    time.sleep(2)

    try:
        # ------------------------------------------------------------------
        # 1. 4-Domain KLD & PPL vs lossless Q8_0 (fp16 KV)
        # ------------------------------------------------------------------
        tok_kld = _load_kld_tok(args.q8_model, args.basalt_dir)
        corpus = build_four_domain_corpus(
            tok_kld, args.datasets_dir, args.repo_dir, args.basalt_dir, chunk_tokens=args.chunk_tokens
        )
        domain_counts: dict[str, int] = {}
        for c in corpus:
            d = str(c["domain"])
            domain_counts[d] = domain_counts.get(d, 0) + 1
        max_ctx = args.chunk_tokens + 512

        with tempfile.TemporaryDirectory(prefix="basalt-kv-fp16-kld-") as tmp:
            tmp_p = Path(tmp)
            scored: dict[str, list[Path]] = {}
            timings: dict[str, float] = {}
            for key, model_p, kv in (
                ("q8_fp16", args.q8_model, "fp16"),
                ("q8_int8", args.q8_model, "int8"),
                ("mix8_fp16", args.mix8_model, "fp16"),
                ("mix8_int8", args.mix8_model, "int8"),
            ):
                print(f"[KLD] Scoring {key} ({model_p.name}, --kv {kv})...", flush=True)
                t0 = time.time()
                scored[key] = score_model_chunks(
                    engine_bin=engine_bin,
                    model_path=model_p,
                    corpus=corpus,
                    out_dir=tmp_p / key,
                    max_context=max_ctx,
                    ppl_t=args.ppl_t,
                    exp_flags=args.exp_flags,
                    kv_cache=kv,
                )
                timings[key] = round(time.time() - t0, 2)

            ref_files = scored["q8_fp16"]
            vs_q8_fp16: dict[str, object] = {}
            pairs: dict[str, dict[str, object]] = {}
            for key in ("q8_int8", "mix8_fp16", "mix8_int8"):
                pair = compute_pair_rows(corpus, ref_files, scored[key])
                pairs[key] = pair
                all_mask = np.ones(len(pair["kld"]), dtype=bool)
                per_dom = {
                    dom: _bootstrap_summary(pair, pair["domain"] == dom, len(corpus), args.boot, seed=0)
                    for dom in sorted(domain_counts)
                }
                vs_q8_fp16[key] = {
                    "score_seconds": timings[key],
                    "overall": _bootstrap_summary(pair, all_mask, len(corpus), args.boot, seed=0),
                    "by_domain": per_dom,
                }

            # Pure KV drift on MIX8-32 (mix8_int8 vs mix8_fp16)
            pure_mix8_kv = compute_pair_rows(corpus, scored["mix8_fp16"], scored["mix8_int8"])
            all_m = np.ones(len(pure_mix8_kv["kld"]), dtype=bool)
            paired_boot = {
                "mix8_int8_minus_mix8_fp16": _paired_kld_diff(
                    pairs["mix8_fp16"], pairs["mix8_int8"], len(corpus), args.boot, seed=0
                ),
                "pure_int8_kv_drift_on_mix8": {
                    "overall": _bootstrap_summary(pure_mix8_kv, all_m, len(corpus), args.boot, seed=0),
                    "by_domain": {
                        dom: _bootstrap_summary(
                            pure_mix8_kv, pure_mix8_kv["domain"] == dom, len(corpus), args.boot, seed=0
                        )
                        for dom in sorted(domain_counts)
                    },
                },
            }

        # ------------------------------------------------------------------
        # 2. basalt-bench Throughput Parity on MIX8-32
        # ------------------------------------------------------------------
        bench_results: dict[str, object] = {}
        with tempfile.TemporaryDirectory(prefix="basalt-kv-fp16-bench-") as tmpb:
            for kv in ("int8", "fp16"):
                print(f"[Bench] Running basalt-bench --kv {kv}...", flush=True)
                res = subprocess.run(
                    [
                        str(bench_bin),
                        "--model",
                        str(args.mix8_model),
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
                        args.exp_flags,
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                txt_p = Path(tmpb) / f"bench_{kv}.txt"
                txt_p.write_text(res.stdout, encoding="utf-8")
                bench_results[kv] = parse_bench_file(txt_p)
                print(f"  {kv}: {bench_results[kv]}", flush=True)

        # ------------------------------------------------------------------
        # 3. Live Server 256K + c=4 Concurrency + Memory Footprint
        # ------------------------------------------------------------------
        tok_srv = _load_niah_tok(args.mix8_model, args.basalt_dir)
        paras = _prepare_paragraphs(args.wikitext, tok_srv)
        api_key = _resolve_api_key(None)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        url = "http://127.0.0.1:8000/v1/chat/completions"

        server_results: dict[str, object] = {}
        try:
            for kv in ("int8", "fp16"):
                print(f"\n[Server] Starting serve.sh (KV_CACHE={kv}, 256K, VISION=off)...", flush=True)
                env = dict(os.environ)
                env.update(
                    {
                        "MODEL": str(args.mix8_model),
                        "HOST": "127.0.0.1",
                        "PORT": "8000",
                        "MAX_CONTEXT": "262144",
                        "MAX_RUNNING": "8",
                        "VISION_MODE": "off",
                        "KV_CACHE": kv,
                        "EXP_FLAGS": args.exp_flags,
                    }
                )
                subprocess.run([str(serve_sh), "restart", "240"], env=env, check=True)
                sys_info = _extract_server_kv_info(Path("/tmp/basalt_serve_8000.log"), Path("/tmp/basalt_serve_8000.pid"))
                sys_info["idle_free_mem"] = _free_mem_mib()

                c4_runs: dict[str, object] = {}
                for plen in (1024, 8192):
                    print(f"  [{kv}] c=4 batch p={plen}, max_tokens=256...", flush=True)
                    c4_runs[str(plen)] = _run_c4_batch(url, headers, paras, tok_srv, plen, 256, f"kv-{kv}-c4-p{plen}")
                    print(f"    -> {c4_runs[str(plen)]}", flush=True)

                long_runs: dict[str, object] = {}
                for ctx_len in (131072, 256000):
                    prompt = _build_repeat_prompt(paras, tok_srv, ctx_len, f"kv-{kv}-{ctx_len}-{time.time_ns()}")
                    print(f"  [{kv}] c=1 long-context prompt={ctx_len}, max_tokens=256...", flush=True)
                    long_runs[str(ctx_len)] = _stream_long_prompt(url, headers, "Qwen4-35B-A3B-FP8", prompt, max_tokens=256)
                    print(f"    -> {long_runs[str(ctx_len)]}", flush=True)

                sys_info["post_256k_free_mem"] = _free_mem_mib()
                server_results[kv] = {
                    "server_info": sys_info,
                    "concurrency_c4": c4_runs,
                    "long_context_decode": long_runs,
                }
        finally:
            subprocess.run([str(serve_sh), "stop"], env={**os.environ, "HOST": "127.0.0.1", "PORT": "8000"}, check=False)

        payload = {
            "benchmark": "kv_fp16_vs_int8",
            "q8_reference": args.q8_model.name,
            "target_model": args.mix8_model.name,
            "kld_vs_q8_fp16": vs_q8_fp16,
            "kld_paired_analysis": paired_boot,
            "basalt_bench": bench_results,
            "server_256k": server_results,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}", flush=True)
    finally:
        print("Restoring basalt-qwen4.service...", flush=True)
        subprocess.run(["systemctl", "--user", "start", "basalt-qwen4.service"], check=False)


if __name__ == "__main__":
    main()
