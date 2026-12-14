"""Evaluate 4-domain KL-divergence, Perplexity, and Top-K agreement across Basalt packs."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def _load_tokenizer(model_path: Path, basalt_dir: Path):
    """Load Basalt's exact byte-level BPE tokenizer embedded inside a .basalt file."""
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


def _encode_chunks(
    tok,
    text: str,
    chunk_tokens: int,
    max_chunks: int,
) -> list[list[int]]:
    """Tokenize plain text without special-token parsing and slice disjoint fixed-length chunks."""
    ids = tok.encode(text, parse_special=False, plain=[(0, len(text))])
    n_avail = len(ids) // chunk_tokens
    n_take = min(n_avail, max_chunks)
    return [ids[i * chunk_tokens : (i + 1) * chunk_tokens] for i in range(n_take)]


def build_four_domain_corpus(
    tok,
    datasets_dir: Path,
    repo_dir: Path,
    basalt_dir: Path,
    chunk_tokens: int = 1024,
) -> list[dict[str, object]]:
    """Build deterministic non-overlapping 4-domain token chunks."""
    corpus: list[dict[str, object]] = []

    # 1. WikiText-2 test split (target: 16 chunks)
    wt_text = (datasets_dir / "wikitext2_test.txt").read_text(encoding="utf-8")
    for idx, ch in enumerate(_encode_chunks(tok, wt_text, chunk_tokens, 16)):
        corpus.append({"domain": "wikitext2", "chunk_id": f"wikitext2_{idx:02d}", "ids": ch})

    # 2. Code (HumanEval+ prompts/solutions + SM121 C++/CUDA kernels, target: 8 chunks)
    code_parts: list[str] = []
    with (datasets_dir / "humaneval_plus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            code_parts.append(row["prompt"] + row["canonical_solution"] + "\n\n")
    for rel in (
        "src/vision/vision_kernels.cu",
        "src/models/qwen4exp/prefill/moe_q8_0.cu",
    ):
        p = basalt_dir / rel
        if p.is_file():
            code_parts.append(p.read_text(encoding="utf-8") + "\n\n")
    for idx, ch in enumerate(_encode_chunks(tok, "".join(code_parts), chunk_tokens, 8)):
        corpus.append({"domain": "code", "chunk_id": f"code_{idx:02d}", "ids": ch})

    # 3. Math (MATH-500 problems + reference solutions, target: 8 chunks)
    math_parts: list[str] = []
    with (datasets_dir / "math500_test.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            math_parts.append(f"Problem: {row['problem']}\nSolution: {row['solution']}\n\n")
    for idx, ch in enumerate(_encode_chunks(tok, "".join(math_parts), chunk_tokens, 8)):
        corpus.append({"domain": "math", "chunk_id": f"math_{idx:02d}", "ids": ch})

    # 4. Chinese / Mixed technical docs (unique repo docs + benchmark prompts, target: 8 chunks)
    zh_parts: list[str] = []
    for rel in ("README_zh.md", "patches/README.md"):
        p = repo_dir / rel
        if p.is_file():
            zh_parts.append(p.read_text(encoding="utf-8") + "\n\n")
    for rel in ("benchmarks/suite_effort.json", "benchmarks/suite_v1.json"):
        p = repo_dir / rel
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for vals in data.values():
                    if isinstance(vals, list):
                        for item in vals:
                            if isinstance(item, dict) and "prompt" in item:
                                zh_parts.append(str(item["prompt"]) + "\n\n")
            elif isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "prompt" in item:
                        zh_parts.append(str(item["prompt"]) + "\n\n")
    for idx, ch in enumerate(_encode_chunks(tok, "".join(zh_parts), chunk_tokens, 8)):
        corpus.append({"domain": "zh_mixed", "chunk_id": f"zh_mixed_{idx:02d}", "ids": ch})

    return corpus


def score_model_chunks(
    engine_bin: Path,
    model_path: Path,
    corpus: list[dict[str, object]],
    out_dir: Path,
    max_context: int,
    ppl_t: int,
    exp_flags: str,
    kv_cache: str = "int8",
) -> list[Path]:
    """Run teacher-forced `basalt --serve` scoring and write one TSV file per chunk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_file = out_dir / "rows.txt"
    if rows_file.exists():
        rows_file.unlink()
    log_path = out_dir / "engine.log"

    cmd = [
        str(engine_bin),
        "--serve",
        "--model",
        str(model_path),
        "--drafter",
        "dflash2",
        "--kv",
        kv_cache,
        "--mmap-experts",
        "--prompt-cache",
        "0",
        "--max-context",
        str(max_context),
        "--ppl-out",
        str(rows_file),
    ]
    if exp_flags:
        cmd.extend(["--exp", exp_flags])

    t0 = time.time()
    chunk_files: list[Path] = []
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log_f,
            text=True,
            bufsize=1,
        )
        try:
            assert proc.stdout is not None and proc.stdin is not None
            for line in proc.stdout:
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError(f"Engine exited before READY for {model_path}; see {log_path}")

            prev = 0
            for idx, item in enumerate(corpus):
                ids_str = ",".join(str(x) for x in item["ids"])
                proc.stdin.write(f"GEN 1 score=0 score_top=256 ppl_t={ppl_t} {ids_str}\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    if line.startswith("ERR"):
                        raise RuntimeError(f"Chunk {item['chunk_id']} failed: {line.strip()}")
                    if line.startswith("DONE"):
                        break
                else:
                    raise RuntimeError(f"Engine EOF on chunk {item['chunk_id']}; see {log_path}")

                size = rows_file.stat().st_size
                with rows_file.open("rb") as rf:
                    rf.seek(prev)
                    raw_chunk = rf.read(size - prev)
                prev = size

                c_path = out_dir / f"chunk_{idx:03d}.tsv"
                c_path.write_bytes(raw_chunk)
                chunk_files.append(c_path)
                if (idx + 1) % 8 == 0 or (idx + 1) == len(corpus):
                    print(
                        f"  [{model_path.name}] {idx + 1}/{len(corpus)} chunks "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )

            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=180)
        finally:
            if proc.poll() is None:
                proc.kill()
            if rows_file.exists():
                rows_file.unlink()
    return chunk_files


def _parse_chunk_rows(path: Path) -> list[tuple[int, int, float, list[int], list[float], dict[int, float]]]:
    """Parse one chunk's `--ppl-out` TSV into per-position log-prob records."""
    rows: list[tuple[int, int, float, list[int], list[float], dict[int, float]]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            pos = int(parts[0])
            target = int(parts[1])
            lp_target = float(parts[2])
            topk_ids: list[int] = []
            topk_lps: list[float] = []
            lp_map: dict[int, float] = {}
            for kv in parts[4:]:
                tid_s, _, lp_s = kv.partition(":")
                tid = int(tid_s)
                lp = float(lp_s)
                topk_ids.append(tid)
                topk_lps.append(lp)
                lp_map[tid] = lp
            rows.append((pos, target, lp_target, topk_ids, topk_lps, lp_map))
    return rows


def compute_pair_rows(
    corpus: list[dict[str, object]],
    ref_files: list[Path],
    test_files: list[Path],
) -> dict[str, object]:
    """Compute per-row KLD, NLL, Top-1/Top-5 agreement, and tail diagnostics."""
    klds: list[float] = []
    nll_refs: list[float] = []
    nll_tests: list[float] = []
    top1_hits: list[float] = []
    top5_hits: list[float] = []
    dps: list[float] = []
    chunk_idxs: list[int] = []
    domains: list[str] = []
    missing_ids_total = 0
    ref_ids_total = 0
    missing_mass_total = 0.0

    for c_idx, (item, r_path, t_path) in enumerate(zip(corpus, ref_files, test_files)):
        r_rows = _parse_chunk_rows(r_path)
        t_rows = _parse_chunk_rows(t_path)
        if len(r_rows) != len(t_rows) or not r_rows:
            raise ValueError(
                f"Row count mismatch in chunk {item['chunk_id']}: ref={len(r_rows)}, test={len(t_rows)}"
            )
        dom = str(item["domain"])
        for rr, tr in zip(r_rows, t_rows):
            r_pos, r_tgt, r_lpt, r_ids, r_lps, _ = rr
            t_pos, t_tgt, t_lpt, t_ids, t_lps, t_map = tr
            if r_pos != t_pos or r_tgt != t_tgt:
                raise ValueError(
                    f"Alignment mismatch at chunk {item['chunk_id']} pos ({r_pos},{t_pos}) tgt ({r_tgt},{t_tgt})"
                )

            # Mirror Basalt tools/quality_suite/score.py top-K + leftover bucket KLD
            r_arr_lp = np.asarray(r_lps, dtype=np.float64)
            p = np.exp(r_arr_lp)
            p_sum = float(p.sum())
            lp_left = max(0.0, 1.0 - p_sum)

            t_lookup = dict(t_map)
            t_lookup.setdefault(t_tgt, t_lpt)
            t_min = min(t_lps) if t_lps else t_lpt

            t_aligned = np.empty(len(r_ids), dtype=np.float64)
            miss_here = 0
            miss_mass_here = 0.0
            for j, tid in enumerate(r_ids):
                val = t_lookup.get(tid)
                if val is None:
                    val = t_min
                    miss_here += 1
                    miss_mass_here += float(p[j])
                t_aligned[j] = val

            missing_ids_total += miss_here
            ref_ids_total += len(r_ids)
            missing_mass_total += miss_mass_here

            lq_left = max(1e-12, 1.0 - float(np.exp(t_aligned).sum()))
            kl = float((p * (r_arr_lp - t_aligned)).sum())
            if lp_left > 0.0:
                kl += lp_left * math.log(lp_left / lq_left)

            r_top1_pos = int(np.argmax(r_arr_lp))
            r_top1_id = r_ids[r_top1_pos]
            t_top_order = sorted(range(len(t_ids)), key=lambda i: t_lps[i], reverse=True)
            t_top1_id = t_ids[t_top_order[0]]
            t_top5_ids = {t_ids[i] for i in t_top_order[:5]}

            klds.append(kl)
            nll_refs.append(-r_lpt)
            nll_tests.append(-t_lpt)
            top1_hits.append(1.0 if r_top1_id == t_top1_id else 0.0)
            top5_hits.append(1.0 if r_top1_id in t_top5_ids else 0.0)
            dps.append(math.exp(float(t_aligned[r_top1_pos])) - float(p[r_top1_pos]))
            chunk_idxs.append(c_idx)
            domains.append(dom)

    return {
        "kld": np.asarray(klds, dtype=np.float64),
        "nll_ref": np.asarray(nll_refs, dtype=np.float64),
        "nll_test": np.asarray(nll_tests, dtype=np.float64),
        "top1": np.asarray(top1_hits, dtype=np.float64),
        "top5": np.asarray(top5_hits, dtype=np.float64),
        "dp": np.asarray(dps, dtype=np.float64),
        "chunk_idx": np.asarray(chunk_idxs, dtype=np.int64),
        "domain": np.asarray(domains),
        "missing_ref_ids_frac": missing_ids_total / max(1, ref_ids_total),
        "missing_ref_mass_mean": missing_mass_total / max(1, len(klds)),
    }


def _bootstrap_summary(
    pair: dict[str, object],
    mask: np.ndarray,
    n_chunks_total: int,
    boot: int,
    seed: int,
) -> dict[str, object]:
    """Summarize per-row metrics using chunk-clustered bootstrap (B=2000, seed=0)."""
    kld = pair["kld"][mask]
    nll_r = pair["nll_ref"][mask]
    nll_t = pair["nll_test"][mask]
    dnll = nll_t - nll_r
    top1 = pair["top1"][mask]
    top5 = pair["top5"][mask]
    dp = pair["dp"][mask]
    cidx = pair["chunk_idx"][mask]

    unique_c = np.unique(cidx)
    remap = np.full(n_chunks_total, -1, dtype=np.int64)
    remap[unique_c] = np.arange(len(unique_c))
    c = remap[cidx]
    nc = len(unique_c)

    cnt = np.bincount(c, minlength=nc).astype(np.float64)
    s_kld = np.bincount(c, weights=kld, minlength=nc)
    s_nr = np.bincount(c, weights=nll_r, minlength=nc)
    s_nt = np.bincount(c, weights=nll_t, minlength=nc)
    s_dn = np.bincount(c, weights=dnll, minlength=nc)
    s_abs_dn = np.bincount(c, weights=np.abs(dnll), minlength=nc)
    s_t1 = np.bincount(c, weights=top1, minlength=nc)
    s_t5 = np.bincount(c, weights=top5, minlength=nc)
    s_dp = np.bincount(c, weights=dp, minlength=nc)
    s_dp2 = np.bincount(c, weights=dp * dp, minlength=nc)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nc, size=(boot, nc))

    def _stat(fn):
        full = float(fn(
            {
                "kld": s_kld.sum(),
                "nr": s_nr.sum(),
                "nt": s_nt.sum(),
                "dn": s_dn.sum(),
                "abs_dn": s_abs_dn.sum(),
                "t1": s_t1.sum(),
                "t5": s_t5.sum(),
                "dp": s_dp.sum(),
                "dp2": s_dp2.sum(),
            },
            cnt.sum(),
        ))
        bs = fn(
            {
                "kld": s_kld[idx].sum(axis=1),
                "nr": s_nr[idx].sum(axis=1),
                "nt": s_nt[idx].sum(axis=1),
                "dn": s_dn[idx].sum(axis=1),
                "abs_dn": s_abs_dn[idx].sum(axis=1),
                "t1": s_t1[idx].sum(axis=1),
                "t5": s_t5[idx].sum(axis=1),
                "dp": s_dp[idx].sum(axis=1),
                "dp2": s_dp2[idx].sum(axis=1),
            },
            cnt[idx].sum(axis=1),
        )
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"mean": full, "se": float(bs.std(ddof=1)), "ci95": [float(lo), float(hi)]}

    ppl_ref = _stat(lambda s, n: np.exp(s["nr"] / n))
    ppl_test = _stat(lambda s, n: np.exp(s["nt"] / n))
    ppl_ratio = _stat(lambda s, n: np.exp(s["dn"] / n))
    delta_ppl = _stat(lambda s, n: np.exp(s["nt"] / n) - np.exp(s["nr"] / n))
    kld_stat = _stat(lambda s, n: s["kld"] / n)
    top1_stat = _stat(lambda s, n: s["t1"] / n)
    top5_stat = _stat(lambda s, n: s["t5"] / n)
    abs_dnll_stat = _stat(lambda s, n: s["abs_dn"] / n)
    dp_mean_stat = _stat(lambda s, n: s["dp"] / n)
    dp_rms_stat = _stat(lambda s, n: np.sqrt(s["dp2"] / n))

    q = np.percentile(kld, [50, 90, 95, 99, 99.9, 100])
    return {
        "n_rows": int(mask.sum()),
        "n_chunks": int(nc),
        "ppl_ref": ppl_ref,
        "ppl_test": ppl_test,
        "ppl_ratio": ppl_ratio,
        "delta_ppl": delta_ppl,
        "kld": {
            **kld_stat,
            "percentiles": {
                "median": float(q[0]),
                "p90": float(q[1]),
                "p95": float(q[2]),
                "p99": float(q[3]),
                "p99_9": float(q[4]),
                "max": float(q[5]),
            },
        },
        "top1_agree": top1_stat,
        "top5_agree": top5_stat,
        "mean_abs_dnll": abs_dnll_stat,
        "dp_mean": dp_mean_stat,
        "dp_rms": dp_rms_stat,
    }


def _paired_comparison(
    pair_mix8: dict[str, object],
    pair_nvfp4: dict[str, object],
    n_chunks_total: int,
    boot: int,
    seed: int,
) -> dict[str, object]:
    """Paired chunk-clustered bootstrap comparing NVFP4 vs MIX8-32 relative to Q8_0."""
    cidx = pair_mix8["chunk_idx"]
    cnt = np.bincount(cidx, minlength=n_chunks_total).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_chunks_total, size=(boot, n_chunks_total))

    out: dict[str, object] = {}
    for key, arr_m, arr_n in (
        ("kld_nvfp4_minus_mix8", pair_mix8["kld"], pair_nvfp4["kld"]),
        ("top1_nvfp4_minus_mix8", pair_mix8["top1"], pair_nvfp4["top1"]),
        (
            "dnll_nvfp4_minus_mix8",
            pair_mix8["nll_test"] - pair_mix8["nll_ref"],
            pair_nvfp4["nll_test"] - pair_nvfp4["nll_ref"],
        ),
    ):
        diff = arr_n - arr_m
        sm = np.bincount(cidx, weights=arr_m, minlength=n_chunks_total)
        sn = np.bincount(cidx, weights=arr_n, minlength=n_chunks_total)
        sd = np.bincount(cidx, weights=diff, minlength=n_chunks_total)
        full_d = float(sd.sum() / cnt.sum())
        bs_d = sd[idx].sum(axis=1) / cnt[idx].sum(axis=1)
        lo, hi = np.percentile(bs_d, [2.5, 97.5])
        out[key] = {
            "mix8_mean": float(sm.sum() / cnt.sum()),
            "nvfp4_mean": float(sn.sum() / cnt.sum()),
            "diff_mean": full_d,
            "diff_se": float(bs_d.std(ddof=1)),
            "diff_ci95": [float(lo), float(hi)],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-domain teacher-forced KLD and PPL suite.")
    parser.add_argument("--basalt-dir", type=Path, default=Path("~/Projects/basalt").expanduser())
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--datasets-dir", type=Path, default=Path("/tmp/bench_datasets"))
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
    parser.add_argument(
        "--nvfp4-model",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-NVFP4-HCFP8.basalt").expanduser(),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "kld_ppl_summary.json",
    )
    parser.add_argument("--chunk-tokens", type=int, default=1024)
    parser.add_argument("--ppl-t", type=int, default=16)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--exp-flags", type=str, default="q8_tile_min=256")
    args = parser.parse_args()

    engine_bin = args.basalt_dir / "bin" / "basalt"
    print("Loading Basalt tokenizer from", args.q8_model, flush=True)
    tok = _load_tokenizer(args.q8_model, args.basalt_dir)
    corpus = build_four_domain_corpus(
        tok, args.datasets_dir, args.repo_dir, args.basalt_dir, chunk_tokens=args.chunk_tokens
    )
    domain_counts: dict[str, int] = {}
    for c in corpus:
        d = str(c["domain"])
        domain_counts[d] = domain_counts.get(d, 0) + 1
    print(f"Built corpus: {len(corpus)} chunks x {args.chunk_tokens} tok -> {domain_counts}", flush=True)

    max_ctx = args.chunk_tokens + 512
    models = [
        ("q8", args.q8_model),
        ("mix8", args.mix8_model),
        ("nvfp4", args.nvfp4_model),
    ]

    with tempfile.TemporaryDirectory(prefix="basalt-kld-") as tmp:
        tmp_path = Path(tmp)
        scored_files: dict[str, list[Path]] = {}
        for label, mpath in models:
            if not mpath.is_file():
                raise FileNotFoundError(f"Model pack missing: {mpath}")
            print(f"Scoring {label}: {mpath.name}", flush=True)
            scored_files[label] = score_model_chunks(
                engine_bin=engine_bin,
                model_path=mpath,
                corpus=corpus,
                out_dir=tmp_path / label,
                max_context=max_ctx,
                ppl_t=args.ppl_t,
                exp_flags=args.exp_flags,
            )

        pairs: dict[str, dict[str, object]] = {}
        summaries: dict[str, object] = {}
        for label in ("mix8", "nvfp4"):
            pair = compute_pair_rows(corpus, scored_files["q8"], scored_files[label])
            pairs[label] = pair
            all_mask = np.ones(len(pair["kld"]), dtype=bool)
            per_dom = {}
            for dom in sorted(domain_counts):
                dmask = pair["domain"] == dom
                per_dom[dom] = _bootstrap_summary(pair, dmask, len(corpus), args.boot, seed=0)
            summaries[label] = {
                "model_size_gib": models[1 if label == "mix8" else 2][1].stat().st_size / (1 << 30),
                "missing_ref_ids_frac": pair["missing_ref_ids_frac"],
                "missing_ref_mass_mean": pair["missing_ref_mass_mean"],
                "overall": _bootstrap_summary(pair, all_mask, len(corpus), args.boot, seed=0),
                "by_domain": per_dom,
            }

        paired_vs = _paired_comparison(pairs["mix8"], pairs["nvfp4"], len(corpus), args.boot, seed=0)

    out_payload = {
        "benchmark": "basalt_teacher_forced_kld_ppl",
        "reference": {
            "name": "Q8_0-HCFP8",
            "model_path": args.q8_model.name,
            "model_size_gib": args.q8_model.stat().st_size / (1 << 30),
        },
        "config": {
            "chunk_tokens": args.chunk_tokens,
            "total_chunks": len(corpus),
            "domain_chunks": domain_counts,
            "kv_cache": "int8",
            "score_top": 256,
            "ppl_t": args.ppl_t,
            "exp_flags": args.exp_flags,
            "bootstrap_resamples": args.boot,
            "bootstrap_seed": 0,
        },
        "models": summaries,
        "paired_nvfp4_vs_mix8": paired_vs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
