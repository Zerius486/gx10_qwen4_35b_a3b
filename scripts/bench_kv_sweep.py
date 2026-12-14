"""Sweep Basalt KV cache formats (int8, k8v5, k8v4, nvfp4) for 4-domain KLD and PPL."""

from __future__ import annotations

import argparse
import json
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
    _load_tokenizer,
    build_four_domain_corpus,
    compute_pair_rows,
    score_model_chunks,
)


def _paired_kld_diff(
    pair_base: dict[str, object],
    pair_cand: dict[str, object],
    n_chunks_total: int,
    boot: int,
    seed: int = 0,
) -> dict[str, object]:
    """Paired chunk-clustered bootstrap for cand - base KLD, Top-1, and dNLL."""
    cidx = pair_base["chunk_idx"]
    cnt = np.bincount(cidx, minlength=n_chunks_total).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_chunks_total, size=(boot, n_chunks_total))

    out: dict[str, object] = {}
    for key, arr_b, arr_c in (
        ("kld_diff", pair_base["kld"], pair_cand["kld"]),
        ("top1_diff", pair_base["top1"], pair_cand["top1"]),
        (
            "dnll_diff",
            pair_base["nll_test"] - pair_base["nll_ref"],
            pair_cand["nll_test"] - pair_cand["nll_ref"],
        ),
    ):
        diff = arr_c - arr_b
        sb = np.bincount(cidx, weights=arr_b, minlength=n_chunks_total)
        sc = np.bincount(cidx, weights=arr_c, minlength=n_chunks_total)
        sd = np.bincount(cidx, weights=diff, minlength=n_chunks_total)
        full_d = float(sd.sum() / cnt.sum())
        bs_d = sd[idx].sum(axis=1) / cnt[idx].sum(axis=1)
        lo, hi = np.percentile(bs_d, [2.5, 97.5])
        out[key] = {
            "base_mean": float(sb.sum() / cnt.sum()),
            "cand_mean": float(sc.sum() / cnt.sum()),
            "diff_mean": full_d,
            "diff_se": float(bs_d.std(ddof=1)),
            "diff_ci95": [float(lo), float(hi)],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark KV formats on MIX8-32 vs Q8_0 reference.")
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
    parser.add_argument("--kv-formats", nargs="+", default=["int8", "k8v5", "k8v4", "nvfp4"])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "kv_sweep_kld.json",
    )
    parser.add_argument("--chunk-tokens", type=int, default=1024)
    parser.add_argument("--ppl-t", type=int, default=16)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--exp-flags", type=str, default="q8_tile_min=256")
    args = parser.parse_args()

    engine_bin = args.basalt_dir / "bin" / "basalt"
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

    with tempfile.TemporaryDirectory(prefix="basalt-kv-kld-") as tmp:
        tmp_path = Path(tmp)
        scored_ref = score_model_chunks(
            engine_bin=engine_bin,
            model_path=args.q8_model,
            corpus=corpus,
            out_dir=tmp_path / "q8_int8",
            max_context=max_ctx,
            ppl_t=args.ppl_t,
            exp_flags=args.exp_flags,
            kv_cache="int8",
        )

        scored_mix8: dict[str, list[Path]] = {}
        timings: dict[str, float] = {}
        for kv in args.kv_formats:
            t0 = time.time()
            print(f"Scoring MIX8-32 --kv {kv}...", flush=True)
            scored_mix8[kv] = score_model_chunks(
                engine_bin=engine_bin,
                model_path=args.mix8_model,
                corpus=corpus,
                out_dir=tmp_path / f"mix8_{kv}",
                max_context=max_ctx,
                ppl_t=args.ppl_t,
                exp_flags=args.exp_flags,
                kv_cache=kv,
            )
            timings[kv] = round(time.time() - t0, 2)

        vs_q8_int8: dict[str, object] = {}
        vs_mix8_int8: dict[str, object] = {}
        paired_vs_int8: dict[str, object] = {}
        pairs_q8: dict[str, dict[str, object]] = {}

        for kv in args.kv_formats:
            pair = compute_pair_rows(corpus, scored_ref, scored_mix8[kv])
            pairs_q8[kv] = pair
            all_mask = np.ones(len(pair["kld"]), dtype=bool)
            per_dom = {
                dom: _bootstrap_summary(pair, pair["domain"] == dom, len(corpus), args.boot, seed=0)
                for dom in sorted(domain_counts)
            }
            vs_q8_int8[kv] = {
                "score_seconds": timings[kv],
                "missing_ref_ids_frac": pair["missing_ref_ids_frac"],
                "missing_ref_mass_mean": pair["missing_ref_mass_mean"],
                "overall": _bootstrap_summary(pair, all_mask, len(corpus), args.boot, seed=0),
                "by_domain": per_dom,
            }

        if "int8" in scored_mix8:
            base_files = scored_mix8["int8"]
            base_pair = pairs_q8["int8"]
            for kv in args.kv_formats:
                if kv == "int8":
                    continue
                inc_pair = compute_pair_rows(corpus, base_files, scored_mix8[kv])
                all_mask = np.ones(len(inc_pair["kld"]), dtype=bool)
                per_dom = {
                    dom: _bootstrap_summary(inc_pair, inc_pair["domain"] == dom, len(corpus), args.boot, seed=0)
                    for dom in sorted(domain_counts)
                }
                vs_mix8_int8[kv] = {
                    "overall": _bootstrap_summary(inc_pair, all_mask, len(corpus), args.boot, seed=0),
                    "by_domain": per_dom,
                }
                paired_vs_int8[f"{kv}_minus_int8"] = _paired_kld_diff(
                    base_pair, pairs_q8[kv], len(corpus), args.boot, seed=0
                )

    payload = {
        "benchmark": "basalt_kv_format_kld_sweep",
        "reference_q8": args.q8_model.name,
        "target_model": args.mix8_model.name,
        "config": {
            "chunk_tokens": args.chunk_tokens,
            "total_chunks": len(corpus),
            "domain_chunks": domain_counts,
            "score_top": 256,
            "ppl_t": args.ppl_t,
            "exp_flags": args.exp_flags,
            "bootstrap_resamples": args.boot,
        },
        "vs_q8_int8": vs_q8_int8,
        "pure_kv_drift_vs_mix8_int8": vs_mix8_int8,
        "paired_vs_int8": paired_vs_int8,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
