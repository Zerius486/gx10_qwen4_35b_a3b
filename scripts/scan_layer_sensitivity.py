"""Scan 40-layer NVFP4->Q8_0 KLD sensitivity via in-place tail rewrites and verify MIX8-Opt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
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
from bench_kv_sweep import _paired_kld_diff

HEADER_STRUCT = struct.Struct("<8sIIQ40s")
ENTRY_STRUCT = struct.Struct("<64sQQ32s16s")
SECTION_ALIGN = 2 << 20
COPY_CHUNK = 64 << 20


def _copy_range(src_f, src_off: int, dst_f, total_bytes: int) -> None:
    """Stream exact byte range in 64 MiB chunks."""
    src_f.seek(src_off)
    left = total_bytes
    while left > 0:
        buf = src_f.read(min(COPY_CHUNK, left))
        if not buf:
            raise IOError(f"Short read while copying {total_bytes} bytes")
        dst_f.write(buf)
        left -= len(buf)


def rewrite_experts_tail_inplace(
    scan_path: Path,
    src_q8_path: Path,
    nvfp4_cache_path: Path,
    q8_layers: set[int],
    current_q8_layers: set[int] | None,
    n_layers: int,
    n_exp: int,
    q8_exp_bytes: int,
    fp4_exp_bytes: int,
    basalt_dir: Path | None = None,
) -> set[int]:
    """Update only the trailing changed suffix [first_diff..n_layers-1] of the last `experts` section."""
    tools_dir = str((basalt_dir or Path("~/Projects/basalt").expanduser()) / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from model_file import ModelFile

    q8_mf = ModelFile(str(src_q8_path))
    src_q8_exp_off, _ = q8_mf.section("experts")

    q8_layer_bytes = n_exp * q8_exp_bytes
    fp4_layer_bytes = n_exp * fp4_exp_bytes

    if current_q8_layers is None:
        first_diff = 0
    else:
        first_diff = n_layers
        for l in range(n_layers):
            if (l in q8_layers) != (l in current_q8_layers):
                first_diff = l
                break

    prefix_bytes = sum(q8_layer_bytes if l in q8_layers else fp4_layer_bytes for l in range(first_diff))
    layout_rows: list[tuple[int, int, int, int, int]] = []
    off = 0
    for l in range(n_layers):
        if l in q8_layers:
            layout_rows.append((l, 8, 8, off, q8_exp_bytes))
            off += q8_layer_bytes
        else:
            layout_rows.append((l, 40, 40, off, fp4_exp_bytes))
            off += fp4_layer_bytes
    new_exp_total = off

    head = f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_exp}, total {new_exp_total})\n"
    new_layout = (head + "".join(f"{l} {gt} {dt} {o} {b}\n" for l, gt, dt, o, b in layout_rows)).encode("utf-8")
    new_layout_sha = hashlib.sha256(new_layout).digest()

    with scan_path.open("r+b") as f:
        hdr = f.read(HEADER_STRUCT.size)
        magic, ver, n_entries, _total_sz, hdr_pad = HEADER_STRUCT.unpack(hdr)
        if magic != b"BASALTMF" or ver != 2:
            raise ValueError(f"Unsupported ModelFile header: {magic!r} v{ver}")

        entries: list[tuple[str, int, int, bytes, bytes]] = []
        max_off = -1
        exp_idx = -1
        lay_idx = -1
        for i in range(n_entries):
            f.seek(HEADER_STRUCT.size + i * ENTRY_STRUCT.size)
            raw_name, sec_off, sec_sz, sec_sha, sec_pad = ENTRY_STRUCT.unpack(f.read(ENTRY_STRUCT.size))
            name = raw_name.split(b"\0", 1)[0].decode("utf-8")
            entries.append((name, sec_off, sec_sz, sec_sha, sec_pad))
            if sec_off > max_off:
                max_off = sec_off
            if name == "experts":
                exp_idx = i
            elif name == "experts.layout":
                lay_idx = i

        if exp_idx < 0 or lay_idx < 0:
            raise KeyError("Missing experts or experts.layout section")
        exp_sec_off = entries[exp_idx][1]
        if exp_sec_off != max_off:
            raise RuntimeError(f"experts must be the last section (off={exp_sec_off} != max={max_off})")
        lay_sec_off, lay_old_sz = entries[lay_idx][1], entries[lay_idx][2]
        if len(new_layout) >= SECTION_ALIGN:
            raise ValueError(f"experts.layout exceeds 2 MiB: {len(new_layout)}")

        # Stream changed layers [first_diff..n_layers-1]
        if first_diff < n_layers:
            f.seek(exp_sec_off + prefix_bytes)
            with src_q8_path.open("rb") as fq, nvfp4_cache_path.open("rb") as fp:
                for l in range(first_diff, n_layers):
                    if l in q8_layers:
                        _copy_range(fq, src_q8_exp_off + l * q8_layer_bytes, f, q8_layer_bytes)
                    else:
                        _copy_range(fp, l * fp4_layer_bytes, f, fp4_layer_bytes)

        new_end = exp_sec_off + new_exp_total
        f.truncate(new_end)

        # Rewrite experts.layout section bytes
        f.seek(lay_sec_off)
        f.write(new_layout)
        if lay_old_sz > len(new_layout):
            f.write(b"\0" * (lay_old_sz - len(new_layout)))

        # Update HEADER (file_bytes), experts entry (size), and experts.layout entry (size + sha256)
        f.seek(0)
        f.write(HEADER_STRUCT.pack(magic, ver, n_entries, new_end, hdr_pad))

        f.seek(HEADER_STRUCT.size + lay_idx * ENTRY_STRUCT.size)
        f.write(ENTRY_STRUCT.pack(b"experts.layout".ljust(64, b"\0"), lay_sec_off, len(new_layout), new_layout_sha, entries[lay_idx][4]))

        f.seek(HEADER_STRUCT.size + exp_idx * ENTRY_STRUCT.size)
        # Note: Basalt C++ ModelFile::open never checks experts sha256; set sha256 field cleanly as zeroed/placeholder during scan
        f.write(ENTRY_STRUCT.pack(b"experts".ljust(64, b"\0"), exp_sec_off, new_exp_total, entries[exp_idx][3], entries[exp_idx][4]))

        f.flush()
        os.fsync(f.fileno())

    return set(q8_layers)


def _select_balanced_subset(corpus: list[dict[str, object]], per_domain: int = 2) -> list[dict[str, object]]:
    """Select exact per_domain chunks from each domain for fast 40-layer ablation scan."""
    counts: dict[str, int] = {}
    out: list[dict[str, object]] = []
    for item in corpus:
        dom = str(item["domain"])
        if counts.get(dom, 0) < per_domain:
            out.append(item)
            counts[dom] = counts.get(dom, 0) + 1
    return out


def _read_pack_dims(model_path: Path, basalt_dir: Path) -> tuple[int, int, int, int]:
    """Read n_layers, n_exp, q8_exp_bytes, fp4_exp_bytes from ModelFile meta."""
    tools_dir = str(basalt_dir / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from model_file import ModelFile

    mf = ModelFile(str(model_path))
    meta = json.loads(mf.read("meta"))
    kv = meta.get("gguf_kv") or {}
    arch = str(kv.get("general.architecture", "qwen4exp"))
    h = int(kv.get(f"{arch}.embedding_length", kv.get("qwen4exp.embedding_length", 2048)))
    ff = int(kv.get(f"{arch}.expert_feed_forward_length", kv.get("qwen4exp.expert_feed_forward_length", 512)))
    n_layers = int(kv.get(f"{arch}.block_count", kv.get("qwen4exp.block_count", 40)))
    n_exp = int(kv.get(f"{arch}.expert_count", kv.get("qwen4exp.expert_count", 256)))
    q8_exp = (2 * ff * (h // 32) * 34) + (h * (ff // 32) * 34)
    fp4_exp = 2 * ff * (h // 64) * 36 + h * (ff // 64) * 36 + 16
    return n_layers, n_exp, q8_exp, fp4_exp


def main() -> None:
    parser = argparse.ArgumentParser(description="40-layer KLD sensitivity scan and MIX8-Opt verification.")
    parser.add_argument("--basalt-dir", type=Path, default=Path("~/Projects/basalt").expanduser())
    parser.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--datasets-dir", type=Path, default=Path("/tmp/bench_datasets"))
    parser.add_argument(
        "--q8-model",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt").expanduser(),
    )
    parser.add_argument(
        "--scan-model",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/.scan_experts_last_tmp.basalt").expanduser(),
    )
    parser.add_argument(
        "--nvfp4-cache",
        type=Path,
        default=Path("~/models/qwen4_35b_a3b/.nvfp4_all40_cache.bin").expanduser(),
    )
    parser.add_argument("--stage", choices=("scan", "verify", "both"), default="both")
    parser.add_argument("--scan-per-domain", type=int, default=2)
    parser.add_argument("--chunk-tokens", type=int, default=1024)
    parser.add_argument("--ppl-t", type=int, default=16)
    parser.add_argument("--boot", type=int, default=2000)
    parser.add_argument("--exp-flags", type=str, default="q8_tile_min=256")
    parser.add_argument(
        "--scan-out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "layer_sensitivity_40l.json",
    )
    parser.add_argument(
        "--verify-out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "mix8_opt_kld_comparison.json",
    )
    args = parser.parse_args()

    engine_bin = args.basalt_dir / "bin" / "basalt"
    n_layers, n_exp, q8_exp, fp4_exp = _read_pack_dims(args.q8_model, args.basalt_dir)
    print(f"Dims: n_layers={n_layers}, n_exp={n_exp}, q8={q8_exp}B, fp4={fp4_exp}B", flush=True)

    tok = _load_tokenizer(args.q8_model, args.basalt_dir)
    full_corpus = build_four_domain_corpus(
        tok, args.datasets_dir, args.repo_dir, args.basalt_dir, chunk_tokens=args.chunk_tokens
    )
    scan_corpus = _select_balanced_subset(full_corpus, per_domain=args.scan_per_domain)
    cur_q8: set[int] | None = None  # Always align scan_model cleanly on first rewrite

    if args.stage in ("scan", "both"):
        existing_layers: dict[int, dict[str, object]] = {}
        if args.scan_out.is_file():
            prev = json.loads(args.scan_out.read_text(encoding="utf-8"))
            for row in prev.get("layers", []):
                existing_layers[int(row["layer"])] = row
            print(f"Resuming scan with {len(existing_layers)}/{n_layers} completed layers", flush=True)

        with tempfile.TemporaryDirectory(prefix="basalt-lscan-") as tmp:
            tmp_path = Path(tmp)
            max_ctx = args.chunk_tokens + 512

            print("Scoring Q8_0 reference on 8 balanced chunks...", flush=True)
            ref_files = score_model_chunks(
                engine_bin=engine_bin,
                model_path=args.q8_model,
                corpus=scan_corpus,
                out_dir=tmp_path / "ref_q8",
                max_context=max_ctx,
                ppl_t=args.ppl_t,
                exp_flags=args.exp_flags,
                kv_cache="int8",
            )

            print("Scoring all-NVFP4 baseline on scan pack (0 bytes rewritten)...", flush=True)
            cur_q8 = rewrite_experts_tail_inplace(
                args.scan_model, args.q8_model, args.nvfp4_cache, set(), cur_q8, n_layers, n_exp, q8_exp, fp4_exp, args.basalt_dir
            )
            base_files = score_model_chunks(
                engine_bin=engine_bin,
                model_path=args.scan_model,
                corpus=scan_corpus,
                out_dir=tmp_path / "base_nvfp4",
                max_context=max_ctx,
                ppl_t=args.ppl_t,
                exp_flags=args.exp_flags,
                kv_cache="int8",
            )
            base_pair = compute_pair_rows(scan_corpus, ref_files, base_files)
            base_nvfp4_kld = float(base_pair["kld"].mean())
            base_ppl_ref = float(np.exp(base_pair["nll_ref"].mean()))
            base_ppl_nvfp4 = float(np.exp(base_pair["nll_test"].mean()))
            print(f"All-NVFP4 8-chunk baseline KLD = {base_nvfp4_kld:.6f} (PPL {base_ppl_nvfp4:.5f})", flush=True)

            # Sanity test MIX8-32 tail-rewrite load
            if len(existing_layers) == 0:
                mix8_naive = set(range(4)) | set(range(n_layers - 4, n_layers))
                cur_q8 = rewrite_experts_tail_inplace(
                    args.scan_model, args.q8_model, args.nvfp4_cache, mix8_naive, None, n_layers, n_exp, q8_exp, fp4_exp, args.basalt_dir
                )
                m_files = score_model_chunks(
                    engine_bin=engine_bin,
                    model_path=args.scan_model,
                    corpus=scan_corpus,
                    out_dir=tmp_path / "sanity_mix8",
                    max_context=max_ctx,
                    ppl_t=args.ppl_t,
                    exp_flags=args.exp_flags,
                    kv_cache="int8",
                )
                m_pair = compute_pair_rows(scan_corpus, ref_files, m_files)
                print(f"Tail-rewrite sanity MIX8-32 8-chunk KLD = {float(m_pair['kld'].mean()):.6f}", flush=True)
                # Reset back to all-NVFP4 cleanly
                cur_q8 = rewrite_experts_tail_inplace(
                    args.scan_model, args.q8_model, args.nvfp4_cache, set(), cur_q8, n_layers, n_exp, q8_exp, fp4_exp, args.basalt_dir
                )
            else:
                cur_q8 = None  # Force full clean alignment on resume

            scan_domains = sorted({str(c["domain"]) for c in scan_corpus})
            base_dom_kld = {
                dom: float(base_pair["kld"][base_pair["domain"] == dom].mean())
                for dom in scan_domains
            }

            t_scan0 = time.time()
            # Iterate from layer 39 down to 0 so layers 0..l-1 stay untouched
            for l in range(n_layers - 1, -1, -1):
                if l in existing_layers:
                    continue
                t_l = time.time()
                cur_q8 = rewrite_experts_tail_inplace(
                    args.scan_model, args.q8_model, args.nvfp4_cache, {l}, cur_q8, n_layers, n_exp, q8_exp, fp4_exp, args.basalt_dir
                )
                l_files = score_model_chunks(
                    engine_bin=engine_bin,
                    model_path=args.scan_model,
                    corpus=scan_corpus,
                    out_dir=tmp_path / f"add_l{l:02d}",
                    max_context=max_ctx,
                    ppl_t=args.ppl_t,
                    exp_flags=args.exp_flags,
                    kv_cache="int8",
                )
                pair = compute_pair_rows(scan_corpus, ref_files, l_files)
                for p in l_files:
                    p.unlink(missing_ok=True)

                kld_mean = float(pair["kld"].mean())
                kld_gain = base_nvfp4_kld - kld_mean
                top1_mean = float(pair["top1"].mean())
                ppl_test = float(np.exp(pair["nll_test"].mean()))
                by_dom = {}
                for dom in scan_domains:
                    dm = pair["domain"] == dom
                    dk = float(pair["kld"][dm].mean())
                    by_dom[dom] = {
                        "kld": dk,
                        "kld_gain": base_dom_kld[dom] - dk,
                        "top1": float(pair["top1"][dm].mean()),
                    }
                row = {
                    "layer": l,
                    "kld": kld_mean,
                    "kld_gain": kld_gain,
                    "ppl_test": ppl_test,
                    "delta_ppl_vs_nvfp4": ppl_test - base_ppl_nvfp4,
                    "delta_ppl_vs_q8": ppl_test - base_ppl_ref,
                    "top1_agree": top1_mean,
                    "elapsed_s": round(time.time() - t_l, 2),
                    "by_domain": by_dom,
                }
                existing_layers[l] = row
                sorted_rows = sorted(existing_layers.values(), key=lambda r: float(r["kld_gain"]), reverse=True)
                args.scan_out.parent.mkdir(parents=True, exist_ok=True)
                args.scan_out.write_text(
                    json.dumps(
                        {
                            "benchmark": "basalt_40_layer_kld_sensitivity",
                            "mode": "nvfp4_plus_single_q8_layer",
                            "scan_chunks": len(scan_corpus),
                            "scan_tokens": len(scan_corpus) * args.chunk_tokens,
                            "base_nvfp4_kld": base_nvfp4_kld,
                            "base_nvfp4_ppl": base_ppl_nvfp4,
                            "ref_q8_ppl": base_ppl_ref,
                            "layers_by_index": [existing_layers[k] for k in sorted(existing_layers)],
                            "layers": sorted_rows,
                            "top8_q8_layers": [int(r["layer"]) for r in sorted_rows[:8]],
                            "top12_q8_layers": [int(r["layer"]) for r in sorted_rows[:12]],
                            "top4_q8_layers": [int(r["layer"]) for r in sorted_rows[:4]],
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                print(
                    f"  +Layer {l:2d} Q8_0: KLD={kld_mean:.6f}, gain={kld_gain:+.6f}, "
                    f"Top1={top1_mean*100:.2f}% ({time.time() - t_l:.1f}s, elapsed {time.time() - t_scan0:.0f}s)",
                    flush=True,
                )

    scan_data = json.loads(args.scan_out.read_text(encoding="utf-8"))
    ranked_layers = [int(r["layer"]) for r in scan_data["layers"]]

    if args.stage in ("verify", "both"):
        top8 = set(ranked_layers[:8])
        top12 = set(ranked_layers[:12])
        top4 = set(ranked_layers[:4])
        naive8 = set(range(4)) | set(range(n_layers - 4, n_layers))

        doms = sorted({str(c["domain"]) for c in full_corpus})
        max_ctx = args.chunk_tokens + 512

        with tempfile.TemporaryDirectory(prefix="basalt-lverify-") as tmp:
            tmp_path = Path(tmp)
            scored: dict[str, list[Path]] = {}

            print("Full 40-chunk verify [all_q8]...", flush=True)
            scored["all_q8"] = score_model_chunks(
                engine_bin=engine_bin,
                model_path=args.q8_model,
                corpus=full_corpus,
                out_dir=tmp_path / "all_q8",
                max_context=max_ctx,
                ppl_t=args.ppl_t,
                exp_flags=args.exp_flags,
                kv_cache="int8",
            )

            configs: list[tuple[str, set[int], float]] = [
                ("all_nvfp4", set(), 42.30),
                ("mix8_32", naive8, 45.30),
                ("mix8_opt", top8, 45.30),
                ("mix12_opt", top12, 46.80),
                ("mix4_opt", top4, 43.80),
            ]
            cur_v: set[int] | None = None
            for name, qset, _sz in configs:
                print(f"Full 40-chunk verify [{name}] Q8={sorted(qset)}...", flush=True)
                cur_v = rewrite_experts_tail_inplace(
                    args.scan_model, args.q8_model, args.nvfp4_cache, qset, cur_v, n_layers, n_exp, q8_exp, fp4_exp, args.basalt_dir
                )
                scored[name] = score_model_chunks(
                    engine_bin=engine_bin,
                    model_path=args.scan_model,
                    corpus=full_corpus,
                    out_dir=tmp_path / name,
                    max_context=max_ctx,
                    ppl_t=args.ppl_t,
                    exp_flags=args.exp_flags,
                    kv_cache="int8",
                )

            pairs: dict[str, dict[str, object]] = {}
            summaries: dict[str, object] = {}
            ref_files = scored["all_q8"]
            for name, qset, sz_gib in configs:
                pair = compute_pair_rows(full_corpus, ref_files, scored[name])
                pairs[name] = pair
                all_mask = np.ones(len(pair["kld"]), dtype=bool)
                per_dom = {
                    dom: _bootstrap_summary(pair, pair["domain"] == dom, len(full_corpus), args.boot, seed=0)
                    for dom in doms
                }
                summaries[name] = {
                    "q8_layers": sorted(qset),
                    "approx_model_size_gib": sz_gib,
                    "missing_ref_ids_frac": pair["missing_ref_ids_frac"],
                    "missing_ref_mass_mean": pair["missing_ref_mass_mean"],
                    "overall": _bootstrap_summary(pair, all_mask, len(full_corpus), args.boot, seed=0),
                    "by_domain": per_dom,
                }

            paired_vs_naive: dict[str, object] = {}
            for name in summaries:
                if name == "mix8_32":
                    continue
                paired_vs_naive[f"{name}_minus_mix8_32"] = _paired_kld_diff(
                    pairs["mix8_32"], pairs[name], len(full_corpus), args.boot, seed=0
                )

        args.verify_out.parent.mkdir(parents=True, exist_ok=True)
        args.verify_out.write_text(
            json.dumps(
                {
                    "benchmark": "mix8_opt_full_40chunk_verification",
                    "top8_q8_layers": sorted(top8),
                    "top12_q8_layers": sorted(top12),
                    "top4_q8_layers": sorted(top4),
                    "naive8_q8_layers": sorted(naive8),
                    "configs": summaries,
                    "paired_vs_mix8_32": paired_vs_naive,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {args.verify_out}", flush=True)


if __name__ == "__main__":
    main()
