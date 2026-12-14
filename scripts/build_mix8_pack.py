"""Build MIX8-32 (and optionally full NVFP4) Basalt expert packs from Q8_0-HCFP8."""

import argparse
import hashlib
import json
import os
import pathlib
import struct
import sys
import time

import numpy as np
import torch

DEFAULT_BASALT_DIR = os.path.expanduser("~/Projects/basalt")
DEFAULT_SRC = os.path.expanduser("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt")
DEFAULT_MIX = os.path.expanduser("~/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt")
SRC = DEFAULT_SRC
NVFP4_RAW = ""

H = 2048
FF = 512
N_LAYERS = 40
N_EXP = 256

Q8_GATE_BYTES = 0
Q8_UP_BYTES = 0
Q8_DOWN_BYTES = 0
Q8_EXP_BYTES = 0
FP4_EXP_BYTES = 0

C = None
Q35 = None
S = None
ModelFile = None
ModelWriter = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UE4M3_T = None
E2M1_T = None
STEPS_SORTED: list[int] = []
SIX = torch.tensor(6.0, device=DEVICE, dtype=torch.float32)
MAX_E4M3 = torch.tensor(448.0, device=DEVICE, dtype=torch.float32)
SCALE_DEN = torch.tensor(np.float32(6.0 * 448.0), device=DEVICE, dtype=torch.float32)


def _init_basalt_modules(basalt_dir: str) -> None:
    """Import Basalt converter helpers and quantization tables from --basalt-dir."""
    global C, Q35, S, ModelFile, ModelWriter, UE4M3_T, E2M1_T, STEPS_SORTED
    bdir = os.path.expanduser(basalt_dir)
    for sub in ("tools", "tools/convert"):
        p = os.path.join(bdir, sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    import checkpoint as _C
    import checkpoint_qwen35 as _Q35
    import model_sections as _S
    from model_file import ModelFile as _MF, ModelWriter as _MW

    C, Q35, S, ModelFile, ModelWriter = _C, _Q35, _S, _MF, _MW
    UE4M3_T = torch.tensor(Q35.UE4M3, device=DEVICE, dtype=torch.float32)
    E2M1_T = torch.tensor(Q35.E2M1, device=DEVICE, dtype=torch.float32)
    STEPS_SORTED = sorted(Q35.FP4Q_STEPS, key=abs)


def _configure_dims_from_meta(mf) -> dict[str, int]:
    """Read model dimensions from ModelFile metadata and compute per-expert byte strides."""
    global H, FF, N_LAYERS, N_EXP
    global Q8_GATE_BYTES, Q8_UP_BYTES, Q8_DOWN_BYTES, Q8_EXP_BYTES, FP4_EXP_BYTES
    meta = json.loads(mf.read("meta"))
    kv = meta.get("gguf_kv") or {}
    arch = str(kv.get("general.architecture", "qwen4exp"))
    H = int(kv.get(f"{arch}.embedding_length", kv.get("qwen4exp.embedding_length", 2048)))
    FF = int(kv.get(f"{arch}.expert_feed_forward_length", kv.get("qwen4exp.expert_feed_forward_length", 512)))
    N_LAYERS = int(kv.get(f"{arch}.block_count", kv.get("qwen4exp.block_count", 40)))
    N_EXP = int(kv.get(f"{arch}.expert_count", kv.get("qwen4exp.expert_count", 256)))

    Q8_GATE_BYTES = FF * (H // 32) * 34
    Q8_UP_BYTES = FF * (H // 32) * 34
    Q8_DOWN_BYTES = H * (FF // 32) * 34
    Q8_EXP_BYTES = Q8_GATE_BYTES + Q8_UP_BYTES + Q8_DOWN_BYTES
    FP4_EXP_BYTES = 2 * FF * (H // 64) * 36 + H * (FF // 64) * 36 + 16
    return {
        "H": H,
        "FF": FF,
        "N_LAYERS": N_LAYERS,
        "N_EXP": N_EXP,
        "Q8_EXP_BYTES": Q8_EXP_BYTES,
        "FP4_EXP_BYTES": FP4_EXP_BYTES,
    }


def q8_0_dequant_cpu_ref(raw_bytes: bytes, rows: int, cols: int) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(rows, cols // 32, 34)
    d = arr[..., :2].view(np.float16).reshape(rows, cols // 32, 1).astype(np.float32)
    qs = arr[..., 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(rows, cols)


def q8_0_dequant_gpu(raw_u8: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    # raw_u8: [B, rows * (cols//32) * 34] uint8 on GPU
    B = raw_u8.shape[0]
    nb = cols // 32
    b = raw_u8.view(B, rows, nb, 34)
    d = b[..., :2].contiguous().view(torch.float16).to(torch.float32).squeeze(-1).unsqueeze(-1)  # [B, rows, nb, 1]
    qs = b[..., 2:].to(torch.int8).to(torch.float32)  # [B, rows, nb, 32]
    return (qs * d).reshape(B, rows, cols)


@torch.no_grad()
def ue4m3_round_gpu(x: torch.Tensor) -> torch.Tensor:
    x = torch.minimum(x, MAX_E4M3)
    i = torch.clamp(torch.searchsorted(UE4M3_T, x), 1, 126)
    lo = UE4M3_T[i - 1]
    hi = UE4M3_T[i]
    up = (x - lo > hi - x) | ((x - lo == hi - x) & ((i % 2) == 0))
    return torch.where(up, i, i - 1).to(torch.uint8)


@torch.no_grad()
def e2m1_round_gpu(x: torch.Tensor) -> torch.Tensor:
    a = x.abs()
    c = (
        (a > 0.25).to(torch.uint8)
        + (a >= 0.75).to(torch.uint8)
        + (a > 1.25).to(torch.uint8)
        + (a >= 1.75).to(torch.uint8)
        + (a > 2.5).to(torch.uint8)
        + (a >= 3.5).to(torch.uint8)
        + (a > 5.0).to(torch.uint8)
    )
    return c | torch.where((x < 0) & (c > 0), torch.tensor(8, device=DEVICE, dtype=torch.uint8), torch.tensor(0, device=DEVICE, dtype=torch.uint8))


@torch.no_grad()
def fp4q_rows_and_pack_gpu(w_mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    w_mat: [B, rows, K] float32 on CUDA
    Returns: (packed uint8 [B, rows * (K//64) * 36], s2 float32 [B])
    """
    B, rows, K = w_mat.shape
    amax = w_mat.abs().amax(dim=(1, 2))  # [B] float32
    s2 = torch.where(amax > 0, amax / SCALE_DEN, torch.ones_like(amax))  # [B] float32
    gs = s2.view(B, 1, 1)  # [B, 1, 1]

    g = w_mat.view(B, rows, K // 16, 16)  # [B, rows, nb16, 16]
    c0 = ue4m3_round_gpu(g.abs().amax(dim=-1) / (SIX * gs)).to(torch.int32)  # [B, rows, nb16]

    best_err = None
    best_code = None
    for d in STEPS_SORTED:
        c = torch.clamp(c0 + d, 0, 126)
        sd = UE4M3_T[c] * gs  # [B, rows, nb16]
        inv = torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, 1.0), 0.0)
        q = e2m1_round_gpu(g * inv.unsqueeze(-1))
        e2 = (E2M1_T[q.to(torch.int64)] * sd.unsqueeze(-1) - g) ** 2
        err = e2.sum(dim=-1)
        if best_err is None:
            best_err = err
            best_code = c
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_code = torch.where(better, c, best_code)

    sd = UE4M3_T[best_code] * gs
    inv = torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, 1.0), 0.0)
    q = e2m1_round_gpu(g * inv.unsqueeze(-1)).view(B, rows, K)
    codes = (q[:, :, 0::2] | (q[:, :, 1::2] << 4)).to(torch.uint8)  # [B, rows, K//2]
    scales = best_code.to(torch.uint8)  # [B, rows, K//16]

    # Exact Basalt nvfp4_rows layout: blocks of 64 -> 4 scale bytes + 32 code bytes
    nb = K // 64
    c8 = codes.contiguous().view(B, rows, nb, 4, 2, 4)
    lo = c8[..., 0, :]
    hi = c8[..., 1, :]
    ev = (lo & 0x0F) | ((hi & 0x0F) << 4)
    od = (lo >> 4) | (hi & 0xF0)
    out = torch.empty((B, rows, nb, 36), device=DEVICE, dtype=torch.uint8)
    out[..., :4] = scales.view(B, rows, nb, 4)
    q_blk = out[..., 4:].view(B, rows, nb, 4, 4, 2)
    q_blk[..., 0] = ev
    q_blk[..., 1] = od
    return out.view(B, -1), s2


def run_self_test(mf: ModelFile) -> None:
    print("Running mandatory CPU-vs-GPU bitwise self-test on layer 0 expert 0...")
    exp_off, _ = mf.section("experts")
    with open(SRC, "rb") as f:
        f.seek(exp_off)
        blob = f.read(Q8_EXP_BYTES)

    g_raw = blob[:Q8_GATE_BYTES]
    u_raw = blob[Q8_GATE_BYTES:Q8_GATE_BYTES + Q8_UP_BYTES]
    d_raw = blob[Q8_GATE_BYTES + Q8_UP_BYTES:]

    # 1. Verify Q8_0 dequant matches CPU exactly
    g_cpu = q8_0_dequant_cpu_ref(g_raw, FF, H)
    d_cpu = q8_0_dequant_cpu_ref(d_raw, H, FF)
    g_gpu = q8_0_dequant_gpu(torch.from_numpy(np.frombuffer(g_raw, np.uint8).copy()).to(DEVICE).unsqueeze(0), FF, H)
    d_gpu = q8_0_dequant_gpu(torch.from_numpy(np.frombuffer(d_raw, np.uint8).copy()).to(DEVICE).unsqueeze(0), H, FF)
    assert float((torch.from_numpy(g_cpu).to(DEVICE) - g_gpu[0]).abs().max()) == 0.0
    assert float((torch.from_numpy(d_cpu).to(DEVICE) - d_gpu[0]).abs().max()) == 0.0

    # 2. Verify NVFP4 quant + nvfp4_rows matches Basalt checkpoint.nvfp4_quantize + nvfp4_rows
    for name, w_cpu, w_gpu in [("gate", g_cpu, g_gpu), ("down", d_cpu, d_gpu)]:
        codes_cpu, sc_cpu, s2_cpu = C.nvfp4_quantize(w_cpu)
        packed_cpu = C.nvfp4_rows(codes_cpu, sc_cpu)
        packed_gpu, s2_gpu = fp4q_rows_and_pack_gpu(w_gpu)
        packed_gpu_np = packed_gpu[0].cpu().numpy()
        s2_gpu_val = float(s2_gpu[0].cpu().item())
        assert abs(float(s2_cpu) - s2_gpu_val) <= 1e-7, f"s2 mismatch: {s2_cpu} vs {s2_gpu_val}"
        mismatches = int(np.sum(packed_cpu != packed_gpu_np))
        pct = 100.0 * (1.0 - mismatches / packed_cpu.size)
        print(f"  {name}: s2_cpu={float(s2_cpu):.8g}, s2_gpu={s2_gpu_val:.8g}, byte_exact={pct:.6f}% ({mismatches}/{packed_cpu.size} diff)")
        assert pct > 99.99, f"Unexpected mismatch rate: {pct}%"
    print("Self-test PASSED.")


def quantize_all_layers(mf: ModelFile) -> None:
    t0 = time.time()
    exp_off, exp_size = mf.section("experts")
    assert exp_size == N_LAYERS * N_EXP * Q8_EXP_BYTES
    layer_bytes = N_EXP * Q8_EXP_BYTES
    batch = 64  # process 64 experts per GPU batch

    print(f"Quantizing {N_LAYERS} layers x {N_EXP} experts to {NVFP4_RAW}...")
    with open(SRC, "rb") as fin, open(NVFP4_RAW, "wb") as fout:
        for l in range(N_LAYERS):
            fin.seek(exp_off + l * layer_bytes)
            layer_buf = np.frombuffer(fin.read(layer_bytes), dtype=np.uint8).reshape(N_EXP, Q8_EXP_BYTES)
            for s in range(0, N_EXP, batch):
                e = min(N_EXP, s + batch)
                b = e - s
                raw_t = torch.from_numpy(layer_buf[s:e].copy()).to(DEVICE)
                g_w = q8_0_dequant_gpu(raw_t[:, :Q8_GATE_BYTES], FF, H)
                u_w = q8_0_dequant_gpu(raw_t[:, Q8_GATE_BYTES:Q8_GATE_BYTES + Q8_UP_BYTES], FF, H)
                d_w = q8_0_dequant_gpu(raw_t[:, Q8_GATE_BYTES + Q8_UP_BYTES:], H, FF)

                gp, gs = fp4q_rows_and_pack_gpu(g_w)
                up, us = fp4q_rows_and_pack_gpu(u_w)
                dp, ds = fp4q_rows_and_pack_gpu(d_w)

                tail = torch.zeros((b, 4), device=DEVICE, dtype=torch.float32)
                tail[:, 0] = gs
                tail[:, 1] = us
                tail[:, 2] = ds
                tail_u8 = tail.view(torch.uint8)
                blob_t = torch.cat([gp, up, dp, tail_u8], dim=1)
                assert blob_t.shape == (b, FP4_EXP_BYTES)
                fout.write(blob_t.cpu().numpy().tobytes())
            if (l + 1) % 10 == 0 or l == 0:
                print(f"  layer {l+1}/{N_LAYERS} done ({time.time() - t0:.1f}s)")
    assert os.path.getsize(NVFP4_RAW) == N_LAYERS * N_EXP * FP4_EXP_BYTES
    print(f"NVFP4 raw quantization completed in {time.time() - t0:.1f}s.")


def build_pack(mf: ModelFile, out_path: str, nvfp4_layers: set[int], label: str) -> None:
    t0 = time.time()
    part_path = out_path + ".partial"
    if os.path.exists(part_path):
        os.unlink(part_path)
    meta = json.loads(mf.read("meta"))
    src_exp_off, _ = mf.section("experts")

    layout_rows = []
    off = 0
    parts = []
    for l in range(N_LAYERS):
        if l in nvfp4_layers:
            sz = N_EXP * FP4_EXP_BYTES
            layout_rows.append((l, 40, 40, off, FP4_EXP_BYTES))
            parts.append((NVFP4_RAW, l * sz, sz))
            off += sz
        else:
            sz = N_EXP * Q8_EXP_BYTES
            layout_rows.append((l, 8, 8, off, Q8_EXP_BYTES))
            parts.append((SRC, src_exp_off + l * sz, sz))
            off += sz
    total_exp_bytes = off

    if len(nvfp4_layers) == N_LAYERS:
        layout_bytes = S.nvfp4_layout_text(N_EXP, total_exp_bytes, layout_rows)
        meta.setdefault("checkpoint", {})["experts"] = {
            "format": "nvfp4", "source": "q8_0_repacked",
            "repack": "all layers 0-39 repacked from Q8_0 to NVFP4 (type 40)",
        }
    else:
        head = f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {N_EXP}, total {total_exp_bytes})\n"
        layout_bytes = (head + "".join(f"{l} {gt} {dt} {o} {b}\n" for l, gt, dt, o, b in layout_rows)).encode("utf-8")
        meta.setdefault("checkpoint", {})["experts"] = {
            "format": "q8_0 + nvfp4", "source": "q8_0_repacked",
            "repack": label,
        }
    meta["name"] = label

    w = ModelWriter(part_path)
    try:
        for sec in mf.names():
            if sec == "meta":
                continue
            elif sec == "experts":
                w.add_parts("experts", parts, 16)
            elif sec == "experts.layout":
                w.add_bytes("experts.layout", layout_bytes)
            else:
                soff, ssz = mf.section(sec)
                w.add_file(sec, SRC, soff, ssz)
                assert w.entries[-1][3] == mf.sections[sec][2], f"SHA-256 mismatch on {sec}"
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
    except BaseException:
        w.f.close()
        if os.path.exists(part_path):
            os.unlink(part_path)
        raise
    os.replace(part_path, out_path)
    print(f"Built {out_path} ({os.path.getsize(out_path)/(1<<30):.3f} GiB) in {time.time() - t0:.1f}s")


def build_scan_base_pack(mf: ModelFile, out_path: str) -> None:
    """Write a temporary all-NVFP4 pack with `experts` placed LAST for fast in-place tail rewrites."""
    t0 = time.time()
    part_path = out_path + ".partial"
    if os.path.exists(part_path):
        os.unlink(part_path)
    meta = json.loads(mf.read("meta"))
    fp4_layer_bytes = N_EXP * FP4_EXP_BYTES
    expected_fp4 = N_LAYERS * fp4_layer_bytes
    assert os.path.getsize(NVFP4_RAW) == expected_fp4

    layout_rows = [(l, 40, 40, l * fp4_layer_bytes, FP4_EXP_BYTES) for l in range(N_LAYERS)]
    layout_bytes = S.nvfp4_layout_text(N_EXP, expected_fp4, layout_rows)

    meta.setdefault("checkpoint", {})["experts"] = {
        "format": "nvfp4", "source": "q8_0_repacked",
        "repack": "scan base pack (all NVFP4, experts section last)",
    }
    meta["name"] = "Qwen4-35B-A3B-SCAN-BASE-TMP"

    w = ModelWriter(part_path)
    try:
        for sec in mf.names():
            if sec in ("meta", "experts"):
                continue
            elif sec == "experts.layout":
                w.add_bytes("experts.layout", layout_bytes)
            else:
                soff, ssz = mf.section(sec)
                w.add_file(sec, SRC, soff, ssz)
                assert w.entries[-1][3] == mf.sections[sec][2], f"SHA-256 mismatch on {sec}"
        w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        # Place `experts` very last so tail-rewrites never move fixed sections
        w.add_file("experts", NVFP4_RAW, 0, expected_fp4)
        w.close()
    except BaseException:
        w.f.close()
        if os.path.exists(part_path):
            os.unlink(part_path)
        raise
    os.replace(part_path, out_path)
    print(f"Built scan base pack {out_path} ({os.path.getsize(out_path)/(1<<30):.3f} GiB) in {time.time() - t0:.1f}s")


def _parse_q8_layers(raw: str, n_layers: int) -> set[int]:
    """Parse comma-separated or hyphen-ranged layer indices for Q8_0 retention."""
    if not raw.strip():
        return set(range(4)) | set(range(n_layers - 4, n_layers))
    layers: set[int] = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid layer range: {tok}")
            layers.update(range(lo, hi + 1))
        else:
            layers.add(int(tok))
    bad = [x for x in layers if x < 0 or x >= n_layers]
    if bad:
        raise ValueError(f"Layer indices out of range [0, {n_layers - 1}]: {bad}")
    return layers


def main() -> None:
    global SRC, NVFP4_RAW
    parser = argparse.ArgumentParser(description="Repack Q8_0-HCFP8 MoE layers into MIX8-32 / MIX8-Opt / NVFP4 packs.")
    parser.add_argument("--basalt-dir", default=DEFAULT_BASALT_DIR, help="Path to Basalt source checkout")
    parser.add_argument("--src", default=DEFAULT_SRC, help="Source Q8_0-HCFP8 .basalt path")
    parser.add_argument("--out", default=DEFAULT_MIX, help="Output MIX8 .basalt path (empty string skips building)")
    parser.add_argument("--q8-layers", default="", help="Comma-separated layer indices/ranges to keep in Q8_0 (default: 0-3,36-39)")
    parser.add_argument("--nvfp4-cache", default="", help="Optional persistent path to store/reuse raw all-NVFP4 expert blob")
    parser.add_argument("--scan-base-out", default="", help="Optional path for temporary all-NVFP4 pack with experts placed last")
    parser.add_argument("--full-nvfp4-out", default="", help="Optional full-NVFP4 output .basalt path")
    parser.add_argument("--check-dims", action="store_true", help="Inspect ModelFile metadata dimensions and exit")
    args = parser.parse_args()

    _init_basalt_modules(args.basalt_dir)
    SRC = os.path.expanduser(args.src)
    mf = ModelFile(SRC)
    dims = _configure_dims_from_meta(mf)
    if args.check_dims:
        print(json.dumps(dims, indent=2))
        return

    q8_layers = _parse_q8_layers(args.q8_layers, N_LAYERS)
    out_mix = os.path.expanduser(args.out) if args.out else ""
    scan_out = os.path.expanduser(args.scan_base_out) if args.scan_base_out else ""
    anchor = out_mix or scan_out or os.path.expanduser(args.full_nvfp4_out)
    out_dir = os.path.dirname(os.path.abspath(anchor))
    os.makedirs(out_dir, exist_ok=True)

    keep_nvfp4_cache = bool(args.nvfp4_cache)
    NVFP4_RAW = os.path.expanduser(args.nvfp4_cache) if keep_nvfp4_cache else os.path.join(out_dir, ".nvfp4_experts_tmp.bin")
    expected_fp4 = N_LAYERS * N_EXP * FP4_EXP_BYTES

    try:
        if os.path.isfile(NVFP4_RAW) and os.path.getsize(NVFP4_RAW) == expected_fp4:
            print(f"Reusing cached raw NVFP4 expert blob: {NVFP4_RAW} ({expected_fp4/(1<<30):.3f} GiB)")
        else:
            run_self_test(mf)
            quantize_all_layers(mf)
        if scan_out:
            build_scan_base_pack(mf, scan_out)
        if args.full_nvfp4_out:
            build_pack(mf, os.path.expanduser(args.full_nvfp4_out), set(range(N_LAYERS)), "Qwen4-35B-A3B-NVFP4-HCFP8")
        if out_mix:
            mix_nvfp4 = set(range(N_LAYERS)) - q8_layers
            q8_str = ",".join(str(x) for x in sorted(q8_layers))
            n_q8 = len(q8_layers)
            n_fp4 = N_LAYERS - n_q8
            build_pack(
                mf,
                out_mix,
                mix_nvfp4,
                f"Qwen4-35B-A3B-MIX{n_q8}-{n_fp4}-HCFP8 (Q8_0:[{q8_str}]; {n_fp4} NVFP4)",
            )
    finally:
        if not keep_nvfp4_cache and os.path.exists(NVFP4_RAW):
            os.unlink(NVFP4_RAW)
    print("All done!")


if __name__ == "__main__":
    main()
