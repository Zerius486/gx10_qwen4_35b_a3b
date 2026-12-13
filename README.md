English | [简体中文](README_zh.md)

# `gx10_qwen4_35b_a3b` — Pareto-Optimal Qwen4-35B-A3B (256K + Resident Vision) on NVIDIA GB10 / DGX Spark / GX10

Production deployment, SM121 CUDA engine optimizations, and reproducible benchmarks for running **Qwen4-35B-A3B** at full **256K (`262144`) context** on **NVIDIA GB10** systems (ASUS Ascent GX10 / NVIDIA DGX Spark: `sm_121`, ARM64, 48 SMs, 128 GB UMA / ~121 GiB usable, 273 GB/s bandwidth, CUDA 13.0).

Built around a custom **MIT-licensed fork of Basalt v0.7.3** ([`Zerius486/basalt_gx10`](https://github.com/Zerius486/basalt_gx10)) with:
- **`MIX8-32` mixed-precision MoE** default (`Q8_0` on sensitive boundary layers `0–3` and `36–39`, GPU-verified repacked `NVFP4` on middle layers `4–35`, `HCFP8 --one-copy` attention/linear projections) plus instant fallback to full **`Q8_0-HCFP8`** (`MODEL_PROFILE=q8`)
- Integrated **`DFlash2`** speculative decoding + **`int8` KV Cache** (`8 × 256K` concurrent slots, KV ceiling `2,097,152` tokens)
- **24 GiB RAM multi-session conversation prefix cache** + 4K checkpoints + zero-copy `mmap` expert tables
- **Resident GPU Vision & Video (`--vision 0 --media-cache` + `/dev/shm` IPC + FFmpeg 6 NVDEC)** with custom SM121 ViT kernels (`~2.6 GiB` UMA overhead, leaving **`65.1 GiB`** free RAM)

---

## 1. Production Baseline Overview

| Component | Configuration | Measured Result |
| :--- | :--- | :--- |
| **Inference Engine** | [`Zerius486/basalt_gx10`](https://github.com/Zerius486/basalt_gx10) (`v1.2.1`, MIT, forked from Basalt v0.7.3) | Pure C++ runtime + SM121 CUDA kernels ([patches/](patches/)) |
| **Default Model (`mix8`)** | `Qwen4-35B-A3B-MIX8-32-HCFP8.basalt` + `DFlash2` + `vision/mmproj` | `pp16384 = 6506 t/s`, `pp32768 = 5205 t/s`, `tg conv/struct/prose = 113 / 231 / 93 tok/s` |
| **Backup Model (`q8`)** | `Qwen4-35B-A3B-Q8_0-HCFP8.basalt` (`MODEL_PROFILE=q8`) | `pp16384 = 5680 t/s`, `tg conv/struct/prose = 106 / 194 / 84 tok/s` |
| **28-Task Effort Suite** | `high` / `low` with tuned sampling + `guard6` + single-pass `think_close` | **`high`: 28/28 (100.0%)** at `149.8 / 201.3 tok/s` (think/answer); **`low`: 27/28 (96.9%)** at `149.6 / 199.9 tok/s` |
| **Resident Multimodal** | `--vision 0 --media-cache`, `BASALT_VISION_TMPDIR=/dev/shm`, FFmpeg 6 NVDEC | `1080p` cold: **`356.7 ms`** (`-21.6%`); warm repeat (RAM cache): **`4.1–4.5 ms`** (`84x`) |
| **Full Residency Footprint** | `256K` ctx (`8` slots) + `24 GiB` conv cache + resident GPU vision | Used **`59,382 MiB`** / Available **`65,161 MiB`** (0 swap growth) |

---

## 2. Custom Engine & Converter Patches

All GB10 / SM121 modifications are maintained both as an independent MIT fork ([`Zerius486/basalt_gx10`](https://github.com/Zerius486/basalt_gx10)) and as clean standalone patches in [patches/](patches/) (see [patches/README.md](patches/README.md)):

1. **`Q8_0-HCFP8` Model Converter ([`01_model_converter_q8_0_hcfp8.patch`](patches/01_model_converter_q8_0_hcfp8.patch))**
   - Adds `ExpertsQ8_0` and `--splice ... --experts-q8-0` in `tools/convert/{checkpoint,convert}.py` and relaxes `ExpertsMxfp8` checks to ingest official `Qwen4-35B-A3B-FP8`/`BF16` checkpoints with `HCFP8 --one-copy` and spliced `DFlash2` weights.
2. **SM121 MoE Kernels & Dynamic Speculative Window ([`02_engine_sm121_q8_0_and_dyn_cum.patch`](patches/02_engine_sm121_q8_0_and_dyn_cum.patch))**
   - **`prefill_q8_moe` v2**: `half_v2_128` path, fused SwiGLU-to-`Q8_0` (`dst_q8`), and BF16 down-projection (`dst_bf16`) feeding `HcCombine`.
   - **Dual-Regime `Q8_0` Decode**: `native_gu_multi_kernel<8, false, 256>` / `native_down_sub8_kernel` at low token counts, switching to SM121 tiled `IMMA.16832` (`expert_tile_q8.cuh`) above `q8_tile_min` (`256` in production).
   - **KV-Load-Aware `cum_scale` (`cum_dyn=1`)**: linearly scales acceptance threshold from `0.70` to `1.00` as `pos * slots_running` crosses `[24576, 49152]`.
3. **Single-Pass Thinking Switching & Mixed-Layer Prefill ([`03_engine_phase_cum_and_mixed_fp4_prefill.patch`](patches/03_engine_phase_cum_and_mixed_fp4_prefill.patch))**
   - Fixes missing `think_close` docstring handling in `serve/service.py` and tracks per-slot `SamplerParams::think_phase` in C++, removing dual-pass soft-stop restarts and recovering `+8.7%` to `+16.7%` answer decode speed.
   - Adds lossless phase-aware `cum_scale` (`cum_phase=1`: `1.05` in `<think>`, `0.75` after `</think>`).
   - Fixes `fp4_fused_layout` and `dm_floats` in `src/models/qwen4exp/prefill/layout.cpp` for `Q8_0 + NVFP4` hybrid packs (`MIX8-32` `pp16384`: `5306 -> 6506 t/s`, **+22.6%**).
4. **SM121 Vision Kernel Acceleration & Sidecar Media Cache ([`04_vision_sm121_perf_and_cache.patch`](patches/04_vision_sm121_perf_and_cache.patch))**
   - Rewrites `attention_k` in `src/vision/vision_kernels.cu` with `sQ`/`sK` SMEM aliasing (22.5 KB), `__launch_bounds__(128, 4)` (`REG:127`, `STACK:0`, 4 CTAs/SM), `cp.async` double-buffered `sK`/`sV` prefetch, `ldmatrix.x4`, and FP16-accumulate `P@V` (`n=4096`: `39.7 -> 65.7 TFLOP/s`, **+65.5%**).
   - Rewrites `qkv_epilogue_k` (16 warps/token, SMEM RoPE, zero integer division), vectorizes `bias_*` (`float4`), and fuses `wo`/`wdown` residual+bias with downstream `LayerNorm`.
   - Passes `--media-cache` to sidecar `Vision(...)` in `serve/server.py` and adds `BASALT_VISION_TMPDIR` (`/dev/shm` `tmpfs` IPC) in `serve/engine/vision.py`.
5. **Combined Full Patch ([`basalt_q8_0_sm121_full.patch`](patches/basalt_q8_0_sm121_full.patch))**: single-command unified diff against upstream Basalt v0.7.3.

---

## 3. Benchmarks & Pareto Comparison

All measurements below were collected on the same GB10 machine (`262144` max context) and stored in [results/](results/).

### 3.1 Engine Throughput & Memory Head-to-Head (`reasoning_effort=off` unless noted)

| Engine Configuration | `c=1 p=1024 (r=low)` tok/s / TTFT | `c=1 p=1024` tok/s / TTFT | `c=1 p=8192` tok/s / TTFT | `c=1 p=32768` tok/s / TTFT | `c=1 p=131072` tok/s / Cold TTFT | `c=4 p=1024` per-req / agg | `c=8 p=1024` per-req / agg | Peak RAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Basalt `Q8_0` + DFlash2 (`int8` KV)** | **93.98** / 0.066s | **75.80** / 0.108s | **78.30** / 0.056s | **76.61** / 2.064s | 65.05 / **16.215s** | **50.30 / 181.68** | 33.37 / 253.60 | 68,399–70,086 |
| Basalt `MXFP8` + DFlash2 (`int8` KV) | 73.43 / 0.222s | 71.26 / 0.070s | 78.24 / 0.056s | 77.05 / 0.236s | **70.64** / 18.137s | 43.85 / 149.43 | **37.74 / 292.96** | 67,561–69,107 |
| SGLang FP8 + MTP3 | 39.56 / 0.265s | 44.40 / 0.400s | 44.60 / 1.881s | 39.39 / 4.022s | 37.40 / 16.372s | 32.24 / 103.09 | 24.31 / 140.28 | 80,132–82,633 |
| SGLang FP8 + DFlash2 | 42.18 / 0.297s | 41.06 / 0.299s | 38.43 / 1.478s | 33.66 / 5.188s | 45.46 / 29.043s | 29.80 / 106.14 | 21.08 / 128.36 | 87,485–88,299 |
| vLLM FP8 + MTP3 | 38.30 / 0.296s | 36.75 / 0.324s | 37.66 / 0.879s | 36.99 / 2.308s | 40.08 / 16.385s | 27.74 / 75.13 | 17.56 / 111.24 | 89,577–89,690 |
| vLLM FP8 (Base) | 31.48 / 0.274s | 31.15 / 0.284s | 31.42 / 0.854s | 31.12 / 2.315s | — | 21.94 / 71.89 | 18.45 / 112.25 | 98,542–98,589 |

### 3.2 Pareto Frontier Plots

| Throughput vs Concurrency | TTFT vs Context Length | Reasoning Effort Quality vs Latency |
| :---: | :---: | :---: |
| ![Speed vs Concurrency](results/pareto_speed_concurrency.png) | ![TTFT vs Context](results/ttft_vs_context.png) | ![Effort Quality vs Latency](results/pareto_effort_quality_latency.png) |

### 3.3 4-Effort Tuning (`MIX8-32` vs `Q8_0-HCFP8`, [benchmarks/suite_effort.json](benchmarks/suite_effort.json))

Recommended client sampling presets (with server guardrails `--thinking-max-codeblocks 6 --thinking-loop-tokens 128 --force-call-on-reopen`):

| Profile | Use Case | `reasoning_effort` | `thinking_temperature` | `temperature` | `top_p` | `top_k` | `presence_penalty` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fast Direct** | JSON extraction / simple edits (use `Q8_0` for max `off` accuracy) | `off` | - | `0.2` | `0.8` | `20` | `0.0` |
| **Daily Balanced** | General coding & chat | `low` | `0.6` | `0.2` | `0.9` | `20` | `0.2` |
| **Coding Mainstay** | Complex engineering (`MIX8-32` scored 28/28) | `high` | `0.7` | `0.2` | `0.95` | `20` | `0.3` |
| **Deep Reasoning** | Multi-step math & formal logic | `xhigh` | `0.6` | `0.2` | `0.95` | `20` | `0.2` |

End-to-end scores and streaming think/answer decode speeds on the 28-task suite (`fast_json` + `hard_math` + `hard_code` + `hard_logic`):

| Effort | Weight Pack | Strict Score | J / M / C / L (%) | Mean Latency (p95) | Speed (think / ans tok/s) | Host RAM Used (`free -m`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`off`** | `Q8_0-HCFP8` | **92.71 (26/28)** | 100 / 100 / 87.5 / 83.3 | 7.92s (23.94s) | - / 156.2 | 73,514 MiB |
| **`off`** | `MIX8-32` | 85.42 (24/28) | 100 / 87.5 / 87.5 / 66.7 | **5.63s (16.05s)** | - / **178.0** | **60,900 MiB** |
| **`low`** | `Q8_0-HCFP8` | 92.71 (26/28) | 100 / 100 / 87.5 / 83.3 | 9.48s (28.73s) | 130.4 / 173.9 | 73,514 MiB |
| **`low`** | `MIX8-32` | **96.88 (27/28)** | 100 / 87.5 / 100 / 100 | **8.25s (31.25s)** | **149.6 / 199.9** | **60,900 MiB** |
| **`high`** | `Q8_0-HCFP8` | 95.83 (27/28) | 100 / 100 / 100 / 83.3 | 13.25s (44.62s) | 132.5 / 167.0 | 73,514 MiB |
| **`high`** | `MIX8-32` | **100.00 (28/28)** | **100 / 100 / 100 / 100** | **10.75s (38.87s)** | **149.8 / 201.3** | **60,900 MiB** |
| **`xhigh`** | `Q8_0-HCFP8` | **96.88 (27/28)** | 100 / 100 / 87.5 / 100 | 13.87s (48.74s) | 131.6 / 167.0 | 73,514 MiB |
| **`xhigh`** | `MIX8-32` | 92.71 (26/28) | 100 / 100 / 87.5 / 83.3 | **11.75s (41.10s)** | **155.1 / 192.3** | **60,900 MiB** |

### 3.4 SM121 Resident Vision Benchmarks ([results/vision_bench_summary.json](results/vision_bench_summary.json))

| Resolution / Scenario | Baseline | Optimized (`v1.2.0`) | Speedup / Notes |
| :--- | :---: | :---: | :--- |
| **`720p`** (`880` image tokens) | `140.7 ms` | **`125.6 ms`** | `-10.7%` |
| **`1080p`** (`2040` image tokens) | `455.1 ms` | **`356.7 ms`** | **`-21.6%`** (`mean_cos=0.999924` vs original GPU) |
| **`1440p`** (`3600` image tokens) | `985.8 ms` | **`792.5 ms`** | `-19.6%` |
| **`4K`** (`4080` image tokens) | `1195.1 ms` | **`1032.0 ms`** | `-13.6%` |
| **Repeat / Cross-Session Image (`--media-cache` + `/dev/shm`)** | `376.6 ms` | **`4.1–4.5 ms`** | **`84x`** speedup (`TTFT = 0.3s` with prefix cache) |

---

## 4. Quick Start on GB10 / DGX Spark / GX10

### 4.1 Build `basalt_gx10` (CUDA 13 + GCC 13 + SM121)

```bash
git clone https://github.com/Zerius486/basalt_gx10.git ~/Projects/basalt
cd ~/Projects/basalt
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc-13 \
  -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DBASALT_MODELS=qwen4exp \
  -DBUILD_TESTING=OFF
cmake --build build --target basalt basalt-bench basalt-vision --parallel
```

> Ubuntu 24.04 ARM64 ships GCC 11 by default, which lacks C++20 `_Float16`; specify `gcc-13` / `g++-13`. See [patches/README.md](patches/README.md) for applying patches directly onto upstream Basalt v0.7.3.

### 4.2 Convert Weights (`Q8_0-HCFP8` & `MIX8-32`)

```bash
# 1. Convert full Q8_0-HCFP8 pack with spliced DFlash2 & embedded vision/mmproj
python3 tools/convert/convert.py \
  --splice BASE_QWEN4.basalt \
  --experts-q8-0 0-39 \
  --checkpoint ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-FP8 \
  --out ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt

# 2. Repack layers 4-35 to GPU-verified NVFP4 for the default MIX8-32 pack
python3 scripts/build_mix8_pack.py \
  --src ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt \
  --out ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt
```

### 4.3 Run as a Resident User Service

```bash
git clone https://github.com/Zerius486/gx10_qwen4_35b_a3b.git ~/Projects/gx10_qwen4_35b_a3b

# Generate a local API key (never commit)
python3 -c 'import secrets; print("sk-basalt-" + secrets.token_urlsafe(24))' > ~/.basalt_api_key
chmod 600 ~/.basalt_api_key

# Install systemd user service
mkdir -p ~/.config/systemd/user ~/.config/systemd/user/basalt-qwen4.service.d
cp ~/Projects/gx10_qwen4_35b_a3b/systemd/basalt-qwen4.service ~/.config/systemd/user/

# Optional: allow Tailscale / LAN Host headers via local drop-in override
cat << 'EOF' > ~/.config/systemd/user/basalt-qwen4.service.d/override.conf
[Service]
Environment=ALLOWED_HOSTS=100.x.y.z,your-host.ts.net,your-host
EOF

loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now basalt-qwen4.service
```

Switch profiles anytime via environment variables in [scripts/serve.sh](scripts/serve.sh):
- `MODEL_PROFILE=mix8` (default) or `MODEL_PROFILE=q8`
- `VISION_MODE=0` (default resident GPU 0 sidecar + FFmpeg 6 video), `dynamic`, `cpu`, or `off`
- `MEDIA_CACHE=1`, `VISION_TMPDIR=/dev/shm`

### 4.4 Client SDK Usage (Text + Multimodal Image)

> If your workstation runs an HTTP proxy, add your LAN/Tailscale CIDR (`100.64.0.0/10,*.ts.net`) to `NO_PROXY` or pass `--noproxy "*"` to `curl`.

```python
import base64
from openai import OpenAI

client = OpenAI(
    base_url="http://<HOST_IP>:8000/v1",
    api_key="<key-from-~/.basalt_api_key>",
)

# Multimodal example (resident GPU vision)
with open("sample.png", "rb") as f:
    b64 = base64.b64encode(f.read()).decode("ascii")

resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-FP8",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Summarize the contents of this image."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ],
    }],
    reasoning_effort="low",
    extra_body={"thinking_temperature": 0.6, "presence_penalty": 0.2, "top_k": 20},
    temperature=0.2,
    top_p=0.9,
    max_tokens=1024,
)
print(resp.choices[0].message.content)
```

---

## 5. Reproducing Benchmarks

Install dependencies with `uv sync` (note: keep `.venv` separate between `aarch64` GB10 and `x86_64` workstations):

```bash
uv run python scripts/bench_speed.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B-FP8 \
  --tag basalt_mix8_dflash2 \
  --concurrency 1 \
  --prompt-tokens 1024 \
  --reasoning-effort low \
  --out results/custom_speed.json

uv run python scripts/bench_effort.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B-FP8 \
  --suite benchmarks/suite_effort.json \
  --reasoning-effort high

uv run python scripts/plot_pareto.py --results-dir results
```

---

## 6. Repository Layout

```text
.
├── benchmarks/          # 30-task quality suite + 28-task 4-effort reasoning suite
├── configs/             # Candidate sweep matrix
├── patches/             # Modular SM121/GB10 patches (01..04) + unified full patch
├── results/             # Raw benchmark JSON/TXT telemetry and Pareto PNG charts
├── scripts/             # serve.sh launcher, MIX8-32 repacker, speed/effort/quality/plot tools
├── systemd/             # User-level systemd unit template (%h portable paths)
├── LICENSE              # MIT License
├── README.md            # English documentation
└── README_zh.md         # Chinese documentation
```

---

## 7. License & Acknowledgments

- Released under the [MIT License](LICENSE).
- Engine optimizations build on **[Basalt](https://github.com/jesdga95/basalt)** v0.7.3 (MIT License, Copyright (c) 2026 Jesús Gulfo); see [`Zerius486/basalt_gx10`](https://github.com/Zerius486/basalt_gx10).
- Designed for **Qwen4-35B-A3B** with **DFlash2** speculative decoding on NVIDIA GB10 (`sm_121`).
