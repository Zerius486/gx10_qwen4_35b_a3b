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
| **Public Benchmarks (`MIX8-32` vs `Q8_0`)** | `HumanEval+` (164), `MATH-500` (500, `math-verify`), `256K` NIAH (25 cells) | `HumanEval+`: **`88.4%`** vs `89.6%` (Base `93.9%`, McNemar $p=0.75$); `MATH-500`: **`97.6%`** (`high` **`98.2%`**) vs `97.6%` ($p=1.00$); **`256K` NIAH**: **`25/25 (100%)`** |
| **Quantization KLD (`40,960` tokens)** | 4-domain teacher forcing vs `Q8_0-HCFP8` (`57.3 GiB`) | `MIX8-32` (`45.3 GiB`): $D_{\mathrm{KL}} = 0.0437$ (`Top-1 92.94%`, `-11.0%` drift vs full `NVFP4`) |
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

### 3.5 3-Point Quantization Fidelity & Speed Pareto (`Q8_0` -> `MIX8-32` -> `NVFP4`, [results/kld_ppl_summary.json](results/kld_ppl_summary.json))

To rigorously quantify `MIX8-32` accuracy retention beyond small custom suites, we ran teacher-forced token-distribution scoring (`score=0 score_top=256 ppl_t=16` via `bin/basalt --serve --drafter dflash2 --kv int8`) across **40 disjoint 1,024-token chunks (`40,960` tokens)** spanning **WikiText-2** (16 chunks), **Code** (`HumanEval+` + SM121 CUDA kernels, 8 chunks), **MATH-500** (8 chunks), and **Chinese/Mixed technical docs** (8 chunks), with `B = 2000` chunk-clustered bootstrap CIs, plus matching `basalt-bench` (`-p 16384,32768,65536 -t conv,struct,prose`) across all three packs:

| Pack | Size | 4-Domain PPL ($\Delta\mathrm{PPL}$) | Mean $D_{\mathrm{KL}}$ (95% CI) | $D_{\mathrm{KL}}$ p95 | Top-1 / Top-5 Agree | `pp16k / pp32k / pp64k` (t/s) | `conv / struct / prose` (Mean t/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0-HCFP8`** (Ref) | `57.29 GiB` | `3.5476` (ref) | `0` | `0` | `100% / 100%` | `5257 / 4336 / 5118` | `91 / 193 / 85` (`123.0`) |
| **`MIX8-32-HCFP8`** (Prod) | **`45.30 GiB`** | `3.5624` (`+0.0148`) | **`0.04369`** (`0.0370–0.0504`) | `0.1696` | **`92.94% / 99.71%`** | **`5909 / 4994 / 5724`** | **`110 / 230 / 90` (`143.3`, `+16.5%`)** |
| **`NVFP4-HCFP8`** (Full 4-bit) | `42.30 GiB` | `3.5699` (`+0.0223`) | `0.04910` (`0.0416–0.0566`) | `0.1948` | `92.68% / 99.64%` | `6038 / 4829 / 5892` | `110 / 242 / 90` (`147.3`, `+19.8%`) |

- **Per-domain $D_{\mathrm{KL}}$ (`MIX8-32` vs `NVFP4`)**: Code `0.01806` vs `0.02033` (Top-1 `97.87%`), ZH Docs `0.02634` vs `0.03242` (`92.01%`), MATH-500 `0.04509` vs `0.04988` (`94.98%`), WikiText-2 `0.06447` vs `0.07143` (`89.91%`).
- **Statistical paired test (`NVFP4 - MIX8-32`)**: $\Delta D_{\mathrm{KL}} = +0.00541 \pm 0.00071$ (95% CI `[+0.00404, +0.00678]`, $>7.5\sigma$), proving that keeping boundary layers `0–3` and `36–39` in `Q8_0` (`+3.0 GiB` over full `NVFP4`) cuts distribution drift by **11.0%** while retaining **`conv`/`prose` decode parity** (`110` / `90` tok/s) and **84%** of full `NVFP4`'s overall throughput gain.

![Quantization Pareto and 4-Domain KLD](results/pareto_quant_kld_speed.png)

### 3.6 Standard Public Benchmarks (`HumanEval+`, `MATH-500`, `256K` NIAH)

Evaluated end-to-end against `serve.sh` (`HOST=127.0.0.1 VISION_MODE=off c=6`), with `HumanEval+` (164 tasks) graded by official `evalplus` and `MATH-500` (500 tasks) graded symbolically with HuggingFace `math_verify + sympy`. Under `low` effort, both packs used identical deterministic greedy sampling (`temperature=0.0, thinking_temperature=0.0, seed=42`) after confirming `0` truncations; `MATH-500 (high)` used our tuned `high` preset (`thinking_temperature=0.7, temperature=0.2, top_p=0.95, top_k=20, presence_penalty=0.3, seed=42`):

| Benchmark | `Q8_0-HCFP8` (`low`) | `MIX8-32` (`low`) | `MIX8-32` (`high`) | Paired McNemar & Speed Telemetry (`MIX8` vs `Q8`) |
| :--- | :---: | :---: | :---: | :--- |
| **HumanEval (Base, 164)** | `93.29%` (`153/164`) | **`93.90%` (`154/164`)** | — | $p = 1.000$ (`150` both, `4` MIX8-only, `3` Q8-only) |
| **HumanEval+ (Plus, 164)** | **`89.63%` (`147/164`)** (`CI 84.0–93.4%`) | `88.41%` (`145/164`) (`CI 82.6–92.5%`) | — | $p = 0.754$ (`141` both, `4` vs `6`); Latency **`8.52s`** vs `10.73s` (`64.0` vs `46.2 tok/s`) |
| **MATH-500 (500 tasks)** | `97.60%` (`488/500`) (`CI 95.9–98.6%`) | `97.60%` (`488/500`) (`CI 95.9–98.6%`) | **`98.20%` (`491/500`)** (`CI 96.6–99.1%`) | `low` vs `low` $p = 1.000$ (`482` both, `6` vs `6`); Latency **`11.93s`** vs `15.33s` (`68.6` vs `50.5 tok/s`) |
| **MATH-500 Level 1–5 (%)** | `100 / 96.7 / 99.0 / 96.9 / 97.0` | `100 / 98.9 / 100 / 96.9 / 94.8` | `100 / 97.8 / 98.1 / 99.2 / 97.0` | `high` vs `low`: $p = 0.549$; Level 5 recovers `94.8% -> 97.0%` (`0` truncations across all 1,500 runs) |
| **256K Multi-Depth NIAH** | `256K` spot-check `4/5` (`~5,495 pp tok/s`)* | **`25/25 (100.0%)`** (`32K–256K × 5–95%`) | — | Cold `cached_tokens = 0` on all 30 cells; `256K` TTFT `56.8–64.4s` (`4,003–4,542 pp tok/s`) on `MIX8-32` |

*\*Honest note on the single `Q8_0` `256K / 75%` miss: inspecting the raw output shows the model accurately located the exact `"secret calibration code for reactor sector S-2AA1"` phrase inside 257,746 tokens, then flagged the synthetic passkey line as an out-of-context prompt injection and refused to emit it. All `25/25` cells on `MIX8-32` (`32,768` through `256,000` target tokens, actual uncached `prompt_tokens` up to `257,800`) answered accurately.*

| Public Benchmarks (`HumanEval+` & `MATH-500`) | 256K Multi-Depth NIAH Heatmap & Cold Prefill Scaling |
| :---: | :---: |
| ![Public Benchmarks Comparison](results/public_benchmarks_comparison.png) | ![256K NIAH Heatmap](results/niah_256k_heatmap.png) |

### 3.7 Explored & Not-Adopted Optimizations (Empirical Negative Results)

Before locking the production `MIX8-32 + int8 KV + DraftPolicy` configuration, three additional optimization hypotheses were benchmarked end-to-end on GB10 and deliberately rejected based on empirical evidence:

| Candidate Optimization | Result vs Production Baseline | Verdict & Root Cause | Telemetry / Data |
| :--- | :--- | :--- | :--- |
| **Lower-bit KV Formats (`k8v5`, `k8v4`, `nvfp4`)** | `k8v5`/`k8v4` pass `256K` NIAH (`5/5`), yet `pp64k` drops to `4166` / `4532 t/s` (`-28%` / `-22%` vs `int8`'s `5811`), `256K` TTFT rises `43.3s -> 57.1s / 56.0s`, decode drops `141.3 -> 137.7 / 137.0 t/s`. `nvfp4` KV adds `+13.9%` drift ($D_{\mathrm{KL}} = 0.049435$, `+0.00603 ± 0.00076`). | **Not adopted (`int8` stays default)**: `k8v5`/`k8v4` lack fused v3 `launch_warp` prompt kernels in `qsa_prompt_attn_body.inc` and fall back to slower kernels; `int8` takes only `2.58 GiB` per full `256K` slot at $D_{\mathrm{KL}} = 0.043404$. | [kv_sweep_summary.json](results/kv_sweep_summary.json), [kv_sweep_kld.json](results/kv_sweep_kld.json) |
| **`--route-tail-skip 5` under `--mmap-experts`** | `pp16k=5823`, `conv/struct/prose = 102/228/91` (`mean = 140.3 t/s` vs `141.3` baseline). | **Not adopted**: no-op under zero-copy `--mmap-experts` where tail skipping does not trigger PCIe tier avoidance. | [kv_sweep_summary.json](results/kv_sweep_summary.json) |
| **40-Layer KLD Sensitivity Reshuffling (`MIX8-Opt`)** | Single-layer `NVFP4 -> Q8_0` scan finds flat layer sensitivity (max single-layer gain `+0.002212`). At the same `45.30 GiB` (8 `Q8_0` layers), `MIX8-Opt` (`[1,4,10,14,15,19,21,24]`) scores $D_{\mathrm{KL}} = 0.043219$ vs boundary `MIX8-32` (`[0-3,36-39]`) $0.043404$ (paired diff `-0.000185 ± 0.000626`, 95% CI `[-0.00146, +0.00102]`), slightly worse on ZH docs. | **Not adopted (`MIX8-32` stays default)**: statistically tied at 8-layer budget. (Keeping 12 `Q8_0` layers `MIX12-Opt` at `46.80 GiB` cuts $D_{\mathrm{KL}}$ by `-9.2%` to `0.039430` via `build_mix8_pack.py --q8-layers`.) | [layer_sensitivity_40l.json](results/layer_sensitivity_40l.json), [mix8_opt_kld_comparison.json](results/mix8_opt_kld_comparison.json) |
| **Diffusion Draft Tree / UBTree (`DDT`) in `qwen4exp`** | On real `DFlash2` outputs (`candidate_tree`), solo MoE verify scales at `~1.8 ms/node` (`T=1: 16.22 ms`, `T=4: 25.57 ms`, `T=8: 32.17 ms`, `T=16: 41.81 ms`). Against Basalt's `DraftPolicy` Adaptive `Chain(1..8)` (`avg T = 3.7–4.4`), Fixed `Tree(8)` drops `-4.5%` (`conv_t06`) and `-7.1% ~ -11.9%` (`prose`), Fixed `Tree(16)` drops `-10% ~ -28%`, and calibrated Adaptive `Tree(1..8)` sits at `-2.8% ~ +3.9%` (oracle bound `0% ~ +4.4%` with `88%–95%` causal/single fallback). | **Not adopted**: `256`-expert top-8 MoE unique-expert expansion at `273 GB/s` makes tree verification too expensive per branch node relative to small dense models; near-zero net ceiling after tree overhead. | [ddt_latency_sweep.json](results/ddt_latency_sweep.json), [ddt_phase_a_summary.json](results/ddt_phase_a_summary.json), [ddt_adaptive_gate.json](results/ddt_adaptive_gate.json) |
| **`--kv fp16` Precision Expansion (10 QSA layers)** | Versus lossless `Q8_0 (fp16 KV)`, `MIX8-32` $D_{\mathrm{KL}}$ is `0.043585` (`fp16`) vs `0.043889` (`int8`), paired diff `+0.000304 ± 0.000468` (95% CI `[-0.00065, +0.00118]`, statistically tied). Meanwhile `basalt-bench` decode drops `-6.7%` (`144.3 -> 134.7 t/s`), `pp64k` drops `-14.6%` (`5728 -> 4891 t/s`), and `256K` decode drops `-7.9%` (`81.4 -> 75.0 t/s`). | **Not adopted (`int8` stays default)**: weight quantization already dominates end-to-end drift, so doubling KV bandwidth brings zero statistical fidelity gain while hurting speed across the board. | [kv_fp16_comparison.json](results/kv_fp16_comparison.json), [bench_kv_fp16.py](scripts/bench_kv_fp16.py) |
| **Entropy-Dynamic Sampling (`dynatemp + min_p`)** | On the 28-task `suite_effort` benchmark (`seed=42`), the production static preset scores `low 27/28 (96.9%, 9.04s)` and `high 28/28 (100.0%, 10.97s)`, outperforming `min_p=0.05` (`26/28` / `27/28`), `dynatemp 0.05..0.75 exp=1.0` (`26/28` / `26/28`), and `dynatemp 0.02..0.85 exp=1.5` (`24/28` on `low`). | **Not adopted (static presets kept)**: dynamic entropy scaling & `min_p` pruning degraded logic/code reliability on structured reasoning steps vs phase-split static temperatures (`thinking_temperature`). | [run_route2_sampler_bench.py](scripts/run_route2_sampler_bench.py) |

| KV Format & Long-Context Sweep | 40-Layer Sensitivity & Multi-Budget Pareto | DDT (UBTree) GB10 Feasibility |
| :---: | :---: | :---: |
| ![KV Sweep Comparison](results/kv_sweep_comparison.png) | ![40-Layer Sensitivity Scan](results/layer_sensitivity_40l.png) | ![DDT GB10 Feasibility](results/ddt_gb10_feasibility.png) |

---

## 4. Quick Start on GB10 / DGX Spark / GX10

### 4.0 One-Click Launcher (Linux / GB10)

For fast local or LAN startup on Linux (`ARM64 sm_121` / `x86_64 sm_120`) without remembering every engine flag, use [start_linux.sh](start_linux.sh):

```bash
./start_linux.sh                     # Foreground start (auto-detects >=96 GiB UMA 256K or <96 GiB 64K)
./start_linux.sh --daemon            # Background start via scripts/serve.sh + readiness wait
./start_linux.sh --profile q8        # Switch to Q8_0-HCFP8 (best for reasoning_effort=off)
./start_linux.sh --auto-build        # Clone & build Zerius486/basalt_gx10 if bin/basalt is absent
./start_linux.sh --dry-run           # Print resolved hardware profile and launch command only
```

It automatically detects `NVIDIA` GPU + host RAM (`262144 × 8` on GB10/DGX Spark, `65536 × 4` on smaller hosts), finds `bin/basalt` and `.basalt` weights, initializes `<basalt>/.venv` if missing, and generates `~/.basalt_api_key` on first launch.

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
- `KV_CACHE=int8` (default), `MORE_SAMPLERS=off` (default; set `on` for `min_p`/`dynatemp` tests)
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
├── results/             # Raw telemetry, KLD/EvalPlus/MATH-500/NIAH data, negative-result archives & PNGs
├── scripts/             # serve.sh, MIX8-32 repacker, KLD/PPL, HumanEval+, MATH-500, NIAH, KV/layer/DDT studies & plots
├── systemd/             # User-level systemd unit template (%h portable paths)
├── start_linux.sh       # Linux / GB10 one-click launcher (auto hardware sizing, venv/key init, --auto-build)
├── LICENSE              # MIT License
├── README.md            # English documentation
└── README_zh.md         # Chinese documentation
```

---

## 7. License & Acknowledgments

- Released under the [MIT License](LICENSE).
- Engine optimizations build on **[Basalt](https://github.com/jesdga95/basalt)** v0.7.3 (MIT License, Copyright (c) 2026 Jesús Gulfo); see [`Zerius486/basalt_gx10`](https://github.com/Zerius486/basalt_gx10).
- Designed for **Qwen4-35B-A3B** with **DFlash2** speculative decoding on NVIDIA GB10 (`sm_121`).
