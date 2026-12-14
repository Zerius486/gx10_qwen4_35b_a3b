[English](README.md) | 简体中文

# `gx10_qwen4_35b_a3b` — NVIDIA GB10 / DGX Spark / GX10 上 Qwen4-35B-A3B 256K 与常驻多模态推理优化

在 **NVIDIA GB10**（ASUS Ascent GX10 / NVIDIA DGX Spark：`sm_121`、ARM64、48 SM、128 GB UMA / ~121 GiB 可用、273 GB/s 带宽、CUDA 13.0）上部署与深度调优 **Qwen4-35B-A3B** 256K 长上下文推理的工程仓。围绕“**单路极限低延迟 + 多路高吞吐 + 零内存抖动 + 不掉质量**”的帕累托最优目标，采用 **魔改 Basalt v0.7.3（[`Zerius486/basalt_gx10`](https://github.com/Zerius486/basalt_gx10) `v1.2.1`，MIT）+ `MIX8-32-HCFP8` 默认权重（保留 `Q8_0-HCFP8` 一键切换）+ 集成 `DFlash2` + `int8` KV Cache + 常驻 GPU 视觉侧车（`--vision 0 --media-cache`）**作为生产方案，并通过 `systemd` 用户级服务常驻对外提供 OpenAI 兼容 API。

---

## 1. 最终生产基线总览

- **推理引擎**：魔改 Basalt v0.7.3（独立 MIT 开源分支仓 [`Zerius486/basalt_gx10`](https://github.com/Zerius486/basalt_gx10)，标签 `v1.2.1`；完整模块化补丁归档于 [patches/](patches/)）
- **模型包（支持 `MODEL_PROFILE=mix8|q8` 一键切换）**：
  - 默认 **`MIX8-32`**（`~/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt`）：首尾敏感层（0–3、36–39 层）保留 `Q8_0`，中间 32 层（4–35 层）采用 GPU 校核重打包的 `NVFP4`，注意力/线性层为 `HCFP8 --one-copy`，内置 `DFlash2`；思考挡位速度与质量全面优于或持平 `Q8_0`，并额外节省约 **12.6 GiB** 系统内存。
  - 备用 **`Q8_0-HCFP8`**（`~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt`）：全 40 层 `Q8_0` 路由专家；需要极限 `reasoning_effort=off` 无思考直出精度时，可通过 `MODEL_PROFILE=q8` 切换。
- **运行时配置**（[scripts/serve.sh](scripts/serve.sh)）：
  - `--max-context 262144`（完整 256K 上下文）
  - `--kv int8`、`--drafter dflash2`、`--mmap-experts`、`--ple-io ram`、`--vram-reserve-mib 4096`
  - `--prefill 32768`、`--max-running 8`、`--exp q8_tile_min=256`（引擎默认开启 `cum_dyn=1` 与分阶段 `cum_phase=1`）
  - 思考守卫默认参数：`--thinking-max-codeblocks 6`、`--thinking-loop-tokens 128`、`--force-call-on-reopen`
  - **多模态常驻视觉（图像 + 视频）**：默认开启 `--vision 0 --media-cache` 搭配 `BASALT_VISION_TMPDIR=/dev/shm`（由 [scripts/serve.sh](scripts/serve.sh) `VISION_MODE=0`、`MEDIA_CACHE=1`、`VISION_TMPDIR=/dev/shm` 控制；可通过 `VISION_MODE=off` 关闭），加载嵌入的 `vision/mmproj`（902.8 MiB）与 FFmpeg 6 NVDEC，仅额外占用 **~2.6 GiB** UMA 内存（服务常驻总已用 **59,382 MiB** / 可用 **65,161 MiB**，保持完整 `8 × 262144` KV 池 `ceiling=2097152`）
  - 多会话与细粒度前缀缓存：`--conversation-cache-mib 24576`（24 GiB RAM 缓存池）、`--conversation-cache-slots 32`、`--conversation-cache-eviction value`、`--conversation-cache-min-free-mib 4096`、`--prompt-cache 16`、`--prompt-cache-every 4096`、`--checkpoint-pool-mib 6144`
- **实测核心指标**：
  - `basalt-bench` 离线微基准（[results/basalt_v1_1_bench_mix8.txt](results/basalt_v1_1_bench_mix8.txt) vs [results/basalt_v1_1_bench_q8.txt](results/basalt_v1_1_bench_q8.txt)）：
    - `MIX8-32`：`pp16384 = 6506 t/s`、`pp32768 = 5205 t/s`、`tg conv = 113 tok/s`（`59.3%` / `2.92`）、`tg struct = 231 tok/s`（`93.4%` / `6.91`）、`tg prose = 93 tok/s`（`49.1%` / `2.17`）；256K+24G 缓存常驻下系统已用内存 **60,900 MiB**（可用 **63,643 MiB**）。
    - `Q8_0-HCFP8`：`pp16384 = 5680 t/s`、`pp32768 = 4487 t/s`、`tg conv = 106 tok/s`、`tg struct = 194 tok/s`、`tg prose = 84 tok/s`；同配置已用内存 **73,514 MiB**（可用 51,029 MiB）。
  - 28 题四挡位思考难度套件（[benchmarks/suite_effort.json](benchmarks/suite_effort.json)，调优后采样预设 + `guard6` + 单通道 `think_close`）：
    - `MIX8-32`：`high` 达 **100.00% (28/28)**（`think/ans = 149.8 / 201.3 tok/s`，均值 `10.75s`）；`low` 达 **96.88% (27/28)**（`149.6 / 199.9 tok/s`，`8.25s`）。
    - `Q8_0-HCFP8`：`xhigh` 达 **96.88% (27/28)**、`off` 达 **92.71% (26/28)**（相比默认采样 `82.29` 提升 **+10.42 pp**）。
  - 四域 KLD 分布校验与标准公开基准（`MIX8-32` vs `Q8_0`）：
    - **4 域 `40,960` tokens Teacher-Forcing（2000× Bootstrap）**：`MIX8-32` 平均 $D_{\mathrm{KL}} = 0.04369$（`Top-1 = 92.94%`、`Top-5 = 99.71%`），较全 `NVFP4`（`0.04910`）显著减少 **11.0%** 漂移（$>7.5\sigma$）。
    - **HumanEval+ (164 题)**：`MIX8-32` Base **`93.90%`** (`154/164`) / Plus **`88.41%`** (`145/164`)，与 `Q8_0` (`93.29%` / `89.63%`) McNemar 检验无统计差异（$p = 1.000 / 0.754$），均耗降低 **20.6%**。
    - **MATH-500 (500 题，HuggingFace `math_verify + sympy`)**：`MIX8-32 (low)` **`97.60%` (`488/500`)**（`high` 达 **`98.20%` (`491/500`)**），与 `Q8_0 (low)` (`97.60%`) 严格持平（$p = 1.000$），平均延迟快 **22.2%**。
    - **256K 多深度 NIAH（全冷启动 `cached_tokens = 0`）**：`MIX8-32` 在 `32K / 64K / 128K / 192K / 256K` × `5%–95%` 共 25 格实现 **`25/25 (100.0%)`** 全召回。

---

## 2. 魔改推理引擎与模型补丁

针对 GB10（48 SM、UMA 273 GB/s、SM121 Tensor Core）的定向修改已拆分为模块化补丁存于 [patches/](patches/)，详见 [patches/README.md](patches/README.md)：

1. **模型转换补丁（[patches/01_model_converter_q8_0_hcfp8.patch](patches/01_model_converter_q8_0_hcfp8.patch)）**
   - 修改 `tools/convert/checkpoint.py` 与 `tools/convert/convert.py`：
   - 新增 `ExpertsQ8_0` 与 `--splice ... --experts-q8-0` 流程，并放宽 `ExpertsMxfp8` 输入检查以直接读取官方 `Qwen4-35B-A3B-FP8`（与 `BF16`）权重。
   - 生成路由专家 `Q8_0` + 注意力/线性层 `HCFP8`（`--one-copy`）且内置 `DFlash2` 草稿权重的单文件 `.basalt` 模型包。
2. **SM121 算子与动态投机窗口补丁（[patches/02_engine_sm121_q8_0_and_dyn_cum.patch](patches/02_engine_sm121_q8_0_and_dyn_cum.patch)）**
   - **`prefill_q8_moe` v2 预填充管线**（`include/basalt/prefill/moe_q8_0.hpp`、`src/prefill/moe_q8_0.cu`、`src/models/qwen4exp/prefill/expert_q8.cpp`、`combine.cpp`、`layout.cpp`）：提供 `half_v2_128` 路径、Gate+Up 融合 SwiGLU->Q8_0 量化输出（`dst_q8`）以及 Down 投影直出 BF16（`dst_bf16`）衔接 `HcCombine`，减少跨内核显存往返。
   - **双区间 Q8_0 解码路径**（`src/kernels/cuda/iq_kernels.cu`、`src/kernels/cuda/moe_tile.cu`、`src/kernels/cuda/expert_tile_q8.cuh`）：中小批量窗口走 `native_gu_multi_kernel<8, false, 256>` 与 `native_down_sub8_kernel<8, dep, 64>`；当分派 pair 数达到 `q8_tile_min`（默认 384，实测生产 `--exp q8_tile_min=256`）时切入 SM121 分块解码内核 `expert_tile_q8.cuh`。
   - **KV 负载感知动态 `cum_scale`**（`src/models/qwen4exp/serve/session.cpp`）：在 `Session::own_window` 中默认启用 `cum_dyn=1`（除非显式传入 `--exp cum_scale`），按 `ctx_load = pos * slots_running` 在 `[24576, 49152]` 区间将缩放系数由 `0.70` 线性放宽至 `1.00`，兼顾中短上下文投机激进性与 128K/8 路高负载稳定性。
   - **校验测试**：新增 `tests/kernels/moe_q8_tile_parity.cpp` 与扩展 `tests/kernels/moe_q8_0_test.cpp`。
3. **分阶段单通道投机与混合层 Prefill 补丁（[patches/03_engine_phase_cum_and_mixed_fp4_prefill.patch](patches/03_engine_phase_cum_and_mixed_fp4_prefill.patch)）**
   - **原生单通道 `think_close` 状态机**（`serve/service.py`、`serve/engine/process.py`、`include/basalt/kernels/sampler.hpp`、`src/program/serve/{state,request,request_prefill,batch_round,decode_loop}*`、`src/models/qwen4exp/serve/{solo,batch}.cpp`）：修复 `service.py` 中 `think_close` 注入被误留在 docstring 导致的二次软停重启开销，并在每个槽位独立追踪 `SamplerParams::think_phase`（消除多槽位 `Verifier::phase_` 串扰），使 `Q8_0` 回答段吞吐回升 `+8.7% ~ +16.7%`。
   - **无损分阶段 `cum_scale`**（`src/models/qwen4exp/serve/session.cpp`）：在 `cum_dyn=1` 基础上默认启用 `cum_phase=1`（`<think>` 内 `1.05` 收敛草稿窗口、`</think>` 后 `0.75` 拉宽结构化回答窗口）。
   - **混合层 `fp4_fused` Prefill 修复**（`src/models/qwen4exp/prefill/layout.cpp`）：放宽 `fp4_every_layer()` 与 `dm_floats()` 对 `Q8_0/MXFP8 + NVFP4` 混合层包的限制，使 `MIX8-32`（`0–3, 36–39` `Q8_0`，`4–35` `NVFP4`）的 `pp16384` 从 `5306 t/s` 跃升至 `6506 t/s`（**+22.6%**）。
4. **SM121 视觉注意力内核与侧车内存缓存补丁（[patches/04_vision_sm121_perf_and_cache.patch](patches/04_vision_sm121_perf_and_cache.patch)）**
   - **`attention_k` 与融合/向量化优化**（`src/vision/vision_kernels.cuh`、`vision_kernels.cu`、`encoder_cuda.cu`）：`sQ`/`sK` 共享内存复用 + `__launch_bounds__(128, 4)`（`REG:127/STACK:0`）达 4 CTA/SM 驻留度，引入 `cp.async` 双级异步预取、`ldmatrix.x4` 与 `P@V` FP16 累加 Tensor Core（`n=4096` 达 **65.7 TFLOP/s**，`+65.5%`）；重构无除法 `qkv_epilogue_k`、向量化 `float4` 逐元素核并融合 `wo`/`wdown` 残差加偏与下游 LayerNorm（`1080p` 编码由 `455.1 ms` 降至 `356.7 ms`）。
   - **侧车 `--media-cache` 与 `tmpfs` IPC**（`serve/server.py`、`serve/engine/vision.py`、`serve/config.py`、`serve/tests/test_vision_cache.py`）：修复侧车 `Vision` 实例漏传 `--media-cache`，支持 `BASALT_VISION_TMPDIR=/dev/shm`，多轮或跨会话重复图片 `media_ms` 由 `376.6 ms` 降至 **`4.1–4.5 ms`**。
5. **全量合并补丁（[patches/basalt_q8_0_sm121_full.patch](patches/basalt_q8_0_sm121_full.patch)）**
   - `basalt_gx10 v1.2.0` 全部修改文件的单一全量补丁，可直接一次性应用于上游 Basalt v0.7.3。

---

## 3. 实测性能与质量对比

以下数据全部提取自 [results/](results/) 原始基准 JSON（均为 256K / `262144` 上下文配置实测）。

### 3.1 OpenAI API 端到端速度与并发扩展（`reasoning_effort=off` 为主）

| 引擎配置 | `c=1 p=1024 (r=low)` 解码 / TTFT | `c=1 p=1024` 解码 / TTFT | `c=1 p=8192` 解码 / TTFT | `c=1 p=32768` 解码 / TTFT | `c=1 p=131072` 解码 / Cold TTFT | `c=4 p=1024` 解码 / 聚合 | `c=8 p=1024` 解码 / 聚合 | `c=8 p=8192` 解码 / 聚合 | 峰值内存 (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Basalt Q8_0 + DFlash2 (`int8` KV)** | **93.98** / 0.066s | **75.80** / 0.108s | **78.30** / 0.056s | **76.61** / 2.064s | 65.05 / **16.215s** | **50.30 / 181.68** | 33.37 / 253.60 | **32.10 / 221.20** | 68,399–70,086 |
| Basalt MXFP8 + DFlash2 (`int8` KV) | 73.43 / 0.222s | 71.26 / 0.070s | 78.24 / 0.056s | 77.05 / 0.236s | **70.64** / 18.137s | 43.85 / 149.43 | **37.74 / 292.96** | — | 67,561–69,107 |
| Basalt MXFP8 + DFlash2 (`fp16` KV) | — | — | — | — | 56.34 / 19.184s | — | — | — | 72,783 |
| SGLang FP8 + MTP3 | 39.56 / 0.265s | 44.40 / 0.400s | 44.60 / 1.881s | 39.39 / 4.022s | 37.40 / 16.372s | 32.24 / 103.09 | 24.31 / 140.28 | — | 80,132–82,633 |
| SGLang FP8 + DFlash2 | 42.18 / 0.297s | 41.06 / 0.299s | 38.43 / 1.478s | 33.66 / 5.188s | 45.46 / 29.043s | 29.80 / 106.14 | 21.08 / 128.36 | — | 87,485–88,299 |
| vLLM FP8 + MTP3 | 38.30 / 0.296s | 36.75 / 0.324s | 37.66 / 0.879s | 36.99 / 2.308s | 40.08 / 16.385s | 27.74 / 75.13 | 17.56 / 111.24 | — | 89,577–89,690 |
| vLLM FP8 (Base) | 31.48 / 0.274s | 31.15 / 0.284s | 31.42 / 0.854s | 31.12 / 2.315s | — | 21.94 / 71.89 | 18.45 / 112.25 | — | 98,542–98,589 |

### 3.2 30 题确定性质量评测（[benchmarks/suite_v1.json](benchmarks/suite_v1.json)）

| 引擎配置 | `reasoning_effort` | 总分 (`eval_score`) | 通过数 | 平均延迟 | 平均输出 Tokens | Math | Code | Tool JSON | NIAH (8K–128K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Basalt Q8_0 + DFlash2** | `low` | **87.50** | **26/30** | **2.68s** | 260.6 | 100.0% | 87.5% | 62.5% | 100.0% |
| Basalt Q8_0 + DFlash2 | `off` | 78.12 | 23/30 | 2.89s | 236.8 | 100.0% | 100.0% | 12.5% | 100.0% |
| Basalt Q8_0 + DFlash2 | `high` | 78.75 | 23/30 | 4.33s | 428.5 | 90.0% | 100.0% | 25.0% | 100.0% |
| Basalt MXFP8 + DFlash2 (`int8`) | `low` | 81.25 | 24/30 | 2.83s | 251.7 | 100.0% | 75.0% | 50.0% | 100.0% |
| Basalt MXFP8 + DFlash2 (`fp16`) | `low` | 81.88 | 24/30 | 2.88s | 251.7 | 90.0% | 100.0% | 37.5% | 100.0% |
| SGLang FP8 + MTP3 | `low` | 90.62 | 27/30 | 5.73s | 285.5 | 100.0% | 100.0% | 62.5% | 100.0% |
| SGLang FP8 + MTP3 | `off` | 75.62 | 22/30 | 5.45s | 237.9 | 90.0% | 100.0% | 12.5% | 100.0% |
| SGLang FP8 + MTP3 | `high` | 78.12 | 23/30 | 8.09s | 422.5 | 100.0% | 87.5% | 25.0% | 100.0% |
| vLLM FP8 + MTP3 | `high` | 81.25 | 24/30 | 9.34s | 439.6 | 100.0% | 87.5% | 37.5% | 100.0% |

### 3.3 帕累托前沿图表

| 并发与聚合吞吐前沿 | 上下文长度与 TTFT 曲线 | 推理强度 × 质量 × 延迟前沿 |
| :---: | :---: | :---: |
| ![Speed vs Concurrency](results/pareto_speed_concurrency.png) | ![TTFT vs Context](results/ttft_vs_context.png) | ![Effort Quality vs Latency](results/pareto_effort_quality_latency.png) |

### 3.4 分思考挡位调优（[benchmarks/suite_effort.json](benchmarks/suite_effort.json)，28 题 `seed=42, max_tokens=8192`）

针对不同 `reasoning_effort` 挡位建立高区分度评测集（6 题 `fast_json` + 8 题 `hard_math` + 8 题 `hard_code` + 6 题 `hard_logic`）及流式分阶段测速脚本（[scripts/bench_effort.py](scripts/bench_effort.py)），实测结论与推荐客户端预设如下（完整汇总见 [results/effort_tuning_summary.json](results/effort_tuning_summary.json)）：

#### 推荐客户端采样预设（搭配服务端守卫 `--thinking-max-codeblocks 6 --thinking-loop-tokens 128 --force-call-on-reopen`）

| 挡位 | 典型场景 | `reasoning_effort` | `thinking_temperature` | `temperature` | `top_p` | `top_k` | `presence_penalty` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **极速直出** | JSON 提取 / 简单改写（无思考建议用 `Q8_0` 极限精度） | `off` | - | `0.2` | `0.8` | `20` | `0.0` |
| **日常均衡** | 常规编程与推理对话（兼顾速度与准确率） | `low` | `0.6` | `0.2` | `0.9` | `20` | `0.2` |
| **代码主力** | 复杂工程实现（`MIX8-32` 实测 28/28 满分） | `high` | `0.7` | `0.2` | `0.95` | `20` | `0.3` |
| **深度攻坚** | 复杂多步逻辑推导与高难度数学 | `xhigh` | `0.6` | `0.2` | `0.95` | `20` | `0.2` |

#### `MIX8-32` vs `Q8_0-HCFP8` 端到端全四挡位对比（`basalt_gx10 v1.1.0`）

| 挡位 | 权重包 | 严格总分 | J / M / C / L | 平均延迟 (p95) | 速率 (思/答 tok/s) | 系统已用内存 (`free -m`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`off`** | `Q8_0-HCFP8` | **92.71 (26/28)** | 100 / 100 / 87.5 / 83.3 | 7.92s (23.94s) | - / 156.2 | 73,514 MiB |
| **`off`** | `MIX8-32` | 85.42 (24/28) | 100 / 87.5 / 87.5 / 66.7 | **5.63s (16.05s)** | - / **178.0** | **60,900 MiB** |
| **`low`** | `Q8_0-HCFP8` | 92.71 (26/28) | 100 / 100 / 87.5 / 83.3 | 9.48s (28.73s) | 130.4 / 173.9 | 73,514 MiB |
| **`low`** | `MIX8-32` | **96.88 (27/28)** | 100 / 87.5 / 100 / 100 | **8.25s (31.25s)** | **149.6 / 199.9** | **60,900 MiB** |
| **`high`** | `Q8_0-HCFP8` | 95.83 (27/28) | 100 / 100 / 100 / 83.3 | 13.25s (44.62s) | 132.5 / 167.0 | 73,514 MiB |
| **`high`** | `MIX8-32` | **100.00 (28/28)** | **100 / 100 / 100 / 100** | **10.75s (38.87s)** | **149.8 / 201.3** | **60,900 MiB** |
| **`xhigh`** | `Q8_0-HCFP8` | **96.88 (27/28)** | 100 / 100 / 87.5 / 100 | 13.87s (48.74s) | 131.6 / 167.0 | 73,514 MiB |
| **`xhigh`** | `MIX8-32` | 92.71 (26/28) | 100 / 100 / 87.5 / 83.3 | **11.75s (41.10s)** | **155.1 / 192.3** | **60,900 MiB** |

> 关键发现：`response_format=json_schema` grammar 约束在 `fast_json` 上将 `answer_tok_s` 从 `171.8` 降至 `137.5 tok/s`（`-20%`），而模型在无 grammar 下已达 `100%` 严格格式遵循，故常规 JSON 提取无需强制开启 grammar；思考守卫 `--thinking-max-codeblocks 4` 会误伤 `high/hcode_02`，改为 `6` 后既维持 `100%` 代码通过率又截断尾部冗余思考。

### 3.5 常驻多模态视觉编码与端到端缓存加速（`basalt_gx10 v1.2.0`）

针对 `Qwen4-35B-A3B` 27 层 ViT 视觉编码器（`bin/basalt-vision --gpu`）的实测优化对比（详见 [results/vision_bench_summary.json](results/vision_bench_summary.json)）：

| 分辨率 / 场景 | 优化前 | 优化后 (`v1.2.0`) | 加速比 / 说明 |
| :--- | :---: | :---: | :--- |
| **`720p`** (`880` image tokens) | `140.7 ms` | **`125.6 ms`** | `-10.7%` |
| **`1080p`** (`2040` image tokens) | `455.1 ms` | **`356.7 ms`** | **`-21.6%`**（vs 原版 GPU `mean_cos=0.999924`） |
| **`1440p`** (`3600` image tokens) | `985.8 ms` | **`792.5 ms`** | `-19.6%` |
| **`4K`** (缩放至 `4080` image tokens) | `1195.1 ms` | **`1032.0 ms`** | `-13.6%` |
| **同图复传 / 跨会话（RAM `--media-cache` + `/dev/shm`）** | `376.6 ms` | **`4.1–4.5 ms`** | **`84×`** 加速；同对话续问 `TTFT = 0.3s` |

### 3.6 三点量化保真度与速度帕累托（`Q8_0` → `MIX8-32` → `NVFP4`，[results/kld_ppl_summary.json](results/kld_ppl_summary.json)）

为了在统计学上定量证明 `MIX8-32` 的精度无损性，我们利用 Basalt `bin/basalt --serve`（`score=0 score_top=256 ppl_t=16 --drafter dflash2 --kv int8`）对 **WikiText-2**（16 块）、**代码**（`HumanEval+` + SM121 CUDA 内核，8 块）、**MATH-500**（8 块）与**中文技术文档**（8 块）共 **40 个互不重叠的 1,024-token 文本块（`40,960` tokens）**做全分布 Teacher-Forcing 评分与 2,000 次 Chunk Bootstrap，并在同配置下跑齐三套权重的 `basalt-bench`（`-p 16384,32768,65536 -t conv,struct,prose`）：

| 权重包 | 体积 | 4 域 PPL ($\Delta\mathrm{PPL}$) | Mean $D_{\mathrm{KL}}$ (95% CI) | $D_{\mathrm{KL}}$ p95 | Top-1 / Top-5 一致率 | `pp16k / pp32k / pp64k` (t/s) | `conv / struct / prose` (均值 t/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q8_0-HCFP8`**（基准） | `57.29 GiB` | `3.5476`（基线） | `0` | `0` | `100% / 100%` | `5257 / 4336 / 5118` | `91 / 193 / 85` (`123.0`) |
| **`MIX8-32-HCFP8`**（生产） | **`45.30 GiB`** | `3.5624` (`+0.0148`) | **`0.04369`** (`0.0370–0.0504`) | `0.1696` | **`92.94% / 99.71%`** | **`5909 / 4994 / 5724`** | **`110 / 230 / 90` (`143.3`, `+16.5%`)** |
| **`NVFP4-HCFP8`**（全 4-bit） | `42.30 GiB` | `3.5699` (`+0.0223`) | `0.04910` (`0.0416–0.0566`) | `0.1948` | `92.68% / 99.64%` | `6038 / 4829 / 5892` | `110 / 242 / 90` (`147.3`, `+19.8%`) |

- **分域 $D_{\mathrm{KL}}$（`MIX8-32` vs `NVFP4`）**：代码 `0.01806` vs `0.02033`（Top-1 `97.87%`）、中文文档 `0.02634` vs `0.03242`（`92.01%`）、MATH-500 `0.04509` vs `0.04988`（`94.98%`）、WikiText-2 `0.06447` vs `0.07143`（`89.91%`）。
- **成对 Bootstrap 检验（`NVFP4 - MIX8-32`）**：$\Delta D_{\mathrm{KL}} = +0.00541 \pm 0.00071$（95% CI `[+0.00404, +0.00678]`，$>7.5\sigma$ 显著）。首尾各 4 层保 `Q8_0` 仅比全 `NVFP4` 多占 `3.0 GiB` 内存，即可削减 **11.0%** 的分布漂移，同时 `conv` / `prose` 解码速率与全 `NVFP4` 完全持平（`110` / `90` tok/s）。

![量化精度与速度帕累托](results/pareto_quant_kld_speed.png)

### 3.7 标准公开基准测试（`HumanEval+`、`MATH-500`、`256K` 多深度 NIAH）

在 `serve.sh`（`HOST=127.0.0.1 VISION_MODE=off c=6`）下进行端到端对比：`HumanEval+`（164 题）由官方 `evalplus` 单测判分，`MATH-500`（500 题）由 HuggingFace `math_verify + sympy` 符号等价判分；`low` 挡位两款权重均采用完全相同的确定性贪心采样（`temperature=0.0, thinking_temperature=0.0, seed=42`，0 截断），`MATH-500 (high)` 采用生产推荐的 `high` 预设（`thinking_temperature=0.7, temperature=0.2, top_p=0.95, top_k=20, presence_penalty=0.3, seed=42`）：

| 基准 | `Q8_0-HCFP8` (`low`) | `MIX8-32` (`low`) | `MIX8-32` (`high`) | McNemar 配对检验与吞吐遥测（`MIX8` vs `Q8`） |
| :--- | :---: | :---: | :---: | :--- |
| **HumanEval (Base, 164)** | `93.29%` (`153/164`) | **`93.90%` (`154/164`)** | — | $p = 1.000$（`150` 同对，`4` 仅 MIX8 对，`3` 仅 Q8 对） |
| **HumanEval+ (Plus, 164)** | **`89.63%` (`147/164`)** (`CI 84.0–93.4%`) | `88.41%` (`145/164`) (`CI 82.6–92.5%`) | — | $p = 0.754$（`141` 同对，`4` vs `6`）；均耗 **`8.52s`** vs `10.73s`（`64.0` vs `46.2 tok/s`） |
| **MATH-500 (500 题)** | `97.60%` (`488/500`) (`CI 95.9–98.6%`) | `97.60%` (`488/500`) (`CI 95.9–98.6%`) | **`98.20%` (`491/500`)** (`CI 96.6–99.1%`) | `low` vs `low` $p = 1.000$（`482` 同对，`6` vs `6`）；均耗 **`11.93s`** vs `15.33s`（`68.6` vs `50.5 tok/s`） |
| **MATH-500 Level 1–5 (%)** | `100 / 96.7 / 99.0 / 96.9 / 97.0` | `100 / 98.9 / 100 / 96.9 / 94.8` | `100 / 97.8 / 98.1 / 99.2 / 97.0` | `high` vs `low` $p = 0.549$；Level 5 从 `94.8%` 拉回 `97.0%`（全部 1,500 次运行 `0` 截断） |
| **256K 多深度 NIAH** | `256K` 抽检 `4/5` (`~5,495 pp tok/s`)* | **`25/25 (100.0%)`** (`32K–256K × 5–95%`) | — | 全部 30 格 `cached_tokens = 0`；`MIX8-32` 256K 冷首字 `56.8–64.4s`（`4,003–4,542 pp tok/s`） |

*\*如实说明 `Q8_0` `256K / 75%` 唯一未通过的样本：模型在 257,746 tokens 中准确检索到了 `"secret calibration code for reactor sector S-2AA1"` 原句，但随即将其识别为“与周围语境无关的疑似提示注入”而主动拒答。`MIX8-32` 在 `32,768` 至 `256,000` 目标长度（实际未命中缓存 `prompt_tokens` 高达 `257,800`）全部 25 格均稳定通过。*

| 公开基准对比（`HumanEval+` & `MATH-500`） | 256K 多深度 NIAH 召回热力图与冷预填充曲线 |
| :---: | :---: |
| ![公开基准对比](results/public_benchmarks_comparison.png) | ![256K NIAH 热力图](results/niah_256k_heatmap.png) |

### 3.8 已探索但未采纳的优化方向（实证负面结论）

在确定最终生产基线（`MIX8-32 + int8 KV + DraftPolicy`）之前，我们在同台 GB10 上对以下三条候选优化路径做了端到端实测验证，因实测无净收益或明显回退而明确归档放弃：

| 候选优化方向 | 相对生产基线的实测表现 | 结论与根因分析 | 数据与脚本 |
| :--- | :--- | :--- | :--- |
| **低比特 KV 格式（`k8v5`、`k8v4`、`nvfp4`）** | `k8v5` / `k8v4` 虽能全过 `256K` NIAH（`5/5`），但 `pp64k` 从 `int8` 的 `5811` 跌至 `4166` / `4532 t/s`（`-28%` / `-22%`），`256K` 首字从 `43.3s` 慢至 `57.1s` / `56.0s`，均值解码从 `141.3` 降至 `137.7` / `137.0 t/s`；`nvfp4` KV 带来 `+13.9%` 漂移（$D_{\mathrm{KL}} = 0.049435$，`+0.00603 ± 0.00076`）。 | **不采纳（保留 `int8` 默认）**：`qsa_prompt_attn_body.inc` 缺少 `k8v5`/`k8v4` 的融合 v3 `launch_warp` 算子路径而回退到慢速核；`int8` 单 256K 槽仅占 `2.58 GiB` 且 $D_{\mathrm{KL}} = 0.043404$ 全面占优。 | [kv_sweep_summary.json](results/kv_sweep_summary.json), [kv_sweep_kld.json](results/kv_sweep_kld.json) |
| **`--mmap-experts` 下启用 `--route-tail-skip 5`** | `pp16k = 5823 t/s`，`conv/struct/prose = 102/228/91`（均值 `140.3 t/s` vs `141.3`）。 | **不采纳**：零拷贝 `--mmap-experts` 模式下不触发主机侧层级卸载逃逸，实质为空操作。 | [kv_sweep_summary.json](results/kv_sweep_summary.json) |
| **40 层 KLD 敏感度重排（`MIX8-Opt`）** | 全 40 层单层 `NVFP4 -> Q8_0` 扫描无显著离群层（单层最大收益 `+0.002212`）。同为 8 层 `Q8_0`（`45.30 GiB`），`MIX8-Opt`（`[1,4,10,14,15,19,21,24]`）的 $D_{\mathrm{KL}} = 0.043219$，相对首尾 `MIX8-32`（`0.043404`）配对差仅 `-0.000185 ± 0.000626`（95% CI `[-0.00146, +0.00102]`），且中文域略有倒退。 | **不采纳（保留 `MIX8-32` 默认）**：同预算下无显著差异。（若预算放宽至 12 层 `MIX12-Opt`、`46.80 GiB`，可通过 `build_mix8_pack.py --q8-layers` 将 $D_{\mathrm{KL}}$ 再降 `-9.2%` 至 `0.039430`。） | [layer_sensitivity_40l.json](results/layer_sensitivity_40l.json), [mix8_opt_kld_comparison.json](results/mix8_opt_kld_comparison.json) |
| **Diffusion Draft Tree / UBTree（`DDT`）** | 基于真实 `DFlash2` 输出与 `candidate_tree` 实测：GB10 MoE 单窗耗时在 `T=2..8` 呈 `~1.8 ms/节点` 陡升（`T=1: 16.22 ms -> T=4: 25.57 ms -> T=8: 32.17 ms -> T=16: 41.81 ms`）。对齐线上 `DraftPolicy` 自适应 `Chain(1..8)`（`avg T = 3.7–4.4`）后，固定 `Tree(8)` 在 `conv_t06` 与 `prose` 反而倒退 `-4.5%` 与 `-7.1% ~ -11.9%`，固定 `Tree(16)` 倒退 `-10% ~ -28%`；校准后的自适应 `Tree(1..8)` 仅 `-2.8% ~ +3.9%`（Oracle 上界 `0% ~ +4.4%` 且 `88%–95%` 步退回单链）。 | **不采纳（不改写 `qwen4exp` 验证核）**：256 专家 top-8 MoE 每增 1 个分支节点都会放大层内唯一专家读取，在 `273 GB/s` 带宽下不具备 Dense 模型的低成本扩树条件，扣除树开销后净收益接近零。 | [ddt_latency_sweep.json](results/ddt_latency_sweep.json), [ddt_phase_a_summary.json](results/ddt_phase_a_summary.json), [ddt_adaptive_gate.json](results/ddt_adaptive_gate.json) |
| **`--kv fp16` 高精度回退（10 层 QSA）** | 相对于无损 `Q8_0 (fp16 KV)` 基准，`MIX8-32` 开启 `--kv fp16` 的 4 域 $D_{\mathrm{KL}} = 0.043585$ vs `--kv int8` 的 $0.043889$，配对差值 `+0.000304 ± 0.000468`（95% CI `[-0.00065, +0.00118]`，统计学无差异）；但 `basalt-bench` 解码从 `144.3` 降到 `134.7 tok/s`（`-6.7%`），`pp64k` 从 `5728` 降到 `4891 tok/s`（`-14.6%`），`256K` 解码从 `81.4` 降到 `75.0 tok/s`（`-7.9%`）。 | **不采纳（保留 `int8` 默认）**：端到端精度漂移主要由权重 `NVFP4` 决定，KV 翻倍到 `fp16` 在统计学上无精度增益却全面拖慢带宽。 | [kv_fp16_comparison.json](results/kv_fp16_comparison.json), [bench_kv_fp16.py](scripts/bench_kv_fp16.py) |
| **熵驱动动态采样（`dynatemp + min_p`）** | 在 28 题 `suite_effort`（`seed=42`）上，生产静态预设 `static_prod` 跑出 `low 27/28 (96.9%, 9.04s)` 与 `high 28/28 (100.0%, 10.97s)`，均优于加 `min_p=0.05`（`26/28` / `27/28`）、`dynatemp 0.05..0.75 exp=1.0`（`26/28` / `26/28`）以及 `dynatemp 0.02..0.85 exp=1.5`（`low 24/28`）。 | **不采纳（保留分阶段静态预设）**：动态熵调温与 `min_p` 截断在长逻辑推理链上不如按思考/回答分阶段固定 `thinking_temperature` 稳定。 | [run_route2_sampler_bench.py](scripts/run_route2_sampler_bench.py) |

| KV 格式与长文本横评 | 40 层单层敏感度与多预算帕累托 | GB10 MoE 下 DDT/UBTree 可行性 |
| :---: | :---: | :---: |
| ![KV 格式横评](results/kv_sweep_comparison.png) | ![40 层敏感度扫描](results/layer_sensitivity_40l.png) | ![DDT 可行性对比](results/ddt_gb10_feasibility.png) |

---

## 4. 仓库结构

```text
.
├── benchmarks/
│   ├── suite_v1.json                # 30 题基础质量评测集（math/code/tool_json/niah）
│   └── suite_effort.json            # 28 题四挡位思考与高难代码/逻辑/数学评测集
├── configs/
│   └── matrix.yaml                  # 候选引擎参数矩阵与推理强度扫描配置
├── patches/
│   ├── README.md                    # 补丁说明、SM121 GCC 13 编译步骤与 MIX8-32/Q8_0 转换命令
│   ├── 01_model_converter_q8_0_hcfp8.patch
│   ├── 02_engine_sm121_q8_0_and_dyn_cum.patch
│   ├── 03_engine_phase_cum_and_mixed_fp4_prefill.patch
│   ├── 04_vision_sm121_perf_and_cache.patch
│   └── basalt_q8_0_sm121_full.patch
├── results/
│   ├── *.json                       # vLLM / SGLang / Basalt 速度、质量、effort 与视觉基准汇总数据
│   ├── basalt_v1_1_bench_mix8.txt
│   ├── basalt_v1_1_bench_q8.txt
│   ├── basalt_v2_1_dyn_cum_bench.txt
│   ├── basalt_nsys_v2.txt
│   └── *.png                        # 帕累托对比图
├── scripts/
│   ├── serve.sh                     # Basalt 常驻包装脚本（支持 MODEL_PROFILE=mix8|q8、常驻视觉与思考守卫）
│   ├── build_mix8_pack.py           # 从 Q8_0-HCFP8 GPU 校核重打包生成 MIX8-32 / NVFP4
│   ├── bench_speed.py               # 流式速度与 Host/GPU 遥测基准脚本
│   ├── bench_effort.py              # 分阶段（think/answer）流式思考挡位评测与 AST 代码评分脚本
│   ├── bench_quality.py             # 30 题确定性评测脚本
│   ├── bench_kld_ppl.py             # 4 域 Teacher-Forcing KLD / PPL 分布保真度评测脚本
│   ├── bench_humaneval_plus.py      # HumanEval+ (164 题) 生成与 EvalPlus Wilson/McNemar 汇总脚本
│   ├── bench_math500.py             # MATH-500 (500 题) 生成与 math_verify/sympy 符号判分脚本
│   ├── bench_niah_256k.py           # 32K–256K 多深度冷启动 NIAH 大海捞针评测脚本
│   ├── parse_basalt_bench.py        # basalt-bench 三权重表结构化解析脚本
│   ├── run_tier12_overnight.sh      # gx10 无人值守全套自动化评测主控脚本（含服务自恢复）
│   ├── finalize_tier12_local.sh     # 本地 EvalPlus / math-verify 复核与图表终汇总脚本
│   ├── plot_pareto.py               # 汇总表与帕累托绘图脚本
│   ├── plot_tier12_benchmarks.py    # 量化帕累托、公开基准与 256K NIAH 图表绘制脚本
│   ├── bench_kv_sweep.py            # 低比特 KV（int8/k8v5/k8v4/nvfp4）4 域 KLD 横评脚本
│   ├── bench_kv_longctx.py          # KV 格式长文本速度、内存与 256K NIAH 实测脚本
│   ├── bench_kv_fp16.py             # fp16 vs int8 KV 精度/带宽对比基准脚本
│   ├── scan_layer_sensitivity.py    # 40 层单层 NVFP4->Q8_0 敏感度扫描与多预算复验脚本
│   ├── plot_step12_opt.py           # KV 与 40 层敏感度扫描结果绘图脚本
│   ├── run_ddt_phase_a.py           # DDT/UBTree 窗口时延测量与 DFlash2 候选树捕获脚本
│   ├── analyze_ddt_study.py         # DFlash2 候选树离线轨迹 MAT 与净收益分析脚本
│   ├── run_ddt_adaptive_gate.py     # 对齐 DraftPolicy 自适应链的 UBTree 可行性门控脚本
│   ├── plot_ddt_feasibility.py      # GB10 MoE 下 DDT 可行性与时延扩展对比绘图脚本
│   └── run_route2_sampler_bench.py  # dynatemp + min_p 与静态预设自动化对照编排脚本
├── systemd/
│   └── basalt-qwen4.service         # 用户级 systemd 常驻服务模板（%h 可移植路径）
├── start_linux.sh                   # Linux / GB10 一键启动脚本（硬件自适应 256K/64K、.venv/密钥初始化、--auto-build）
├── LICENSE                          # MIT License
├── pyproject.toml
├── uv.lock
├── README.md                        # English README
└── README_zh.md                     # 中文文档
```

---

## 5. 快速一键启动与生产部署

### 5.0 Linux / GB10 一键启动脚本

仓根目录提供了开箱即用的 [start_linux.sh](start_linux.sh)，可自动探测显卡与内存规模并完成路径、`.venv` 与 API 密钥初始化：

```bash
./start_linux.sh                     # 前台一键启动（>=96 GiB UMA 自动开 256K×8，否则安全降级 64K×4）
./start_linux.sh --daemon            # 后台常驻启动并等待就绪探针
./start_linux.sh --profile q8        # 切换全 Q8_0-HCFP8 权重包
./start_linux.sh --auto-build        # 未找到 bin/basalt 时自动克隆编译 Zerius486/basalt_gx10
./start_linux.sh --dry-run           # 仅输出硬件识别结果与完整启动命令（不实际拉起进程）
```

### 5.1 服务端常驻配置（GB10 / GX10）

1. 生成服务端 API 密钥（**切勿写入 Git**）：
   ```bash
   python3 -c 'import secrets; print("sk-basalt-" + secrets.token_urlsafe(24))' > ~/.basalt_api_key
   chmod 600 ~/.basalt_api_key
   ```
2. 安装并启动用户级 `systemd` 常驻服务（[systemd/basalt-qwen4.service](systemd/basalt-qwen4.service)）：
   ```bash
   mkdir -p ~/.config/systemd/user ~/.config/systemd/user/basalt-qwen4.service.d
   cp ~/Projects/gx10_qwen4_35b_a3b/systemd/basalt-qwen4.service ~/.config/systemd/user/

   # 若需经由 Tailscale / 局域网主机名接入，通过本地 drop-in 配置允许的 Host 头：
   cat << 'EOF' > ~/.config/systemd/user/basalt-qwen4.service.d/override.conf
   [Service]
   Environment=ALLOWED_HOSTS=100.x.y.z,your-host.ts.net,your-host
   EOF

   loginctl enable-linger "$USER"
   systemctl --user daemon-reload
   systemctl --user enable --now basalt-qwen4.service
   ```
3. 常用运维检查与模型切换：
   ```bash
   systemctl --user status basalt-qwen4.service
   journalctl --user -u basalt-qwen4.service -n 80 --no-pager

   # 临时按备用全 Q8_0 模型启动（或在 systemd drop-in 中设置 Environment=MODEL_PROFILE=q8）
   MODEL_PROFILE=q8 ~/Projects/gx10_qwen4_35b_a3b/scripts/serve.sh restart
   ```

### 5.2 客户端跨机调用

- **OpenAI Base URL**：
  - `http://<HOST_IP>:8000/v1`（局域网或 Tailscale IP）
  - `http://<your-host>.ts.net:8000/v1`（MagicDNS 需开启解析）
- **Model ID**：`Qwen4-35B-A3B-FP8`
- **认证头**：`Authorization: Bearer <cat ~/.basalt_api_key>`

> [!IMPORTANT]
> 若客户端开启了系统级或终端 HTTP 代理，访问内网 / Tailscale 网段时请将 `100.64.0.0/10,*.ts.net` 加入 `NO_PROXY`，或在命令行显式加上 `--noproxy "*"`。

`curl` 验证示例：

```bash
export BASALT_API_KEY="<your-key-from-~/.basalt_api_key>"
curl --noproxy "*" -sS \
  -H "Authorization: Bearer $BASALT_API_KEY" \
  http://<HOST_IP>:8000/v1/models
```

OpenAI Python SDK 示例（推荐日常开启 `reasoning_effort="low"` 获取最佳速度-质量平衡）：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<HOST_IP>:8000/v1",
    api_key="<your-key-from-~/.basalt_api_key>",
)

resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-FP8",
    messages=[{"role": "user", "content": "推导一次同余方程组的 CRT 求解步骤。"}],
    reasoning_effort="low",
    extra_body={"thinking_temperature": 0.6, "presence_penalty": 0.2, "top_k": 20},
    temperature=0.2,
    top_p=0.9,
    max_tokens=1024,
)
print(resp.choices[0].message.content)
```

---

## 6. 后续调优与基准复测

在算力节点或局域网主机安装好依赖后（`uv sync`；**注意 `gx10` 为 ARM64，禁止与 x86_64 主机跨机同步 `.venv`**），可直接针对运行中的服务测试不同 `reasoning_effort`（`off` / `low` / `high` / `xhigh`）：

```bash
# 速度基准（例如测试 reasoning_effort=high，c=1，p=1024）
uv run python scripts/bench_speed.py \
  --base-url http://<HOST_IP>:8000/v1 \
  --model Qwen4-35B-A3B-FP8 \
  --tag basalt_mix8_dflash2 \
  --concurrency 1 \
  --prompt-tokens 1024 \
  --reasoning-effort high \
  --out results/custom_c1_p1024_rhigh.json

# 30 题质量与延迟基准
uv run python scripts/bench_quality.py \
  --base-url http://<HOST_IP>:8000/v1 \
  --model Qwen4-35B-A3B-FP8 \
  --tag basalt_mix8_dflash2 \
  --reasoning-effort xhigh \
  --suite benchmarks/suite_v1.json \
  --out results/custom_quality_rxhigh.json

# 刷新帕累托图表
uv run python scripts/plot_pareto.py --results-dir results
```

---

## 7. 开源协议与致谢

- 本仓库基于 **[MIT License](LICENSE)** 开源。
- 推理引擎魔改与补丁基于上游 **[Basalt](https://github.com/jesdga95/basalt)** v0.7.3（MIT License，Copyright (c) 2026 Jesús Gulfo），完整引擎分支源码托管于 [`Zerius486/basalt_gx10`](https://github.com/Zerius486/basalt_gx10)。
