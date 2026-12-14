# Basalt v0.7.3 SM121 / GB10 魔改补丁集

本目录归档了围绕 **Basalt v0.7.3** 上游源码（MIT License）针对 **NVIDIA GB10（SM121 / ARM64 / 128 GB UMA）** 与 **Qwen4-35B-A3B** 所做的两类改动：模型转换补丁（支持从官方 FP8 权重导出 `Q8_0-HCFP8` 并拼接 `DFlash2`）与推理引擎 C++/CUDA 算子及动态投机调度补丁。

完整魔改后的推理引擎源码仓亦已作为 MIT 开源分支托管于 GitHub：
- 仓库：[Zerius486/basalt_gx10](https://github.com/Zerius486/basalt_gx10)（代码补丁对应标签 `v1.2.0`，文档补充至 `v1.2.1`，基于上游 [Basalt](https://github.com/jesdga95/basalt) `v0.7.3` MIT License）

---

## 补丁清单

| 文件 | 覆盖范围 | 核心改动 |
| :--- | :--- | :--- |
| [01_model_converter_q8_0_hcfp8.patch](./01_model_converter_q8_0_hcfp8.patch) | 模型转换（2 个 Python 文件） | 扩展 `tools/convert/checkpoint.py`（`ExpertsQ8_0`、`ExpertsMxfp8` 放宽至 BF16/FP8 源权重）与 `tools/convert/convert.py`（`--splice ... --experts-q8-0`），支持从 `Qwen4-35B-A3B-FP8` 导出 `Q8_0` MoE + `HCFP8` 注意力/线性层单拷贝模型包 |
| [02_engine_sm121_q8_0_and_dyn_cum.patch](./02_engine_sm121_q8_0_and_dyn_cum.patch) | 推理引擎与算子（23 个 C++/CUDA/CMake/测试文件） | 新增 `prefill_q8_moe` v2 预填充管线（融合 SwiGLU->Q8_0 `dst_q8`、BF16 `dst_bf16` + `HcCombine`、`half_v2_128`）；双区间 Q8_0 解码（中小窗口 `iq_kernels.cu` `native_gu_multi_kernel<8, false, 256>` / `native_down_sub8_kernel<8, dep, 64>`，大批量 `pairs >= q8_tile_min` 切入 `expert_tile_q8.cuh` SM121 `IMMA.16832`）；`session.cpp` 动态 KV 负载感知 `cum_scale`（`cum_dyn=1`）；新增 `moe_q8_tile_parity` 与 `moe_q8_0_test` |
| [03_engine_phase_cum_and_mixed_fp4_prefill.patch](./03_engine_phase_cum_and_mixed_fp4_prefill.patch) | 分阶段投机与混合层预填充（13 个 C++/CUDA/Python/测试文件） | 修复 `serve/service.py` 中 `think_close` docstring 遗漏，实现基于 `SamplerParams::think_phase` 的 per-slot 原生单通道温度切换，消除二次软停续写开销；在 `session.cpp` 中增加无损分阶段 `cum_scale` 乘子（`cum_phase=1`，`<think>` `1.05` / 回答段 `0.75`）；修复 `prefill/layout.cpp` 对 `Q8_0 + NVFP4` 混合精度层的 `fp4_fused_layout` 判定 |
| [04_vision_sm121_perf_and_cache.patch](./04_vision_sm121_perf_and_cache.patch) | SM121 视觉编码加速与侧车内存缓存（8 个 C++/CUDA/Python/测试文件） | 在 `vision_kernels.cu` 中用 `sQ`/`sK` 共享内存复用 + `__launch_bounds__(128, 4)` + `cp.async` 双级预取 + `ldmatrix.x4` + `P@V` FP16 累加 Tensor Core 优化 `attention_k`，重构 `qkv_epilogue_k`、向量化 `bias_*` 并在 `encoder_cuda.cu` 融合残差加偏与 LayerNorm；修复 `server.py` 侧车 `Vision` 漏传 `--media-cache` 并新增 `BASALT_VISION_TMPDIR` 支持 |
| [basalt_q8_0_sm121_full.patch](./basalt_q8_0_sm121_full.patch) | 全量合并（v1.2.0，覆盖全部魔改文件） | 上述 `01` + `02` + `03` + `04` 的单一全量 Unified Diff，可直接一次性打入上游 Basalt v0.7.3 |

---

## 复现编译与测试（NVIDIA GB10 / SM121）

### 1. 打入补丁

在上游 Basalt v0.7.3 源码根目录执行以下任一方式：

```bash
# 方式 A：一次性打入全量补丁
git apply /path/to/gx10_qwen4_35b_a3b/patches/basalt_q8_0_sm121_full.patch

# 方式 B：分步打入（按顺序打入 01–04 全部补丁）
git apply /path/to/gx10_qwen4_35b_a3b/patches/01_model_converter_q8_0_hcfp8.patch
git apply /path/to/gx10_qwen4_35b_a3b/patches/02_engine_sm121_q8_0_and_dyn_cum.patch
git apply /path/to/gx10_qwen4_35b_a3b/patches/03_engine_phase_cum_and_mixed_fp4_prefill.patch
git apply /path/to/gx10_qwen4_35b_a3b/patches/04_vision_sm121_perf_and_cache.patch
```

（若源码目录非 Git 仓库，可将 `git apply` 替换为 `patch -p1 < ...`。）

### 2. 编译 SM121（CUDA 13 + GCC 13 + CMake + Ninja）

```bash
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

> 注：Ubuntu 24.04 ARM64 默认 GCC 11 缺少 C++20 `_Float16` 支持，须显式指定 `gcc-13` / `g++-13`；若需运行单元测试，可将 `-DBUILD_TESTING=ON` 并执行：
> `ctest --test-dir build --output-on-failure -R "moe_q8_tile_parity|moe_q8_0_test"`、
> `./build/tools/vision/vision_cuda_parity kernels` 与
> `.venv/bin/python -m unittest serve.tests.test_thinking_temperature serve.tests.test_vision_cache serve.tests.test_video serve.tests.test_lazy_vision serve.tests.test_vision_workdir`

### 3. 模型转换与 `MIX8-32` 重打包参考命令

先从基础 `.basalt` 打包文件中替换路由专家为 `Q8_0`（保留 `--hc-fp8 --one-copy` 与拼接的 `DFlash2`），随后可进一步通过 [../scripts/build_mix8_pack.py](../scripts/build_mix8_pack.py) 将第 `4–35` 层重打包为 `NVFP4`（保留首尾 `0–3`、`36–39` 层 `Q8_0`）：

```bash
python3 tools/convert/convert.py \
  --splice BASE_QWEN4.basalt \
  --experts-q8-0 0-39 \
  --checkpoint ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-FP8 \
  --out ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt

python3 /path/to/gx10_qwen4_35b_a3b/scripts/build_mix8_pack.py \
  --src ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt \
  --out ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt
```
