# VoltaXceed-Dense (`vxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/VoltaXceed-Dense/releases/tag/v0.1.6"><img src="https://img.shields.io/badge/release-v0.1.6-2563EB.svg" alt="发布版本 v0.1.6" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20%7C%20Ampere%20sm__86-0D9488.svg" alt="CUDA sm_70 | sm_86" /></a>
  <a href="#multi-gpu-tp2--tp4-extreme-collectives--6-topology-benchmarks-v016"><img src="https://img.shields.io/badge/TP%3D4%20NVLink-4x%20V100%20%7C%20739%20Solo%20%C2%B7%201093%20C%3D16%20tok%2Fs-16A34A.svg" alt="4x V100 NVLink TP=4" /></a>
  <a href="#pre-quantized-vtq-models-on-huggingface"><img src="https://img.shields.io/badge/HuggingFace-VTQ%203.6%20%7C%204.1%20%7C%205.1%20bpw-F59E0B.svg" alt="HuggingFace VTQ 模型" /></a>
  <a href="#multimodal-vision-auto-tier-vramram"><img src="https://img.shields.io/badge/Vision-50L%20Auto--Tier%20VLM-7C3AED.svg" alt="多模态视觉" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Tests-15%2F15%20Host%20%7C%201--GPU%20%C2%B7%20TP%3D2%2F4%20kcheck-059669.svg" alt="测试验证" /></a>
</p>


<!-- XCEED_V1_CONVERGENCE_START -->
> [!NOTE]
> **v1.0.0 生态统一收敛（`VoltaXceed-Dense` · `vxd` (+ unified `vx` alias)）** — 面向 NVIDIA Volta（`sm_70`: 1× / 2× / 4× Tesla V100 16/32 GB、Titan V） 由 `CUDAXceed v1.0.0` SSOT 同步生成。
> - 由 **CUDAXceed v1.0.0 SSOT** 精简独立导出（共 `170` 个文件，**零 MoE 冗余**，独立 `CMakeLists.txt` v1.0.0 + 统一 GitHub Actions CI + `audit_ptxas_spills.py` 零溢出检查）。
> - 完整保留 Volta `sm_70` 核心特性（**TP=2/TP=4 Extreme Collectives**、单块 `DeviceArena`、无损 DFlash `T>0`、`lora_adapter` 以及 PR #8 CUDA Graph 兼容 **Split-K Flash-Decoding** `VXD_DECODE_SPLIT`/`CX_DECODE_SPLIT`）。
> - 合入全生态 Dense v1.0.0 升级（**Pipeline Parallelism `pp_engine.cu`**、`kv_page_pool`、`gguf_writer`、**Hyper-W3** 策略、统一 `vx::KvInvalidatedError` 与轻量三语 WebUI `~97.8 KB`，裁剪了 PR #7 冗余的 WebUI CRDT 代码）。
> - 已通过 Linux GCC 13.3 `-Werror` **4/4 CTest PASS**（0 警告）；正式打标发布 `v1.0.0` 前将完成低显存/高显存 Vast.ai 实机基准测试。
<!-- XCEED_V1_CONVERGENCE_END -->

**VoltaXceed-Dense (`vxd`)** 是一款原生 C++20/CUDA 推理与连续批处理服务引擎，专为 **1× / 2× / 4× NVIDIA Tesla V100（`sm_70`，16 GB / 32 GB）**打造，全面支持 **NVLink、PCIe P2P（`PIX`）及非 P2P PCIe（`NODE`/Host）**拓扑（`TP=1/2/4`）。

- **30B–70B Dense LLM 与 VLM 全栈**：运行 **30B–70B 级 Dense LLM/VLM**（包括在 **`4× V100-16GB`** 上 **`100%` 全显存运行 Llama-3.3-70B `VTQ_T4` `33.89 GiB`**），集成 **`DFlash` / `Companion` 投机解码**、**50 层视觉编码器**、**分页 KV 前缀共享**以及 **4-bit FWHT KV**。
- **Volta 原生量化**：基于 **Volta 原生 `VTQ 1.0` Quadpair（`3.125 / 3.625 / 4.125 / 5.125 bpw`）**与 **`FITQ-128`** 驱动。

**快速跳转：** [HuggingFace 预量化 VTQ 模型](#pre-quantized-vtq-models-on-huggingface) · [快速开始](#quick-start) · [商用服务与推理特性](#commercial-serving-continuous-batching--inference-features) · [TP=2/4 六拓扑基准测试（`v0.1.6`）](#multi-gpu-tp2--tp4-extreme-collectives--6-topology-benchmarks-v016) · [多模型 Dense 基准测试（`v0.1.5`）](#multi-model-dense-optimization--real-silicon-benchmarks-v015) · [2× V100 NVLink 基准测试](#verified-cooled-2-v100-16gb-nvlink-tp2-benchmarks) · [1× V100 基准测试](#verified-cooled-single-v100-16gb-benchmarks) · [显存占用清单](#single-v100-16gb-full-vram-ledger) · [多模态视觉](#multimodal-vision-auto-tier-vramram)

> [!IMPORTANT]
> **在 Volta（`sm_70`）上请始终使用原生 `VTQ`**
>
> - 标准 `Q4_K`（`16.36 GiB`）在尚未分配 KV 缓存前就已超出 16 GB V100 显存，而通用 `FITQ-128` 会在 `sm_70` 上引入网格解包开销。
>
> - **原生 `VTQ 1.0` Quadpair** 直接映射到 V100 FP16 Tensor Core（`m8n8k4`）。
>
> - 对比 `FITQ-128`：**SQNR 提升 +0.8 至 +1.5 dB**、**Prefill 提速 +27% 至 +55%**、**Decode 提速 +25% 至 +35%**。

<p align="center">
  <img src="docs/v0.1.1_v100_benchmark.png" alt="VoltaXceed-Dense 单卡 Tesla V100-16GB 基准测试" width="760" />
</p>

---

<a id="pre-quantized-vtq-models-on-huggingface"></a>

## HuggingFace 预量化 `VTQ` 模型

每个仓库均打包了 `Muse-Glimmer-1.5-30B` **`VTQ`** 主 GGUF 模型以及配套的投机草稿模型（Drafter）与视觉编码器：

- **官方 5 层 `DFlash-2 VTQ_T4` 草稿模型**（`1.39 GiB`）
- **50 层视觉 `mmproj`**（`VTQ_T5 1.15 GiB` 与 `VTQ_T4 954 MiB`）

| 精度档位 | HuggingFace 仓库 | 主模型体积 | 平均 SQNR | 推荐配置 |
| :--- | :--- | ---: | ---: | :--- |
| **`All-VTQ_T4` (`4.125 bpw`)** ⭐ | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | **`13.39 GiB`** | **`22.33 dB`** | **V100 16GB 最佳甜点** — `14.87 / 15.21 GiB`（`30B + DF2 + 32K KV`，`0%` 卸载，**`362.9 tok/s`**） |
| **`All-VTQ_T3P5` (`3.625 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | **`11.77 GiB`** | **`18.93 dB`** | **V100 16GB 全显存 + 视觉** — `30B + DF2 + 50L Vision VTQ_T5`（剩余 `651 MiB`，**`146.9 tok/s`** VLM） |
| **`All-VTQ_T5` (`5.125 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | **`16.64 GiB`** | **`28.37 dB`** | **2× V100-16GB NVLink**（`11.1 GiB/GPU`，`0%` 卸载，`349.0 tok/s`）与 V100 32GB — 接近 FP16 保真度 |
| **无审查整合包（`T3P5` / `T4` / `T5`）** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) | **`11.77` / `13.39` / `16.64 GiB`** | **`18.93` / `22.31` / `28.37 dB`** | **Abliterated 统一仓库** — `1× V100`：**`288.1`** · `2× NVLink TP=2`：**`478.2`（`T4`）/ `382.1`（`T5`）** `tok/s` 无损 |

- **无审查整合包**：涵盖 `T3P5`、`T4` 与 `T5` 三档，均附带 `+ DFlash-2`、`50L Vision mmproj` 及 `SHA256SUMS.txt`。

### 多模型 Dense `VTQ` 套件（官方原版 & 无审查版）

- **内置草稿模型与校验和**：所有仓库均包含 `VTQ_T4` `DFlash` / `Companion` 投机草稿模型及 `SHA256SUMS.txt`。
- **Llama-3.3-70B 常数 RMS 归一化吸收（Constant-RMS Norm Absorption）**（`tools/vtq128/convert_hf_dense_vtq.py`）：
  - 在量化前执行数学等价变换（精度在 FP32 舍入误差内），将 `37.48×` 归一化前离群值折叠进权重中。
  - 在 Layer 0–5 离群值层上将 Layer 0 SQNR 恢复 **`+36.8 dB`**。

| 模型系列 | 版本 | HuggingFace 仓库 | 主模型体积与配套草稿模型 | V100 适配与纯 AR（`v0.1.5`） | 实测无损 `v0.1.5`（`sparkDash` EN / KO） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | 官方原版 | [`karwin7664/VX-Gemma-4-12B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `1× 16GB 全显存` · AR **`75.93`** · 32K PF **`1,858`**（`3.30×`） | `T=0.0` EN Struct **`507.94`**（`11.24`），KO Code **`419.38`**（`9.10`）· `T=0.7` KO Struct **`407.36`**，`C=16` **`793.01 tok/s`** |
| **Gemma 4 12B** | 无审查版（Heretic） | [`karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `1× 16GB 全显存` · AR `73.18` *（v0.1.4）* | EN Struct **`436.39`**（`10.20`）· Code **`326.27`**（`7.73`）· KO Struct **`490.60`** · JSON **`331.85 tok/s`** |
| **Gemma 4 31B** | 官方原版 | [`karwin7664/VX-Gemma-4-31B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | 混合 `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `1× 16GB`（`T3P5`）· AR **`33.10`** · 32K PF **`680`**（`3.75×`） | `T=0.0` EN Struct **`253.68`**（`13.64`），KO Code **`175.33`**（`9.55`）· `T=0.7` KO Code **`159.84 tok/s`**（`2× 16GB` AR **`51.31`**） |
| **Gemma 4 31B** | 无审查版（Heretic） | [`karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | 混合 `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `1× 16GB 全显存` · AR `30.52` *（v0.1.4）* | EN Struct **`235.60`**（`13.42`）· Code **`149.99`**（`8.79`）· KO Struct **`247.69`** · Code **`166.87 tok/s`** |
| **Qwen3-32B** | 官方原版 | [`karwin7664/VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `1× 16GB`（`T3`，AR **`34.74`**）· `32GB`（`T4`）· `2× 16GB`（AR **`52.88`**） | `16GB` EN Struct **`207.73`**（`11.24`），EN Code **`156.24`**，KO Code **`157.05`** · `32GB` **`226.88`** · `2× 16GB` EN Code **`172.90 tok/s`** |
| **Qwen3-32B** | 无审查版（Abliterated） | [`karwin7664/VX-Qwen3-32B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `1× 16GB 全显存`（`VTQ_T3`）· AR `33.88` *（v0.1.4）* | EN Code **`184.41`**（`9.44`）· Struct **`172.92`**（`8.79`）· KO Code **`147.08 tok/s`** |
| **Llama-3.3-70B** | 官方原版 | [`karwin7664/VX-Llama-3.3-70B-Instruct-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `1× 32GB`（AR **`15.30`**）· `2× 16GB TP=2` 全显存（AR **`26.10`**） | `32GB` `T=0.0` EN Struct **`84.19`**（`10.05`），KO Schema **`65.21`**，`T=0.7` **`78.75`** · `2× 16GB` KO Struct **`84.75`**，`T=0.7` Prose **`44.67 tok/s`** |
| **Llama-3.3-70B** | 无审查版（Abliterated） | [`karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `1× 32GB 全显存`（`0%` 溢出）· AR `15.41` *（v0.1.4）* | EN Struct **`63.36`**（`6.89`）· Code **`49.44`**（`5.61`）· JSON **`61.23`** · KO JSON **`60.84 tok/s`** |

- **基准测试规范**：基于 `sparkDash` EN / KO 验证（Best-of-3，100% 无损 `--no-relax`）；括号内数值为 `E[τ]`。完整 10 领域 `T=0.0`/`T=0.7`、纯预填充（`4K/16K/32K`）及 `2× V100-16GB TP=2` 数据见 [多模型 Dense 基准测试（`v0.1.5`）](#multi-model-dense-optimization--real-silicon-benchmarks-v015)。

---

<a id="quick-start"></a>

## 快速开始

### 1. 下载预编译发行版（`v0.1.6` Linux `sm_70`）或从源码构建

```bash
# Option A: Prebuilt Linux x86_64 Volta sm_70 binaries (CUDA 12.x)
curl -LO \
  https://github.com/wjsghk7664/VoltaXceed-Dense/releases/download/v0.1.6/voltaxceed-dense-v0.1.6-linux-x86_64-sm70.tar.gz
tar -xzf voltaxceed-dense-v0.1.6-linux-x86_64-sm70.tar.gz
export VXD=./vxd

# Option B: Build from source (CUDA 12.8 / 12.9, -Werror clean)
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j
export VXD=./build-sm70/vxd

# Verify: 15/15 CUDA Host Tests & 0-failure GPU Kernel Checks across 1-GPU, TP=2, and TP=4 topologies
./build-sm70/vxd-host-tests
"$VXD" kcheck --device 0                         # Single GPU (40/40)
"$VXD" kcheck --devices 0,1                      # Dual-GPU TP=2 (NVLink / PCIe P2P / Host)
"$VXD" kcheck --devices 0,1,2,3                  # Quad-GPU TP=4 (--tp-link auto|p2p|pcie|host)
```

### 2. 下载 `VTQ` 权重（或从 HF 转换）

```bash
# Recommended 4.125 bpw (V100 16GB Sweet Spot: Text + DFlash-2 + Vision mmproj)
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw --local-dir ./vtq_models

# Or 3.625 bpw (16GB Full-VRAM + 50L Vision) / 5.125 bpw (32GB Near-Lossless):
# hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw --local-dir ./vtq_3.6bpw
# hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw --local-dir ./vtq_5.1bpw
```

<details>
<summary><b>手动 HuggingFace &rarr; VTQ 转换命令</b></summary>

```bash
python3 tools/vtq128/convert_hf_muse_glimmer_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B muse_glimmer_1_5_30b_vtq_t4.gguf \
  --lib ./libvtq_encoder.so --attn-type VTQ_T4 --ffn-type VTQ_T4 \
  --head-type VTQ_T4 --embd-type VTQ_T4 --devices 0

python3 tools/vtq128/convert_hf_dflash_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B-assistant muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --lib ./libvtq_encoder.so --type VTQ_T4 --codebook-type Q8_0 --device 0

python3 tools/vtq128/convert_hf_muse_glimmer_mmproj_vtq.py \
  /path/to/Muse-Glimmer-1.5-30B muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf \
  --quant VTQ_T5 --lib ./libvtq_encoder.so --device 0
```

</details>

### 3. 运行 CLI、视觉推理、纯预填充测试或 OpenAI 服务

```bash
# 1. Pure Prefill benchmark (4K / 16K / 32K, Best-of-3 with optional thermal cooldown)
"$VXD" vx-prefill \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf --drafter none \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --cooldown-temp 58 --device 0

# 2. Multimodal Vision + DFlash-2 CLI inference (--vision-mode auto|vram|hybrid|stream)
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --image photo.png --ctx 32768 --max-tokens 256 --temp 0.0 \
  --prompt "Describe this image concisely."

# 3. 2-GPU / 4-GPU Tensor Parallelism (TP=2 / TP=4) + Sharded DFlash-2 (--tp-link auto|p2p|pcie|host)
#    Automatically engages Zero-Fence NVLink LL16 + RS-AG, PCIe P2P CTA-TORQ + 2-Step Bulk RS-AG, or Non-P2P Host-TORQ!
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --max-tokens 256 --temp 0.0 --devices 0,1,2,3 \
  --prompt "Write a fast binary search in Python with unit tests."

# 4. Interactive multi-turn terminal REPL
#    Live streaming + automatic KV prefix reuse + /help /reset /system /image /stats
"$VXD" chat \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --devices 0,1

# 5. Multi-request continuous batching: Batched DFlash-2 (C=2..16) or Single-Pass M=32 Q4-FWHT (C=32)
#    --devices auto probes GPUs, ranks NVLink > PCIe P2P > Host, skips busy GPUs, and sizes slots!
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --devices auto --ctx 4096 --max-tokens 256 --kv-q8 --concurrency 8 \
  --prompt "Write a fast binary search in Python with unit tests."

# 6. Production OpenAI-compatible HTTP/1.1 Keep-Alive + SSE server + Web Playground
#    URL: http://localhost:8080 · Auto-planner: --devices auto, --max-slots auto|1..32, --dflash-slots auto|off|1..16
#    Flags: --chunked-prefill 512, --kv-q8|--kv-q4, repeatable --lora <adapter.gguf>[:scale], --allow-remote-images
#    Routes: /v1/chat/completions, /v1/completions, /v1/embeddings, /tokenize, /detokenize, /slots, /metrics
"$VXD" serve \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf \
  --vision-mode auto --host 0.0.0.0 --port 8080 --ctx 32768 \
  --devices auto --max-slots auto --dflash-slots auto --chunked-prefill 512
```

---

<a id="commercial-serving-continuous-batching--inference-features"></a>

## 商用服务、连续批处理与推理特性

- **单调递增连续批处理（`C = 1..32`）— 单趟 `M=32` Volta `VTQ-QP` + 多槽位批处理 `DFlash-2`**：
  - **单趟 `M = 17..32` 寄存器复用 Tensor Core 核函数（`k_vtq_qp_tc_m32_sm70`）**：
    - 将每个 VTQ 权重分块一次性解码至 FP16x2 寄存器，并在 4 组 token 八元组（`32` 个 token）间复用。
    - 以 **`STACK: 0`、`REG <= 128`、`2 CTAs/SM`**（`33.5 KiB` SMEM）运行，打破 `C=32` 吞吐瓶颈，从 `700 → 961.90 tok/s`（**`+37.4%`**，`33.4 ms/step`）。
  - **多槽位批处理 `DFlash-2` + 逐槽位 `SuffixTree`（`C = 2..16`）**：
    - 将 `B` 个活跃槽位合并进单次 `M <= 32` CUDA Graph 化的 `propose_batch` + `evaluate_batch_spec` + 无损 `verify_batch_spec_chain` 波次（支持 `T=0.0` 与 `T=0.7` SpecInfer）。
    - 彻底消除低并发吞吐凹陷（`C=4 code`：`228 → 545.30 tok/s`，**`+2.39×`**），在所有负载下实现 **`C=1 → 2 → 4 → 8 → 16 → 32`** 严格单调扩展。
    - 持续追踪连续 `slot_df_valid_len`，并在混合流量中优先选择与 DFlash 同步的供体槽位（`<0.1 ms` D2D KV 拷贝）。
    - 保持 `vxd serve` 中 100% 活跃槽位获得加速（`C=4` SSE：`213 → 433.60 tok/s`，**`+2.03×`**）。
- **GPU 拓扑与显存容量自动规划器（`--devices auto`、`--dflash-slots auto|off|1..16`）**：
  - 探测所有可见 GPU 及两两互联协议（**`NVLink P2P > PCIe P2P > Host-LL8`**），自动跳过繁忙 GPU（剩余显存 `<2.5 GiB`）。
  - 结合模型精确权重占用自动选定最优的单卡或 `TP=2` 配对。
  - 对称规划 `max_slots`、`dflash_slots`、`batch_spec_m_cap`（Volta/Ampere NVLink 或单卡为 `32`，Host-LL8 为 `16`）及草稿深度 `K`（可在 `/health` 与 `/metrics` 实时查看）。
- **动态分页 KV 缓存（`page_size = 16`）+ 零拷贝前缀块共享**：
  - 采用哈希链、引用计数的物理 KV 块池（`PagedKvPool`），支持单卡与 `TP=2` 上的自动写时复制（Copy-on-Write）及 GPU D2D SWA 供体拷贝。
  - 将线上 `2.5K` token 共享系统提示词的 TTFT 缩短 **`5.22×`**（`1,080.1 ms → 207.1 ms`）。
- **分块预填充交错调度（`--chunked-prefill 512`）+ 断连即时取消**：
  - 将 512-token 预填充块与活跃的 `decode_batch` 步交错执行，确保长提示词不会阻塞流式输出用户。
  - 带来 **`5.92×` 尾延迟降幅**（在 `2,801` token / `1,583 ms` 重负载预填充期间实现 `p50 ITL = 14.98 ms`、`max ITL = 267.3 ms`）。
  - 通过 `poll()`/`WSAPoll()` 即时释放已断开客户端的槽位（`<0.6 s`）。
- **4-bit Rademacher-FWHT Mid-Riser KV 缓存（`--kv-q4`）**：
  - 采用对合分块 Rademacher-FWHT（`R = H_128 diag(s)`）+ 16 级对称 mid-riser 4-bit 量化（`2u - 15`）+ RMS 最优裁剪（`2.55×RMS`）。
  - 较 `INT8` 节省 **`-49%`** KV 显存（较 `FP16` 节省 **`-74%`**），仅需 **`620.5 MiB/GPU`** 即可容纳 **`131,072` token 的 32 槽位 KV 池**（较 FP16 节省 `2.64 GiB`）。
  - 匹配无损 `DFlash-2` 代码生成质量（**`328.55 tok/s`，`E[τ]=8.50`**）。
- **完整 OpenAI 标准 API、HTTP/1.1 Keep-Alive 与生产运维端点**：
  - 支持持久化 **HTTP/1.1 Keep-Alive**（单连接最高 128 次请求，30 s 空闲超时）、**`n > 1`**（`1..16`），以及 `/v1/completions` 的批量字符串/token-ID 数组输入。
  - 支持 **`logprobs` / `top_logprobs`**（Chat 端点 `0..20` 且带 UTF-8 `bytes`，Completions 端点 `0..5`）以及 **严格约束工具参数 + 同时启用 `tools` 与 `response_format`**。
  - 完整运维与向量嵌入路由：**`POST /v1/embeddings`**（`mean`/`last` 池化、L2 归一化、`float`/`base64`）、**`POST /tokenize`**、**`POST /detokenize`**、**`GET /slots`** 及 Prometheus **`GET /metrics`**。
- **Gemma-4 Small PLE（`E2B`/`E4B`）、运行时 GGUF LoRA（`--lora`）、防 SSRF 远程视觉与 `vxd chat` REPL**：
  - 完整绑定 **逐层嵌入（Per-Layer Embeddings，`ple_dim`）**并支持 1-GPU/`TP=2` 执行。
  - 支持可重复指定的 **`--lora <path.gguf>[:scale]`**，覆盖全部 7 个投影层（`wq/wk/wv/wgate/wo/gate/up/down`）。
  - 可选开启 **`--allow-remote-images`**，内置严格 DNS/IP SSRF 拦截（屏蔽回环、私网、链路本地、IMDS、ULA 及 IPv4-mapped 地址）。
  - 交互式 **`vxd chat`** 终端 REPL，自动复用多轮对话 KV 前缀（第 2 轮命中率 `93.6%`）。

<details>
<summary><b><code>v0.1.3</code> 双卡 NVLink TP=2 与分片 DFlash-2 亮点</b></summary>

- **双卡 NVLink 张量并行（`TP=2`，`--devices 0,1`，`--tp-link auto|p2p|host`）**：
  - 零栅栏 NVLink/P2P 引擎（`Tp2Impl`），配备共享自旋唤醒 `DualRankExecutor`，在非 P2P 链路上自动回退至 `Host-LL8`。
  - 在 `2× V100-16GB` 上 **100% 全显存运行 `All-VTQ_T5`**（`16.64 GiB`，`28.37 dB`），每卡仅占 `11.1 GiB/GPU`（每卡剩余 `>4.8 GiB`）。
  - **双缓冲行缩放 FP16 预填充 + 三路重叠**：将 `comm_stream` P2P 传输与融合的 `AddPeer + PostNorm + Res + Tap + NextNorm + FWHT` 重叠执行。
  - 配合 `unpack_stream` strip-0 预取，在 `4K / 16K / 32K` 上分别达到 **`2,683.4 / 2,516.7 / 2,346.8 tok/s`**（`32K` 下相较 `1× V100` 实现 **`2.01×` 超线性扩展**）。
- **双卡 NVLink 分片 `DFlash-2` 草稿模型 + 共享分片 LM Head**：
  - 在 **同步双 GPU CUDA Graph** 内对 `w_fc`、全部 5 层 `DFlash-2`、KV 缓存及零栅栏 NVLink Top-K + LSE 合并进行分片执行。
  - 直接共享目标模型的分片 `d_output_head`（`[101024, 101024]`），将草稿生成延迟降低 **`-37% 至 -43%`**（`6.33 ms → 3.62–3.97 ms/round`）。
  - 消除 Rank 0 上重复的完整输出头（GPU 0 节省 **`-1.0 GiB` 显存**；双卡对称占用 `9,780 / 9,668 MiB`）。
- **多 CTA `LL16-F16` + 均衡 `VTQ-QP` Split-K（`SK=2`）+ 无损 AVX2 `T=0.7` 校验**：
  - Volta 原生 10-bit `FP16x2`（`±65504` 限幅）多 CTA 融合 AllReduce，搭配确定性自复位 `Tp2RowBar`（`r0r1_mm=0` 逐比特精确、零 `cudaMemset`、CUDA Graph 安全）。
  - 新增 `VoltaSplitKScratch::kMaxRows = 20480` 与均衡 `(s * nb) / S` Split-K（默认 `SK=2`）。
  - 在 `verify_specinfer_tree_sample` 中实现无损 AVX2 FMA Cephes `expf` 只读 `(max, Z)` 归约与惰性物化。
  - 将 `T=0.7` `DFlash-2` 最高提速 **`+40.2%`**（EN `structured`：`325.63 → 456.65 tok/s`；KO `structured`：`287.99 → 401.81 tok/s`）。
- **Dense 架构支持与多 GPU 转换器**：
  - 新增 Llama-3 平滑阶跃（smoothstep）RoPE 缩放（`rope.scaling.type="llama3"`）以及 Qwen 2.5/3 与 Llama-3 对话模板。
  - 内置规划器预设：`gemma4-12b`、`gemma4-31b`、`qwen3-32b`、`llama3-70b` 和 `muse-glimmer-30b`。
  - 新增多 GPU 标准注意力 `VTQ`/`FITQ` 转换脚本（`tools/vtq128/convert_hf_dense_vtq.py`）以及原生 `sparkDash` `"items"[0]` JSON 加载。
  - 自动发现 cuBLAS（`VXD_CUDATOOLKIT_LIBDIR` + `BUILD_RPATH`）。
  - 测试套件扩展至 **`vxd-host-tests` 11/11 PASS** 与 **`vxd kcheck --devices 4,5` 45/45 PASS（`0 failures`）**。

</details>

<details>
<summary><b><code>v0.1.2</code> 服务端/工具/视觉加固与多 NUMA 亮点</b></summary>

- **Muse-Glimmer 1.5 推理链与 ATEM OpenAI 工具调用**：
  - 在 `vxd serve` 与 `vxd run` 中全面启用 `MuseStreamParser`（`to=self`/`to=user`/`to=commentary`/`to=<tool>`），彻底消除思考过程与头部标记泄漏。
  - 完整支持 ATEM `<atem:function_calls>` OpenAI 工具调用（`tools`、`tool_choice`、`role: "tool"`、流式与非流式 `tool_calls`、`finish_reason: "tool_calls"`）。
- **HTTP 服务端加固与完整 OpenAI 规范**：
  - 所有路由（含 `/chat/completions`）均支持 `--api-key` 鉴权；HTTP 图像默认仅允许 `data:` URI（本地图像需显式开启 `--allow-local-images`）；新增 `stbi_info_from_memory` PNG 炸弹防护及仅限 localhost 的 CORS。
  - 配备 30 s 套接字超时、最高 64 并发且支持优雅回收关闭、`poll()` + IPv6 `getaddrinfo()`、`Expect: 100-continue` 以及严格的 `Content-Length`/chunked 传输编码校验。
  - 支持 `HEAD /health`、`GET /v1/models/{id}`、`POST /v1/completions`、`include_usage`，并将 `vxd serve` 默认设为无损（`0.0 / 0.0`）。
  - 完整支持 OpenAI 采样器（`top_p`、`top_k`、`min_p`、惩罚项、`logit_bias`）并升级 Web Playground（支持 API key、停止按钮、`auto` 推理强度）。
- **分词器、JSON Schema 语法与 SpecInfer**：
  - 实现 `O(L log L)` BPE、符合 RFC 3629 的 UTF-8 `U+FFFD` `StreamDecoder` 与 `json_escape()`，以及代理对（surrogate-pair）解码。
  - 增强 `JsonSchemaGrammar`（支持 256B+ 键名、`enum`/`const`/nullable/`$ref`/`anyOf` 及递归/缓存上限），修复 `T > 0` 语法约束 SpecInfer，并支持共享目标桶 EWMA 持久化。
- **多 NUMA CPU 卸载、WDDM/NVML 规划器与安全性**：
  - 修复 `num_threads < numa_nodes` 时的 `CpuFfnPool` 条带钳位（`vxd kcheck` **22/22 PASS**）并增加 `FITQ_T2/T2P5/T3` AVX2 `kBiasInt <= 30` 保护。
  - 移除重复的 WDDM `-1024 MiB` 扣减，新增 NVML PCI Bus ID 匹配、`--vram-margin-mb` 与 `mmproj` 显存预留。
  - 加强严格的越界（OOB）检查、`ev_embd_raw_copied` 同步以及 Windows UTF-8 命令行参数支持。

</details>

<details>
<summary><b><code>v0.1.1</code> 核函数优化亮点</b></summary>

- **专用核函数 `k_flash_tree_attention_d128`**：SMEM 从 `18.5 KiB` 降至 `4.7 KiB`，结合 `o_acc[4]`、Volta SFU `__expf` 与无分支 SWA 环形回绕 → Decode/Tree FlashAttention 提速 **`1.53×–1.65×`**。
- **104× 融合 `PostNorm + Residual + NextRMSNorm + FWHT-128/2×64`**：在全部 52 层与 FinalNorm 上将 `PostNorm+Res` 从 `0.94 ms` 压低至 **`0.015 ms/step`**。
- **Volta `sm_70` `SPLIT_K`（`2×SMs`）+ 零除法 SMEM-X `m16`**：将验证步耗时从 `39.68 ms` 缩短至 **`31.63 ms/step`（`-20.3%`）**。
- **双机制过度自信树校准（Dual-Regime Overconfidence Tree Calibration）**：采用幂律 `p^cal_exp` 与 Root/Step-1 宽分支打包以优化散文类生成，同时在高命中领域保持长链优势（100% 无损）。

</details>

---

<a id="multi-gpu-tp2--tp4-extreme-collectives--6-topology-benchmarks-v016"></a>

## 多卡 TP=2 与 TP=4 极限集合通信及六拓扑基准测试（`v0.1.6`）

`v0.1.6` 将整套张量并行运行时（`DualRankExecutor`、`Tp2Impl`、`DFlashDrafter::Tp2Impl`、`DensePlanner`、`vxd serve`、`vxd kcheck`）泛化至 **`W ∈ {2, 4}`**，全面覆盖 **NVLink**、**PCIe P2P（`PIX`）**与 **非 P2P PCIe（`NODE`/Host）**互联架构（`--devices d0,d1[,d2,d3]`，`--tp-link auto|p2p|pcie|host`）：

- **零栅栏 128-bit NVLink `LL16` + 数据包流水线化两阶段 `RS-AG LL16`（`W ∈ {2, 4}`）**：
  - 使用对齐的 16 字节易失性读写（`st/ld.volatile.global.v4.u32`，`6× FP16 + seq` 或 `3× FP32 + seq`），实现 **零 `MEMBAR.SYS` 与零标志位往返延迟（RTT）**，端到端融合 `PostNorm + Residual + LayerScalar + BF16 Tap + NextRMSNorm + FWHT` 以及数据包流水线化的两阶段 Reduce-Scatter → AllGather（两阶段之间 `0` 次 CTA 栅栏同步）。
  - 推动 **Muse-Glimmer-30B `NVLink 4-GPU`** 达到 **`739.30 tok/s`**（`T=0.0`，`E[τ]=12.14`，较带栅栏的 TORQ 提升 **`+48.7%`**）、纯 AR **`96.06 tok/s`**、`4K` 预填充 **`4,576.3 tok/s`**，以及 `C=16` 下 **`1,093.00 tok/s`**（`DFlash-2` 草稿耗时由 `124.2 → 58.9 ms`，提速 `2.11×`）。
- **CTA 分片两阶段 `RS-AG CTA-TORQ` + 两步批量 `RS-AG` 预填充（`PCIe 4-GPU PIX`）**：
  - 在目标解码与分片 `DFlash-2` 中均以两阶段 CTA 分片 Reduce-Scatter/AllGather（`owner = cta_id & 3`，将 PCIe 链路通信量减半 `2.0×`）替代 `3×` All-to-All PCIe 交换机拥塞，并结合面向 `TP=4` 预填充的两步流水线批量 `RS-AG`（`PCIe 4-GPU PIX` 提速 **`+79.7%`**，`544 → 978.5 tok/s`）。
  - 将 **`PCIe 4-GPU PIX`** `structured_c1` 从初始 `215.72 → 427.44 tok/s`（**`+98.1%`**），并将 `Llama-3.3-70B` PCIe 4-GPU 纯 AR 提升至 **`40.34 tok/s`**（达到 `NVLink 4-GPU` `42.61 tok/s` 的 **94.7%**！）。
- **零 CPU 跨卡 DMA 与 AVX2-F16C `HostBulkReducePool`（`非 P2P PCIe NODE / Host`）**：
  - 在非 P2P 双卡 PCIe `NODE` 系统上通过直接跨 GPU 锁页 DMA 消除 CPU 主机中转瓶颈（在 `2× V100-16GB NODE` 上实现 **`1,662.1 / 1,593.5 / 1,470.7 tok/s`** 的 `4K/16K/32K` 预填充——媲美 `PCIe 2-GPU PIX` 的 `1,661.2 tok/s`！），并为 `4-GPU Host` 提供多线程 AVX2+F16C 归约。
- **流水线化令牌环全量 Logits D2H（`world > 2`，`T > 0` 与语法引导）**：
  - 消除 4 路并发 PCIe 交换机/根复合体 DMA 仲裁抖动（将 `12.9–16.8 MB` FP32 词表分片的单轮耗时由 `13.6–17.3 ms` 压低至 `~1.1 ms`），同时将 rank `r` 的 `std::memcpy` 与 rank `r+1` 的 D2H 传输重叠执行（TP=2 保持并行）。
  - 在全领域将 `NVLink 4-GPU` `T=0.7` 与 `json_guided_c1` 加速 **`+40.1% 至 +53.2%`**（`EN structured T=0.7`：`411.68 → 600.99 tok/s`，`EN json_guided T=0.0`：`235.58 → 339.90 tok/s`），将 `PCIe 4-GPU PIX` 加速 **`+18.5% 至 +29.9%`**。
- **全 5 种硬件拓扑验证通过**：`vxd-host-tests`（`12/12` MSVC `/W4 /WX`、`12/12` Linux Host `-Werror`、`14/14` Linux CUDA `-Werror`）以及 `vxd kcheck` 在 `NVLink 4-GPU`、`NVLink 2-GPU`、`PCIe 4-GPU PIX`、`PCIe 2-GPU PIX`、`PCIe 4-GPU Host` 和 `PCIe 2-GPU NODE` 上全部 **0 failures**。

### 1. 六拓扑扩展矩阵 — `Muse-Glimmer-1.5-30B VTQ_T4` + `DFlash-2`（100% 全显存，Best-of-3，无损 `--no-relax`）

所有测试均使用 **`sparkDash` EN + `sparkDash-KO`**、`256`-token 解码（`reps=3`，不含预热，`--no-relax`），纯预填充通过 `vxd vx-prefill` 测得，硬件为 **`Tesla V100-SXM2-16GB`（`300 W` TDP）**。

| 拓扑 · 互联协议 | 纯预填充（`4K / 16K / 32K`） | 纯 AR（`EN / KO`） | `DFlash-2` `T=0.0` EN（`Struct / Code / Prose / JSON / Guided`） | `DFlash-2` `T=0.7` EN（`Struct / Code / Prose / JSON / Guided`） | `DFlash-2` `T=0.0` KO（`Struct / Code / Prose / JSON / Guided`） | `C=16` 批处理 `DFlash-2`（`Struct / Code`） |
| :--- | ---: | :---: | :--- | :--- | :--- | ---: |
| **`1× V100-16GB`** *（基线）* | `1,462.8 / 1,327.7 / 1,168.2` | `39.70` | `362.92 / 260.21 / 96.94 / 156.39 / 149.36` | — | `359.35 / 247.76 / 63.53 / 182.70 / 179.79` | — |
| **`PCIe 2-GPU NODE`** *（非 P2P `Host-TORQ`）* | `1,662.1 / 1,593.5 / 1,470.7` | `59.75 / 56.61` | `352.20` (`12.14`) / `214.69` (`6.89`) / `125.03` (`3.75`) / `230.03` (`7.73`) / `186.73` (`6.71`) | `351.82` (`15.00`) / `184.15` (`6.71`) / `103.89` (`3.36`) / `183.21` (`7.08`) / `217.49` (`9.81`) | `300.68` (`10.20`) / `201.16` (`6.71`) / `81.86` (`2.43`) / `185.00` (`5.93`) / `215.08` (`8.50`) | `526.84 / 486.40 tok/s` |
| **`PCIe 2-GPU PIX`** *（`PCIe-P2P-TORQ-F16`）* | `1,661.2 / 1,589.2 / 1,518.3` | `60.71 / 60.18` | `383.50` (`12.14`) / `259.95` (`7.97`) / `138.94` (`3.81`) / `259.98` (`7.97`) / `199.52` (`6.71`) | `383.54` (`15.00`) / `206.70` (`6.89`) / `118.22` (`3.49`) / `210.21` (`7.73`) / `238.03` (`9.81`) | `337.31` (`10.20`) / `217.39` (`6.38`) / `89.37` (`2.38`) / `209.02` (`5.93`) / `233.98` (`8.23`) | `620.89 / 569.52 tok/s` |
| **`NVLink 2-GPU`** *（`NVLink-LL16-F16`）* | `2,690.2 / 2,506.7 / 2,331.5` | `63.28 / 62.74` | `456.54` (`12.14`) / `288.75` (`7.50`) / `162.11` (`4.25`) / `290.29` (`7.73`) / `243.19` (`7.29`) | `455.73` (`15.00`) / `257.85` (`7.50`) / `145.81` (`3.70`) / `242.90` (`7.29`) / `287.51` (`10.20`) | `480.87` (`12.75`) / `241.46` (`6.07`) / `105.87` (`2.41`) / `249.98` (`6.22`) / `278.22` (`8.23`) | `783.61 / 722.72 tok/s` |
| **`PCIe 4-GPU Host`** *（非 P2P `Host-TORQ`）* | `247.4 / 247.2 / —` | `73.71` | `344.00` (`12.14`) / `218.15` (`6.89`) / `127.86` (`3.81`) / `230.45` (`7.73`) / `159.17` (`6.38`) | — | — | — |
| **`PCIe 4-GPU PIX`** *（`PCIe-P2P-TORQ-F16` + `RS-AG`）* | `978.5 / 965.8 / 953.2` | `78.85 / 78.13` | `427.44` (`12.14`) / `269.85` (`7.97`) / `150.18` (`3.75`) / `264.20` (`7.73`) / **`222.84`** (`7.08`) | **`392.59`** (`15.00`) / **`251.65`** (`9.11`) / **`131.69`** (`3.49`) / **`221.04`** (`7.50`) / **`257.81`** (`10.20`) | `377.75` (`10.20`) / `231.60` (`6.22`) / `108.20` (`2.55`) / `229.21` (`5.93`) / **`245.47`** (`7.97`) | **`648.38 / 600.81 tok/s`** |
| **`NVLink 4-GPU`** *（`NVLink-LL16-F16` + `RS-AG`）* | **`4,576.3 / 4,294.5 / 3,607.7`** | **`96.06 / 95.06`** | **`739.30`** (`12.14`) / **`424.98`** (`7.29`) / **`220.95`** (`4.05`) / **`419.34`** (`7.50`) / **`339.90`** (`7.29`) | **`600.99`** (`15.00`) / **`298.59`** (`5.80`) / **`191.27`** (`3.45`) / **`335.80`** (`7.29`) / **`361.23`** (`9.44`) | **`665.08`** (`11.09`) / **`366.13`** (`6.54`) / **`159.21`** (`2.87`) / **`392.77`** (`7.50`) / **`352.49`** (`7.73`) | **`1,093.00 / 970.31 tok/s`** |

- **`NVLink 4-GPU` KO `T=0.7`（`Muse-30B + DFlash-2`，无损）**：Struct **`533.70`**（`11.09`）、Code **`410.43`**（`8.50`）、Prose **`136.67`**（`2.36`）、自由 JSON **`357.48`**（`7.29`）、语法引导 JSON **`413.73 tok/s`**（`11.09`）。
- **`PCIe 4-GPU PIX` KO `T=0.7`（`Muse-30B + DFlash-2`，无损）**：Struct **`335.21`**（`11.09`）、Code **`247.41`**（`8.23`）、Prose **`93.38`**（`2.58`）、自由 JSON **`218.40`**（`7.08`）、语法引导 JSON **`276.72 tok/s`**（`11.09`）。
- *注*：`NVLink 4-GPU`（`1× V100` vs `4× V100`）实现 **`3.13×`** 纯预填充（`4K`）、`32K` 下 **`3.09×`**、纯 AR **`2.42×`** 以及单路 `DFlash-2` **`2.04×`**（`362.92 → 739.30 tok/s`）。

### 2. 多模型 TP=4 / TP=2 全显存矩阵 — `Llama-3.3-70B`、`Qwen3-32B`、`Gemma-4-31B`（`VTQ_T4`，Best-of-3，无损 `--no-relax`）

在 `4× V100-16GB` 上，**`Llama-3.3-70B-Instruct VTQ_T4`（`33.89 GiB`）+ `Llama-3.2-1B` Companion + `16K–36K` `INT8` KV** 可 **100% 装入显存（`10.8–12.3 GiB/GPU`，`0%` CPU 卸载）**——单路无损达到 **`224.14 tok/s`**（`T=0.0`）/ **`188.84 tok/s`**（`T=0.7`），在 `C=16`（`131K` 分页 KV 池）下达到 **`457.98 tok/s`**！

| 模型（`VTQ_T4`）· 拓扑 · 草稿模型 | 纯预填充（`4K / 16K / 32K`） | 纯 AR（`EN / KO`） | 温度 | EN `structured` | EN `code` | EN `prose` | EN `json` *（自由）* | EN `json_guided` *（Schema）* | KO `structured` | KO `code` | KO `prose` | KO `json` *（自由）* | KO `json_guided` *（Schema）* |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Llama-3.3-70B `VTQ_T4`**<br>`NVLink 4-GPU` · `1B Companion` | **`1,850.9 / 1,311.9 / 897.7`** | **`42.61 / 41.16`** | `T=0.0`<br>`T=0.7` | **`224.14`** (`12.75`)<br>**`188.84`** (`12.14`) | **`158.89`** (`9.44`)<br>**`136.68`** (`8.79`) | **`111.08`** (`4.90`)<br>**`98.63`** (`4.64`) | **`164.53`** (`8.79`)<br>**`146.37`** (`9.44`) | **`142.79`** (`8.79`)<br>**`131.40`** (`8.79`) | **`154.62`** (`5.57`)<br>**`134.47`** (`5.57`) | **`173.61`** (`10.30`)<br>**`156.59`** (`10.84`) | **`74.65`** (`2.87`)<br>**`66.79`** (`2.71`) | **`167.96`** (`9.44`)<br>**`134.22`** (`8.50`) | **`166.93`** (`11.09`)<br>**`133.29`** (`9.81`) |
| **Llama-3.3-70B `VTQ_T4`**<br>`PCIe 4-GPU PIX` · `1B Companion` | `484.4 / 458.1 / 427.2` | `40.34 / 40.35` | `T=0.0`<br>`T=0.7` | **`164.74`** (`12.14`)<br>**`145.58`** (`12.14`) | **`119.55`** (`8.50`)<br>**`110.47`** (`9.11`) | **`87.91`** (`4.81`)<br>**`80.04`** (`4.64`) | **`116.11`** (`7.50`)<br>**`114.10`** (`8.23`) | **`108.23`** (`7.97`)<br>**`110.75`** (`9.11`) | **`111.50`** (`4.88`)<br>**`109.76`** (`5.57`) | **`128.17`** (`9.81`)<br>**`109.39`** (`7.72`) | **`62.82`** (`3.11`)<br>**`56.79`** (`3.00`) | **`122.99`** (`9.11`)<br>**`112.50`** (`8.79`) | **`117.93`** (`9.44`)<br>**`107.31`** (`9.11`) |
| **Qwen3-32B `VTQ_T4`**<br>`NVLink 4-GPU` · `DFlash` | **`3,684.8 / 2,130.4 / 1,445.0`** | **`89.74 / 85.03`** | `T=0.0`<br>`T=0.7` | **`604.58`** (`10.62`)<br>**`495.26`** (`11.09`) | **`482.24`** (`8.50`)<br>**`380.77`** (`8.34`) | **`243.93`** (`3.75`)<br>**`181.28`** (`3.04`) | **`352.66`** (`6.22`)<br>**`328.41`** (`6.89`) | **`274.44`** (`5.54`)<br>**`242.07`** (`5.20`) | **`532.56`** (`9.44`)<br>**`514.31`** (`11.59`) | **`476.52`** (`8.50`)<br>**`319.26`** (`6.89`) | **`177.01`** (`3.11`)<br>**`136.77`** (`2.32`) | **`374.62`** (`6.71`)<br>**`308.78`** (`6.71`) | **`285.71`** (`6.07`)<br>**`324.21`** (`7.97`) |
| **Qwen3-32B `VTQ_T4`**<br>`NVLink 2-GPU` · `DFlash` | `2,062.8 / 1,513.9 / 1,119.2` | `57.67 / 56.83` | `T=0.0`<br>`T=0.7` | `373.17` (`10.62`)<br>`330.24` (`10.62`) | `233.34` (`6.38`)<br>`219.02` (`7.08`) | `152.78` (`3.64`)<br>`116.06` (`3.00`) | `212.72` (`5.93`)<br>`223.29` (`7.08`) | `180.33` (`5.10`)<br>`161.96` (`5.00`) | — | — | — | — | — |
| **Qwen3-32B `VTQ_T4`**<br>`PCIe 4-GPU PIX` · `DFlash` | `969.6 / 889.2 / —` | `75.42 / 73.97` | `T=0.0`<br>`T=0.7` | `352.38` (`10.62`)<br>`297.28` (`10.20`) | `267.62` (`7.73`)<br>`213.00` (`7.08`) | `157.31` (`3.59`)<br>`118.89` (`2.97`) | `203.59` (`5.67`)<br>`182.51` (`6.07`) | `194.17` (`5.00`)<br>`149.67` (`4.64`) | — | — | — | — | — |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`NVLink 4-GPU` · `DFlash` | **`3,715.5 / 2,925.6 / 2,105.9`** | **`84.21 / 82.67`** | `T=0.0`<br>`T=0.7` | **`650.13`** (`12.75`)<br>**`497.93`** (`13.42`) | **`365.87`** (`7.29`)<br>**`316.66`** (`8.50`) | **`213.06`** (`3.54`)<br>**`159.62`** (`3.15`) | **`330.09`** (`6.38`)<br>**`256.40`** (`6.38`) | **`312.61`** (`7.29`)<br>**`232.19`** (`6.54`) | **`719.40`** (`14.17`)<br>**`507.29`** (`14.17`) | **`486.73`** (`9.44`)<br>**`383.43`** (`10.20`) | **`132.58`** (`2.30`)<br>**`106.43`** (`1.99`) | **`347.50`** (`6.71`)<br>**`251.27`** (`6.38`) | **`301.19`** (`6.54`)<br>**`249.29`** (`7.50`) |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`NVLink 2-GPU` · `DFlash` | `2,149.7 / 1,756.4 / 1,426.4` | `55.99 / 55.29` | `T=0.0`<br>`T=0.7` | `425.78` (`12.75`)<br>`357.63` (`13.42`) | `229.31` (`6.71`)<br>`226.63` (`8.23`) | `142.38` (`3.49`)<br>`109.78` (`3.07`) | `208.20` (`5.93`)<br>`175.68` (`6.22`) | `219.45` (`6.89`)<br>`176.86` (`6.38`) | — | — | — | — | — |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`PCIe 4-GPU PIX` · `DFlash` | `982.5 / 930.7 / —` | `71.39 / 70.28` | `T=0.0`<br>`T=0.7` | `397.73` (`12.75`)<br>`332.48` (`13.42`) | `236.98` (`7.73`)<br>`210.01` (`8.23`) | `147.70` (`3.59`)<br>`106.51` (`3.00`) | `211.42` (`6.22`)<br>`169.45` (`6.38`) | `209.90` (`6.54`)<br>`167.53` (`6.38`) | — | — | — | — | — |

- **`Llama-3.3-70B VTQ_T4` `C=16` 连续批处理（`131K` 分页 `INT8` KV，`100%` 全显存，`T=0.0`）**：
  - **`NVLink 4-GPU`**：`code_c16` **`457.98 tok/s`**（`28.62/user`，`ITL 35.07 ms`，纯 AR 的 **`10.75×`**），`structured_c16` **`308.00 tok/s`**（`19.25/user`，`ITL 30.15 ms`）。
  - **`PCIe 4-GPU PIX`**：`code_c16` **`309.06 tok/s`**（`19.32/user`，`ITL 51.97 ms`），`structured_c16` **`219.45 tok/s`**（`13.72/user`，`ITL 38.46 ms`）。

---

<a id="multi-model-dense-optimization--real-silicon-benchmarks-v015"></a>

## 多模型 Dense 优化与真机基准测试（`v0.1.5`）

`v0.1.5` 在 `1× V100-SXM2-16GB (300 W)`、`1× V100-PCIE-32GB (250 W)` 及 `2× V100-SXM2-16GB (TP=2, PCIe Host-LL8)` 上，为 **Gemma-4（`12B-it` / `31B-it`）**、**Qwen3-32B** 与 **Llama-3.3-70B** 带来完整的 Volta `sm_70` 核函数、显存池（VRAM-arena）与投机解码对等支持：

- **零溢出原生 Volta `m8n8k4` 大维度 FlashPrefill（`HEAD_DIM=256/512`，`STACK: 0, LOCAL: 0`）+ 解锁 Gemma-4 打包 `QKV` 预填充**：
  - 将 `32K` 纯预填充在 Gemma-4 12B 上加速 **`3.30×`**（`562.1 → 1,857.5 tok/s`），在 Gemma-4 31B 上加速 **`3.75×`**（`181.2 → 679.9 tok/s`）。
- **零 SMEM `k_qkv_prep_fast<128/256/512>` + 快速寄存器 Tree/Batch 注意力 + 逐比特精确融合 `AttnOut → VTQ 2×64 FWHT` + 快速 `VTQ_T3/T3P5` 3-bit Nibble 解码器**：
  - 在寄存器内统一完成 `k_eq_v`、`v_norm`、比例 RoPE 及 Llama-3 smoothstep RoPE，将 `VTQ_T3/T3P5` 纯 AR 解码提升 **`+5.2% 至 +8.9%`**。
- **统一 DFlash v1 GPU Top-16 候选生成（`STACK: 0`）+ 边际相关性下限 + 多线程零写入 AVX2 `T=0.7` 批量校验**：
  - 在 Gemma-4 12B/31B 与 Qwen3-32B 上将无损 `T=0.7` DFlash 吞吐提升 **`+24% 至 +98.6%`**，并将 Gemma-4 12B `C=16 T=0.7` 批处理服务吞吐从 `601.50 → 793.01 tok/s`（**`+31.8%`**）。
- **单块零 VMM 碎片 `DeviceArena` / `Tp2DeviceArena` + 弹性 `d_w_full_f16` 临时缓冲区 + Companion Rank-0 显存预算 + 实时 `cudaMemGetInfo` 钳位**：
  - 回收 **`524–650+ MiB`** 逐层 CUDA 2 MiB VMM 对齐浪费——彻底解决 Gemma-4 31B、Qwen3-32B 与 Llama-3.3-70B 的 32K `--kv-q8` OOM，修复 Llama-70B+1B `8K --kv-q8` OOM，并使 **Llama-3.3-70B `VTQ_T3` + `Llama-3.2-1B` Companion 在 `2× V100-16GB` 上实现 100% 全显存运行（`15.8 / 14.8 GiB`）**。
- **Volta 分块感知无偏 EMA 比值 Companion 投机（`K ∈ {5,6,7,10,12,14,15}`）**：
  - 消除 `Llama-3.3-70B + 1B` 上的 Jensen 向下偏差与 `M=9` 双趟断崖，将无损 Companion 解码提升 **`+51.7%`**（`T=0.0`：`55.51 → 84.19 tok/s`）与 **`+68.5%`**（`T=0.7`：`46.74 → 78.75 tok/s`）。
- **自动 `TP=2` 互联安全机制（`NativeAtomicSupported` + 缓存式 150 ms 双向 `LL16` 探测 + 提前退出超时保护）**：
  - 防止非 NVLink 双卡主机出现多 SM PCIe `NODE` 自旋等待死锁（`0 ms` 自动回退至 `Host-LL8`），同时在 NVLink 架构上完整保留 `NVLink/P2P-LL16` 性能。

### 1. 控温纯预填充（`vxd vx-prefill`，`32K` ctx，Best-of-3，`v0.1.4` vs `v0.1.5`）

| 模型与精度档位 | 硬件与拓扑 | KV 缓存 | `v0.1.4`（`4K / 16K / 32K`） | **`v0.1.5`（`4K / 16K / 32K`）** | 提升 / 修复 |
| :--- | :--- | :---: | ---: | ---: | :--- |
| **Gemma-4 12B-it** (`VTQ_T4`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | `1,889.3 / 970.0 / 562.1` | **`2,916.2 / 2,323.0 / 1,857.5 tok/s`** | **`+54.4% / +139.5% / +230.5%`（`3.30×`）** |
| **Gemma-4 31B-it** (`VTQ_T3P5`) | `1× V100-SXM2-16GB` (`300 W`) | `Q4-FWHT` | `643.2 / 308.2 / 181.2` | **`1,034.8 / 838.1 / 679.9 tok/s`** | **`+60.9% / +171.9% / +275.2%`（`3.75×`）** |
| **Gemma-4 31B-it** (`VTQ_T3P5`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | *OOM* | **`959.8 / 788.2 / 644.6 tok/s`** | **修复 32K Q8 OOM + 完整 `HMMA.884`** |
| **Qwen3-32B** (`VTQ_T3`) | `1× V100-SXM2-16GB` (`300 W`) | `Q4-FWHT` | `982.5 / 695.7 / 497.9` | **`984.7 / 697.7 / 498.4 tok/s`** | **`-540 MiB` 显存（`16,059 → 15,519 MiB`）** |
| **Qwen3-32B** (`VTQ_T3`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | *OOM* | **`764.2`（4K）/ `585.0`（16K）`tok/s`** | **修复 32K Q8 三路混合 OOM** |
| **Llama-3.3-70B** (`VTQ_T3`) | `1× V100-PCIE-32GB` (`250 W`) | `Q4-FWHT` | `510.1 / 408.7 / 309.8` | **`507.4 / 409.4 / 319.2 tok/s`** | **32K 下 `+3.0%`，节省 `-186 MiB` 显存** |
| **Llama-3.3-70B** (`VTQ_T3`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | *OOM* | **`391.2 tok/s`** *（4K 三路混合）* | **修复 32K Q8 三路混合 OOM** |
| **Gemma-4 31B-it** (`VTQ_T4`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | — | **`1,068.5 / 875.8 / 710.7 tok/s`** | `100%` 全显存（`20.8 / 32 GiB`） |
| **Qwen3-32B** (`VTQ_T4`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | — | **`1,031.6 / 753.0 / 555.2 tok/s`** | `100%` 全显存（`22.2 / 32 GiB`） |
| **Gemma-4 31B-it** (`VTQ_T4`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `INT8` (`Q8`) | — | **`1,165.0 / 1,031.7 / 895.2 tok/s`** | 对称 `10.9 / 10.9 GiB`，较 `1× 32GB` **`+26.0%`** |
| **Qwen3-32B** (`VTQ_T4`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `INT8` (`Q8`) | — | **`1,143.1 / 941.7 / 736.8 tok/s`** | 对称 `11.6 / 11.6 GiB`，较 `1× 32GB` **`+32.7%`** |
| **Llama-3.3-70B** (`VTQ_T3`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `Q4-FWHT` | — | **`540.9 / 469.2 / 397.5 tok/s`** | 对称 `15.8 / 15.8 GiB`，较 `1× 32GB` **`+24.5%`** |

### 2. 无损投机解码 A/B 对比（`v0.1.4` → `v0.1.5`，`sparkDash` EN + `sparkDash-KO`，Best-of-3，`--no-relax`）

所有数据均为 **100% 无损（`--no-relax`）**，在 `192`-token 生成长度下报告 **`tok/s`（`E[τ]`）**（`json_c1` = 自由 JSON，`json_guided_c1` = JSON Schema 语法引导）。

| 模型 · 硬件 · 草稿模型 | AR（`M=1`，code/prose） | 温度 | EN `structured` | EN `code` | EN `prose` | EN `json` *（自由）* | EN `json_guided` *（Schema）* | KO `structured` | KO `code` | KO `prose` | KO `json` *（自由）* | KO `json_guided` *（Schema）* |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma-4 12B `VTQ_T4`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | **`75.54 / 75.93`**<br>*(v0.1.4: 73.6/71.0)* | `T=0.0` | **`507.94`** (`11.24`)<br>*+5.4%* | **`393.09`** (`8.68`)<br>*+2.6%* | **`177.25`** (`3.35`)<br>***+24.7%*** | **`245.57`** (`5.31`)<br>*+8.0%* | **`245.17`** (`5.62`)<br>***+39.5%*** | **`498.29`** (`11.24`)<br>*+6.5%* | **`419.38`** (`9.10`)<br>***+16.8%*** | **`124.18`** (`2.36`)<br>***+43.7%*** | **`259.90`** (`5.46`)<br>*+11.8%* | **`286.61`** (`7.64`)<br>***+41.7%*** |
| **Gemma-4 12B `VTQ_T4`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | *（同上）* | `T=0.7` | **`388.05`** (`10.61`)<br>***+39.4%*** | **`326.75`** (`9.10`)<br>***+38.9%*** | **`148.50`** (`3.18`)<br>***+79.7%*** | **`224.59`** (`5.62`)<br>***+51.8%*** | **`215.07`** (`6.16`)<br>***+80.2%*** | **`407.36`** (`11.24`)<br>***+47.2%*** | **`319.82`** (`8.30`)<br>***+38.6%*** | **`102.19`** (`2.20`)<br>***+98.6%*** | **`200.06`** (`5.16`)<br>***+42.7%*** | **`209.95`** (`6.16`)<br>***+66.3%*** |
| **Gemma-4 31B `VTQ_T3P5`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | **`33.10 / 30.61`**<br>*(v0.1.4: 30.4/28.3)* | `T=0.0` | **`253.68`** (`13.64`)<br>*+5.2%* | **`139.57`** (`7.07`)<br>*+9.3%* | **`78.61`** (`3.41`)<br>***+39.0%*** | **`114.01`** (`5.97`)<br>*-0.3%* | **`131.87`** (`6.82`)<br>***+16.9%*** | **`245.29`** (`13.64`)<br>*+5.9%* | **`175.33`** (`9.55`)<br>*-2.5%* | **`56.86`** (`2.62`)<br>***+49.8%*** | **`124.62`** (`6.59`)<br>*+11.4%* | **`124.81`** (`6.37`)<br>***+20.7%*** |
| **Gemma-4 31B `VTQ_T3P5`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | *（同上）* | `T=0.7` | **`228.29`** (`13.64`)<br>***+37.0%*** | **`125.51`** (`7.35`)<br>*-3.9%* | **`62.86`** (`2.98`)<br>***+40.2%*** | **`105.52`** (`5.97`)<br>***+15.6%*** | **`113.61`** (`6.82`)<br>***+35.2%*** | **`228.27`** (`13.64`)<br>***+23.9%*** | **`159.84`** (`10.05`)<br>*+12.1%* | **`49.28`** (`2.36`)<br>***+70.5%*** | **`108.24`** (`6.37`)<br>*+12.8%* | **`116.60`** (`7.07`)<br>***+25.5%*** |
| **Qwen3-32B `VTQ_T3`**<br>`1× V100-16GB` · `DFlash` (`4K Q8`) | **`34.74 / 32.52`**<br>*(v0.1.4: 33.0/30.8)* | `T=0.0` | **`207.73`** (`11.24`)<br>*+2.1%* | **`156.24`** (`7.35`)<br>***+22.4%*** | **`81.97`** (`3.47`)<br>***+43.3%*** | **`113.65`** (`5.62`)<br>***+19.3%*** | **`99.46`** (`4.66`)<br>***+24.0%*** | **`202.88`** (`10.61`)<br>***+23.6%*** | **`157.05`** (`7.96`)<br>***+27.1%*** | **`57.49`** (`2.65`)<br>***+41.9%*** | **`132.90`** (`6.82`)<br>*+13.4%* | **`137.22`** (`7.07`)<br>***+18.3%*** |
| **Qwen3-32B `VTQ_T3`**<br>`1× V100-16GB` · `DFlash` (`4K Q8`) | *（同上）* | `T=0.7` | **`195.12`** (`10.61`)<br>***+24.7%*** | **`137.38`** (`7.35`)<br>***+32.9%*** | **`66.96`** (`3.13`)<br>***+48.4%*** | **`111.22`** (`6.37`)<br>***+20.1%*** | **`100.12`** (`5.79`)<br>*+8.9%* | **`171.90`** (`10.05`)<br>*+10.0%* | **`145.03`** (`8.30`)<br>***+31.3%*** | **`55.86`** (`2.62`)<br>***+63.4%*** | **`121.98`** (`7.35`)<br>***+22.2%*** | **`139.93`** (`7.96`)<br>***+41.7%*** |
| **Llama-3.3-70B `VTQ_T3`**<br>`1× V100-32GB` · `1B Companion` (`4K Q4`) | **`15.30 / 13.32`**<br>*(v0.1.4: 14.9/13.1)* | `T=0.0` | **`84.19`** (`10.05`)<br>***+51.7%*** | **`58.39`** (`6.28`)<br>***+23.8%*** | **`35.90`** (`3.60`)<br>*+12.9%* | **`46.81`** (`5.79`)<br>*+11.3%* | **`59.31`** (`8.68`)<br>***+23.3%*** | **`59.71`** (`7.80`)<br>***+63.4%*** | **`47.13`** (`5.31`)<br>*+12.3%* | **`23.47`** (`2.51`)<br>***+29.0%*** | **`55.99`** (`7.96`)<br>*+8.1%* | **`65.21`** (`10.05`)<br>***+45.9%*** |
| **Llama-3.3-70B `VTQ_T3`**<br>`1× V100-32GB` · `1B Companion` (`4K Q4`) | *（同上）* | `T=0.7` | **`78.75`** (`11.94`)<br>***+68.5%*** | **`47.03`** (`6.71`)<br>***+17.9%*** | **`27.94`** (`3.54`)<br>*81°C 稳态* | **`47.76`** (`6.59`)<br>*+5.1%* | **`55.38`** (`8.30`)<br>***+20.1%*** | **`45.97`** (`6.50`)<br>*+15.0%* | **`33.84`** (`4.15`)<br>*+5.6%* | **`21.91`** (`2.42`)<br>*+12.6%* | **`51.36`** (`7.64`)<br>*+7.3%* | **`48.62`** (`7.64`)<br>*+3.4%* |

- **Gemma-4 12B `C=16` 批处理 DFlash（`1× V100-16GB`，`2K Q8`，无损）**：
  - `T=0.0`：`structured_c16` **`956.07 tok/s`**（`59.75/u`，`E[τ]=1.98`，`ITL 33.47 ms`），`code_c16` **`821.65 tok/s`**（`51.35/u`，`E[τ]=1.91`）。
  - `T=0.7`：`structured_c16` **`793.01 tok/s`**（较 `v0.1.4` `601.50` **`+31.8%`**，`ITL 53.20 → 40.35 ms`），`code_c16` **`698.35 tok/s`**（较 `v0.1.4` `567.03` **`+23.2%`**）。
- **Llama-3.3-70B `8K --kv-q8` + `1B Companion` OOM 修复（`1× V100-32GB`，`code_c1`，`T=0.0`）**：`v0.1.4` *OOM* → `v0.1.5` **`68.69 tok/s`**（`E[τ]=8.47`，无损）。

### 3. `1× V100-PCIE-32GB` 与 `2× V100-SXM2-16GB (TP=2, PCIe Host-LL8)` 全显存矩阵（`v0.1.5`）

在配备 PCIe `NODE` 拓扑（无 NVLink — `vxd` 无需任何参数即可在 `0 ms` 内自动探测 `Host-LL8`）的 AMD EPYC 主机上实测。

即便通过 PCIe `Host-LL8`，`2× V100-16GB` 也能 100% 全显存运行（`0%` 卸载）**Gemma-4 31B `VTQ_T4`**、**Qwen3-32B `VTQ_T4`** 与 **Llama-3.3-70B `VTQ_T3` + `Llama-3.2-1B` Companion**：

| 模型 · 硬件与互联 | 显存 / GPU | AR（`code/prose`） | 温度 | EN `structured` | EN `code` | EN `prose` | EN `json` *（自由）* | EN `json_guided` *（Schema）* | KO `structured` | KO `code` | KO `prose` | KO `json` *（自由）* | KO `json_guided` *（Schema）* |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma-4 31B `VTQ_T4`**<br>`1× V100-PCIE-32GB` (`8K Q8`) | `21.2 GiB` | `31.73 / 28.31` | `T=0.0`<br>`T=0.7` | **`253.93`** (`13.64`)<br>**`211.68`** (`12.73`) | **`124.78`** (`6.59`)<br>**`113.20`** (`7.07`) | **`72.07`** (`3.98`)<br>**`58.12`** (`3.13`) | **`104.69`** (`5.79`)<br>**`94.56`** (`5.97`) | **`122.61`** (`6.59`)<br>**`106.89`** (`6.82`) | **`224.72`** (`13.64`)<br>**`209.03`** (`13.64`) | **`171.51`** (`9.55`)<br>**`180.80`** (`11.24`) | **`42.01`** (`2.17`)<br>**`41.48`** (`2.22`) | **`125.71`** (`6.82`)<br>**`118.03`** (`7.35`) | **`122.50`** (`6.82`)<br>**`114.64`** (`7.35`) |
| **Gemma-4 31B `VTQ_T4`**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8) | `12.1 / 10.8 GiB` | **`51.31 / 49.11`** | `T=0.0`<br>`T=0.7` | **`237.88`** (`13.64`)<br>**`206.27`** (`13.64`) | **`129.12`** (`6.59`)<br>**`116.13`** (`7.07`) | **`83.33`** (`3.35`)<br>**`68.18`** (`2.89`) | **`109.89`** (`5.62`)<br>**`97.65`** (`5.79`) | **`125.74`** (`5.62`)<br>**`113.02`** (`6.37`) | **`236.85`** (`13.64`)<br>**`214.28`** (`14.69`) | **`165.14`** (`8.68`)<br>**`161.00`** (`10.61`) | **`53.70`** (`2.17`)<br>**`53.21`** (`2.25`) | **`130.60`** (`6.82`)<br>**`113.23`** (`7.07`) | **`149.01`** (`7.07`)<br>**`117.97`** (`7.35`) |
| **Qwen3-32B `VTQ_T4`**<br>`1× V100-PCIE-32GB` (`8K Q8`) | `20.9 GiB` | `32.16 / 28.81` | `T=0.0`<br>`T=0.7` | **`226.88`** (`11.94`)<br>**`183.17`** (`10.61`) | **`150.13`** (`7.35`)<br>**`156.73`** (`9.10`) | **`84.08`** (`3.75`)<br>**`63.23`** (`3.29`) | **`99.15`** (`5.16`)<br>**`99.40`** (`5.97`) | **`107.28`** (`5.46`)<br>**`97.25`** (`5.46`) | **`201.15`** (`11.24`)<br>**`183.00`** (`11.24`) | **`166.02`** (`9.10`)<br>**`139.64`** (`7.96`) | **`52.69`** (`2.69`)<br>**`50.54`** (`2.65`) | **`118.39`** (`6.37`)<br>**`102.09`** (`5.97`) | **`100.16`** (`5.62`)<br>**`140.11`** (`9.10`) |
| **Qwen3-32B `VTQ_T4`**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8) | `12.1 / 10.3 GiB` | **`52.88 / 50.24`** | `T=0.0`<br>`T=0.7` | **`192.74`** (`7.64`)<br>**`174.13`** (`10.61`) | **`172.90`** (`8.68`)<br>**`153.70`** (`9.10`) | **`94.34`** (`3.75`)<br>**`73.66`** (`3.18`) | **`100.35`** (`5.03`)<br>**`101.75`** (`5.79`) | **`122.19`** (`5.16`)<br>**`87.77`** (`4.55`) | **`196.97`** (`10.05`)<br>**`171.46`** (`10.61`) | **`163.55`** (`8.30`)<br>**`148.62`** (`9.10`) | **`65.75`** (`2.69`)<br>**`60.64`** (`2.48`) | **`112.21`** (`5.62`)<br>**`108.42`** (`6.37`) | **`120.08`** (`5.31`)<br>**`115.73`** (`7.07`) |
| **Llama-3.3-70B `VTQ_T3` + 1B**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8, `4K Q4`) | **`15.8 / 14.8 GiB`** | **`26.10 / 24.23`** | `T=0.0`<br>`T=0.7` | **`84.05`** (`9.10`)<br>**`77.65`** (`8.68`) | **`59.37`** (`5.03`)<br>**`51.38`** (`4.66`) | **`43.10`** (`3.54`)<br>**`44.67`** (`3.98`) | **`53.87`** (`4.66`)<br>**`56.93`** (`5.16`) | **`61.05`** (`5.31`)<br>**`58.57`** (`5.46`) | **`84.75`** (`7.80`)<br>**`75.91`** (`6.50`) | **`50.35`** (`4.44`)<br>**`44.31`** (`4.06`) | **`35.98`** (`2.85`)<br>**`31.01`** (`2.51`) | **`59.59`** (`5.46`)<br>**`60.53`** (`5.62`) | **`63.57`** (`5.97`)<br>**`56.10`** (`5.31`) |

---

<a id="single-v100-16gb-full-vram-ledger"></a>

## 单卡 V100 16GB 全显存占用清单

将 `embed_tokens` 置于主机内存（`0.00 GiB` 显存，`O(1)` 查表）并将 32K KV 压缩为对称 `INT8`，即可让 **`All-VTQ_T4` + `DFlash-2`** 100% 装入 16 GB HBM2（`0%` 卸载）。

**`All-VTQ_T3P5`** 则额外留出充足余量，可同时将全部 **50/50 视觉层（`VTQ_T5`，`1.15 GiB`）**常驻显存。

| 组件 | **`All-VTQ_T4`（`4.125 bpw`，推荐）** | **`All-VTQ_T3P5`（`3.625 bpw`，+视觉）** | **`All-VTQ_T5`（`5.125 bpw`，32GB）** |
| :--- | ---: | ---: | ---: |
| `embed_tokens`（`202K × 6656`） | **0.00 GiB**（`0.65 GiB` 内存） | **0.00 GiB**（`0.57 GiB` 内存） | **0.00 GiB**（`0.80 GiB` 内存） |
| 52L Gated Attention + `lm_head` + Norms | **2.78 GiB**（`22.33 dB`） | **2.44 GiB**（`18.93 dB`） | **3.45 GiB**（`28.37 dB`） |
| 52L SwiGLU FFN（`19968` 维） | **9.96 GiB**（`22.33 dB`） | **8.75 GiB**（`18.93 dB`） | **12.37 GiB**（`28.37 dB`） |
| 官方 5L `DFlash-2` + `CandidateSelector` | **1.62 GiB**（`VTQ_T4`+`Q8_0`） | **1.62 GiB**（`VTQ_T4`+`Q8_0`） | **1.62 GiB**（`VTQ_T4`+`Q8_0`） |
| 32K KV 缓存（`39` SWA + `13` Global）+ 临时缓冲 | **0.51 GiB**（`INT8` KV） | **0.51 GiB**（`INT8` KV） | **0.51 GiB**（`INT8` KV） |
| **文本 + DFlash 总显存** | **14.87 GiB** *（V100-16G `0%` 卸载）* | **13.33 GiB** *（+1.15G 视觉 50/50）* | **17.95 GiB** *（V100-32G / 24G+）* |

> 在 8–12 GB GPU（例如 `RTX 3060 12GB`，`sm_86`）上，`vxd` 会自动启用三路硬件重叠（`VRAM || Async PCIe DMA || Dual-NUMA AVX2`）。

---

<a id="verified-cooled-2-v100-16gb-nvlink-tp2-benchmarks"></a>

## 控温实测 2× V100-16GB NVLink（`TP=2`）基准测试

测试平台：**`2× Tesla V100-SXM2-16GB NVLink`**（`sm_70`，每卡原厂 `300 W` TDP，`NV2` NVLink，`32K` ctx，`100%` 全显存）。

通过 `--cooldown-temp 58 --cooldown-sec 3` 控温至 **`≤58°C`**，3 次取最佳（不含预热），零环境变量（`v0.1.3`）。

### 1. `All-VTQ_T4`（`4.125 bpw`，`13.39 GiB`，`22.31 dB`）— 预填充与纯 AR

启用 `DFlash-2 TP=2` + `32K` KV 时的对称显存占用：**`9,780 / 9,668 MiB`**（每张 V100-16GB 剩余 `> 6 GiB`）。

| 负载 | `1× V100` | `2× V100` 初始 TP=2 | **`2× V100` `v0.1.3`** | 优化增幅 | 对比 `1× V100` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **纯预填充 `4K`**（`vxd vx-prefill`） | `1,462.8` | `2,395.8` | **`2,683.4 tok/s`** | **+12.0%** | **1.83×** |
| **纯预填充 `16K`**（`vxd vx-prefill`） | `1,327.7` | `2,254.3` | **`2,516.7 tok/s`** | **+11.6%** | **1.90×** |
| **纯预填充 `32K`**（`vxd vx-prefill`） | `1,168.2` | `2,117.1` | **`2,346.8 tok/s`** | **+10.9%** | **2.01×** |
| **纯 AR `M=1`**（NVLink） | `39.70` | `63.51` | **`68.09 tok/s`** | **+7.2%** | **1.72×** |
| **纯 AR `M=1`**（Host-LL8 回退） | — | `54.65` | **`56.07 tok/s`** | **+2.6%** | — |

### 2. `All-VTQ_T4` — 10 领域 `sparkDash` EN + `sparkDash-KO` `DFlash-2` 无损实测（`T=0.0` 与 `T=0.7`）

| 领域（`32K ctx`，`256 tok`，`lossless=yes`） | 路由 | **`T=0.0` `v0.1.3`**（`E[τ]`） | 对比初始 TP=2 | **`T=0.7` `v0.1.3`**（`E[τ]`） | 对比初始 TP=2 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=self` | **`478.39 tok/s`** (`12.14`) | **+13.8%** | **`456.65 tok/s`** (`15.00`) | **+40.2%** |
| **`sparkDash` EN — `code_c1`** | `to=self` | **`297.76 tok/s`** (`7.29`) | **+14.5%** | **`272.18 tok/s`** (`7.97`) | **+26.2%** |
| **`sparkDash` EN — `json_c1`** *（自由）* | `to=self` | **`314.98 tok/s`** (`7.97`) | **+11.2%** | **`257.33 tok/s`** (`7.73`) | **+36.9%** |
| **`sparkDash` EN — `json_guided_c1`** *（Schema）* | `to=user` | **`244.71 tok/s`** (`7.08`) | **+11.2%** | **`279.39 tok/s`** (`10.20`) | **+9.5%** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`171.33 tok/s`** (`3.92`) | **+16.4%** | **`145.77 tok/s`** (`3.75`) | **+23.1%** |
| **`sparkDash-KO` — `structured_c1`** | `to=self` | **`448.21 tok/s`** (`11.59`) | **+20.4%** | **`401.81 tok/s`** (`12.14`) | **+39.5%** |
| **`sparkDash-KO` — `code_c1`** | `to=self` | **`260.58 tok/s`** (`6.71`) | **+16.3%** | **`240.36 tok/s`** (`6.89`) | **+13.6%** |
| **`sparkDash-KO` — `json_c1`** *（自由）* | `to=self` | **`269.76 tok/s`** (`6.71`) | **+34.0%** | **`256.94 tok/s`** (`7.73`) | **+19.0%** |
| **`sparkDash-KO` — `json_guided_c1`** *（Schema）* | `to=user` | **`263.19 tok/s`** (`7.97`) | **+5.3%** | **`289.05 tok/s`** (`10.62`) | *-7.0% ms/rnd* |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`114.35 tok/s`** (`2.52`) | **+14.7%** | **`99.63 tok/s`** (`2.41`) | **+17.8%** |

- **自适应放宽（Adaptive Relax，`--relax 0.30 --relax-prose 0.10`，`T=0.0`）**：
  - EN `structured` **`545.90 tok/s`**（`E[τ]=14.17`，`rel=2`）· EN `code` **`340.84 tok/s`**（`8.79`，`rel=5`）。
  - EN `prose` **`188.78 tok/s`**（`4.90`，`rel=17`）· KO `prose` **`123.13 tok/s`**（`3.19`，`rel=18`）。

### 3. `All-VTQ_T5`（`5.125 bpw`，`16.64 GiB`，`28.37 dB`）— 在 `2× V100-16GB` 上 100% 全显存运行

搭配 `DFlash-2 TP=2` + `32K` KV 实现 **100% 常驻 HBM2（`0%` 卸载）**，显存占用 **`11,344 / 11,234 MiB`**（每卡剩余 `~4.8 GiB`）。

| 负载（`All-VTQ_T5`，`32K ctx`，`lossless=yes`） | 初始 TP=2（`E[τ]`） | **`v0.1.3` 优化版**（`E[τ]`） | 优化增幅 |
| :--- | ---: | ---: | ---: |
| **纯预填充 `4K / 16K / 32K`** | `2,396.9 / 2,254.3 / 2,119.7` | **`2,672.3 / 2,503.8 / 2,336.4 tok/s`** | **+11.5% / +11.1% / +10.2%** |
| **纯 AR `M=1`**（NVLink） | `39.27` (`1.00`) | **`41.22 tok/s`** (`1.00`) | **+5.0%** |
| **`DFlash-2` EN `structured_c1`**（`T=0.0`） | `307.81` (`12.14`) | **`349.02 tok/s`** (`12.14`) | **+13.4%** |
| **`DFlash-2` EN `code_c1`**（`T=0.0`） | `186.73` (`7.29`) | **`222.21 tok/s`** (`7.73`) | **+19.0%** |
| **`DFlash-2` EN `json_guided_c1`**（`T=0.0`，Schema） | — | **`187.33 tok/s`** (`7.50`, valid-prefix) | — |
| **`DFlash-2` EN `prose_c1`**（`T=0.0`） | `106.35` (`4.18`) | **`116.77 tok/s`** (`4.05`) | **+9.8%**（`-11.8%` ms/rnd） |
| **`DFlash-2` KO `prose_c1`**（`T=0.0`） | — | **`85.60 tok/s`** (`2.97`) | — |

### 4. 单调递增连续批处理（`C = 1..32`）、多槽位批处理 `DFlash-2`、单趟 `M=32` 与实时 `vxd serve`（`All-VTQ_T4`）

测试平台：**`2× Tesla V100-SXM2-16GB NVLink`**（GPU 4 与 5，原厂 `300 W` TDP，`ctx=4096`，`256 tok`，`T=0.0`，`--no-relax`，控温 **`≤58°C`**，3 次取最佳不含预热）。

采用 TensorFold `sparkDash` 提示词集，所有领域的总吞吐量在 **`C=1 → 2 → 4 → 8 → 16 → 32`** 上保持**严格单调递增**且无任何凹陷：

| 并发数 | 模式 / 投机 / KV | `structured`（`E[τ]`） | `code`（`E[τ]`） | `prose`（`E[τ]`） | `ITL`（`ms/step`） | 对比旧版 AR 批处理 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`C = 1`** | 单路 `DFlash-2` (`K=16`, `INT8`) | **`471.02 tok/s`** (`12.14`) | **`312.10 tok/s`** (`7.97`) | **`166.21 tok/s`** (`3.75`) | `22.7–25.9 ms` | `1.00×` *（无损）* |
| **`C = 2`** | 批处理 `DFlash-2` (`K=16, M=32`, `INT8`) | **`662.22 tok/s`** (`331/u`, `12.44`) | **`474.79 tok/s`** (`237/u`, `9.44`) | **`185.85 tok/s`** (`93/u`, `3.54`) | `34.8–36.8 ms` | **较 `C=1` +1.41–1.52×** |
| **`C = 4`** | 批处理 `DFlash-2` (`K=8, M=32`, `INT8`) | **`753.69 tok/s`** (`188/u`, `7.08`) | **`545.30 tok/s`** (`136/u`, `5.73`) | **`347.90 tok/s`** (`87/u`, `3.29`) | `37.6–37.7 ms` | **`+2.39×`** *（旧版 `228`）* |
| **`C = 8`** | 批处理 `DFlash-2` (`K=4, M=32`, `INT8`) | **`816.88 tok/s`** (`102/u`, `3.88`) | **`661.50 tok/s`** (`83/u`, `3.36`) | **`558.09 tok/s`** (`70/u`, `2.69`) | `37.3–38.0 ms` | **`+1.54×`** *（旧版 `429`）* |
| **`C = 16`** | 批处理 `DFlash-2` (`K=2, M=32`, `INT8`) | **`824.48 tok/s`** (`51.5/u`, `1.98`) | **`748.76 tok/s`** (`46.8/u`, `1.87`) | **`727.31 tok/s`** (`45.5/u`, `1.77`) | `38.5–38.6 ms` | **`+1.17×`** *（旧版 `707`）* |
| **`C = 16`** | 批处理 `DFlash-2` (`K=2, M=32`, **`Q4-FWHT`**) | **`813.42 tok/s`** (`50.8/u`, `1.97`) | **`757.24 tok/s`** (`47.3/u`, `1.89`) | **`708.22 tok/s`** (`44.3/u`, `1.75`) | `38.7–39.2 ms` | **`+1.10×`** *（对比 `691` AR）* |
| **`C = 32`** | **单趟 `m32`** (`K=1, M=32`, **`Q4-FWHT`**) | **`961.90 tok/s`** (`30.1/u`, `1.00`) | **`948.60 tok/s`** (`29.6/u`, `1.00`) | **`956.65 tok/s`** (`29.9/u`, `1.00`) | **`33.4–33.9 ms`** | **`+1.37×`** *（旧版 `700`）* |

- **无损 `T = 0.7` SpecInfer 批处理 `DFlash-2`（`code`）**：
  - `C=1` `244.36 tok/s`（`E[τ]=6.89`）→ `C=4` **`419.67 tok/s`**（`104.9/u`，`E[τ]=5.57`）→ `C=8` **`508.15 tok/s`**（`63.5/u`，`E[τ]=3.45`，`lossless=yes`）。
- **自动拓扑在线实证（`--devices auto`，零手动 GPU 参数）**：
  - 探测 6× V100-16GB 后，自动选中 NVLink 配对 `(2, 3)`（双卡对称剩余 `15.8 GiB/GPU`），并自动配置 `dflash_slots=4, M_cap=32`。
  - 在 `C=4 code` 上输出 **`534.87 tok/s`**（`133.7/u`，`E[τ]=5.73`）。

#### 实时 OpenAI HTTP/SSE 服务端（`vxd serve --devices 4,5 --max-slots 16 --chunked-prefill 512 --kv-q8`，16/16 E2E PASS）

| 实时 HTTP/SSE 服务场景（`2× V100-16GB NVLink`） | 实测结果 | 延迟 / 验证详情 |
| :--- | :--- | :--- |
| **单路 `C=1` `DFlash-2` SSE**（`structured`，256 tok） | **`476.36 tok/s`** | `TTFT = 188.3 ms`（零开销 Slot-0 快速路径） |
| **并发 `C=2` SSE**（`code`，128 tok/req，批处理 `DFlash-2`） | **`273.00 tok/s`**（`136.50/user`） | `wall = 0.94 s` · `TTFT = 135 ms` |
| **并发 `C=4` SSE**（`code`，128 tok/req，批处理 `DFlash-2`） | **`433.60 tok/s`**（`108.40/user`） | **较旧版 AR（`213.3`）`+2.03×`** · `wall = 1.18 s` · `TTFT = 144 ms` |
| **并发 `C=8` SSE**（`code`，128 tok/req，批处理 `DFlash-2`） | **`590.93 tok/s`**（`73.87/user`） | **较旧版 AR（`403.6`）`+1.46×`** · `wall = 1.73 s` · `TTFT = 250 ms` |
| **并发 `C=16` SSE**（`code`，128 tok/req，批处理 `DFlash-2`） | **`684.55 tok/s`**（`42.78/user`） | **较旧版 AR（`594.1`）`+1.15×`** · `wall = 2.99 s` · `TTFT = 482 ms` |
| **分页前缀块共享**（`2,492`-tok 共享系统提示词） | **`5.64×` TTFT 加速** | 冷启动 `1,074.1 ms` → 命中后 **`190.6 ms`**（命中 `603` 块 + `<0.1 ms` DFlash-2 D2D 拷贝，`E[τ]=3.2–5.2`） |
| **分块预填充交错调度**（解码途中插入 `2,801`-tok `1,676 ms` 重负载预填充） | **`5.64×` 尾延迟 ITL 降幅** | 活跃解码 `p50 ITL = 0.02 ms` · **`max ITL = 297.3 ms`** |
| **商用 API、拓扑 `/health` 与 `vxd chat` 端到端测试** | **16/16 PASS** | `/health` 拓扑 · Keep-Alive · Embeddings · `n=2`/`logprobs` · 严格 `tools` · SSRF `400` · 断连取消 · `vxd chat` |

- **商用 API 与端到端验证（`16/16 PASS`）**：
  - `/health` 上报 `dflash_slots=16, M_cap=32, p2p=true, nvlink=true` · Keep-Alive FD 复用 · 断连取消 `<0.6 s`。
  - Embeddings（`dim=6656`，`norm=1.00000`）· `n=2` 与 `logprobs` · 严格 `tools` + `response_format` · SSRF `400` · `vxd chat` 第 2 轮 KV 命中率 `93.6%`。

---

<a id="verified-cooled-single-v100-16gb-benchmarks"></a>

## 控温实测单卡 V100-16GB 基准测试

测试平台：**`1× Tesla V100-SXM2-16GB`**（`sm_70`，原厂 `300 W` TDP，`32K` ctx，`100%` 全显存）。

通过 `--cooldown-temp 58 --cooldown-sec 3` 控温至 **`≤58°C`**，3 次取最佳不含预热（`v0.1.1` 基线在 `v0.1.2` 中已验证性能持平）。

### 1. 纯预填充（`vxd vx-prefill`，与 TTFT 分离）

由 **8-Warp XOR-Swizzled `48 KiB` Volta `m8n8k4` FlashPrefill**、**连续打包 `QKV+Gate` 单 GEMM**、**跨算子 Strip-0 预取**以及 **`4096`-token 分块**共同驱动。

| 上下文长度 | **`All-VTQ_T4`（`4.125 bpw`）** | **`FITQ-128`（`3.73 bpw`）** | VTQ 加速比 |
| :--- | ---: | ---: | ---: |
| **`4K`**（`4,096` tok） | **`1,462.8 tok/s`**（`2.80 s`） | `1,155.4 tok/s`（`3.55 s`） | **+26.6%** |
| **`16K`**（`16,384` tok） | **`1,327.7 tok/s`**（`12.34 s`） | `926.0 tok/s`（`17.69 s`） | **+43.4%** |
| **`32K`**（`32,768` tok） | **`1,168.2 tok/s`**（`28.05 s`） | `754.4 tok/s`（`43.44 s`） | **+54.9%** |

### 2. 解码与 `DFlash-2` 投机解码（`sparkDash` EN + `sparkDash-KO`，`T=0.0`）

- **纯 AR（`M=1`，`--drafter none`）**：**`39.54 – 39.83 tok/s`**（`All-VTQ_T4`，较 `v0.1.0` 的 `34.79 – 38.01` 显著提升）。
- **自动领域路由器（`--reasoning-effort auto`）**：自动在直出 `to=user`（结构化/代码/JSON）与 `to=self (low)`（散文/问答）间切换；亦可通过 `none|low|medium|high|xhigh` 手动覆盖。
- **自适应放宽（`--relax 0.30 --relax-prose 0.10`）**：在高命中领域自动旁路（`rel=0`），将 KO JSON 提速至 **`195.65`**、EN Prose 提速至 **`103.86`**、KO Prose 提速至 **`78.26 tok/s`**。

| 领域（`All-VTQ_T4`，`T=0.0`，`256 tok`） | 自动路由 | **无损 `T=0.0`**（`E[τ]`） | 对比 `v0.1.0` | **自适应放宽 `T=0.0`**（`E[τ]`，`rel`） |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`362.92 tok/s`** (`15.94`) | **+9.6%** | **`360.28 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`260.21 tok/s`** (`11.09`) | **+11.3%** | **`258.18 tok/s`** (`11.09`, `rel=0`) |
| **`sparkDash` EN — `json_c1`（自由）** | `to=user` | **`156.39 tok/s`** (`6.54`) | **+8.5%** | **`173.59 tok/s`** (`7.50`, `rel=4`) |
| **`sparkDash` EN — `json_guided_c1`** *（Schema）* | `to=user` | **`149.36 tok/s`** (`6.71`) | **+6.6%** | *（100% 无损语法）* |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`96.94 tok/s`** (`3.75`) | *100% 无损* | **`103.86 tok/s`** (`4.40`, `rel=16`) |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`359.35 tok/s`** (`15.94`) | **+9.4%** | **`359.80 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`247.76 tok/s`** (`10.62`) | **+13.6%** | **`244.99 tok/s`** (`10.62`, `rel=2`) |
| **`sparkDash-KO` — `json_c1`（自由）** | `to=user` | **`182.70 tok/s`** (`7.73`) | **+19.0%** | **`195.65 tok/s`** (`8.50`, `rel=5`) |
| **`sparkDash-KO` — `json_guided_c1`** *（Schema）* | `to=user` | **`179.79 tok/s`** (`8.23`) | **+20.7%** | *（100% 无损语法）* |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`63.53 tok/s`** (`2.43`) | **+1.0%** | **`78.26 tok/s`** (`3.15`, `rel=27`) |

---

<a id="multimodal-vision-auto-tier-vramram"></a>

## 多模态视觉（显存/内存自动分层）

`vxd` 内置零外部依赖的 C++/CUDA **`Muse-Glimmer-1.5` 50 层视觉编码器**，支持 `--image` 与 OpenAI `image_url`（`data:image/...;base64,...`）。

- **内置流水线**：`stb_image`、Lanczos-3 `smart_resize`、2D Axial RoPE、Volta `D=96` 双向 FlashAttention、pixel shuffle 及 `perception_emb_norm`。
- **VLM 加速**：支持 **多轮图像 KV 前缀复用**与 `DFlash-2`。

- **`FULL-VRAM`（`50/50` 层常驻 HBM2）**：
  - 当剩余显存充足时自动启用——已在单卡 **16 GB V100** 上通过 `All-VTQ_T3P5` + `DFlash-2` + `VTQ_T5` 视觉完成在线实测。
  - 剩余 `651.5 MiB` 显存，图像编码耗时 `239.2 ms`，VLM 问答生成达 **`146.93 tok/s`**。
- **`HYBRID` / `RAM-STREAM`**：
  - 在高密度占用的 16 GB V100（`4.125 bpw` + DF2 + 32K KV）上，自动固定可容纳的层数，并将剩余层从锁页内存中乒乓流式加载。
  - 实现 **`0%` 文本层驱逐**，并与 Full-VRAM 保持 **`0.00e+00`** 数值误差。

| 视觉 `mmproj` | 体积 | 对比 HF 余弦相似度（`448×336`） | 分层一致性 | V100-16GB VLM 实测结果（`30B + DF2 + 32K`） |
| :--- | ---: | ---: | ---: | :--- |
| **`F16`** | `3.58 GiB` | **`0.999905`**（`MAE 0.0033`） | `0.00e+00` | 16GB 上 `RAM-STREAM` / 32GB 上 `FULL-VRAM` |
| **`VTQ_T5` (`5.125 bpw`)** ⭐ | `1.15 GiB` | **`0.937170`**（`28.36 dB`） | `0.00e+00` | **`3.6bpw` → `FULL-VRAM`，`239ms`，`146.9 tok/s`** \| **`4.1bpw` → `186.6 tok/s`，`381/399` KV 命中** |
| **`VTQ_T4` (`4.125 bpw`)** | `0.93 GiB` | **`0.855389`**（`22.30 dB`） | `0.00e+00` | 剩余显存充足时自动 **`FULL-VRAM (50/50)`**（加载 `0.48 s`） |
