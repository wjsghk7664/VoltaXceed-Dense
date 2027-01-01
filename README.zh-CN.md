# VoltaXceed-Dense

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **统一主仓库 `CUDAXceed v1.2.2` 发布：** 本架构专用分支构建自 6 大原生架构（`sm_70..sm_121a` + `sm_61`）统一引擎 **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**。**[主仓库 Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · [交互式配置中心](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [赞助支持](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.1.0-10B981.svg" alt="Version: v1.1.0" />
  <img src="https://img.shields.io/badge/Arch-Volta%20(sm_70)-76B900.svg" alt="Volta sm_70" />
  <img src="https://img.shields.io/badge/Scope-Lean%20Dense%2FVLM-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.1.0-2563EB.svg" alt="Upstream CUDAXceed v1.1.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

从上游 **[CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)** 确定性导出的架构特化派生仓库（`CX_ARCH_PACKS=volta;portable`，`CX_MODEL_SCOPE=dense`）。

> [!NOTE]
> **`v1.1.0` + `XQ v2.2` 已正式发布**：原生 **`FITQ 2.0`**（`Container v2`、15 码网格、Plain8、Block-128 A8、8 路 AVX2 CPU 卸载）与 **`XQ v2.2`**（`VXQ v2.1`/`ATXQ v2`/`TXQ v1`）、**40-GPU Silicon Atlas Waves 1–4**、**Hopper `sm_90a`** 12 分支生态及社区 PR（`#16`、`#17`、`#18`、`#19`、`VoltaXceed#76`）现已全量合入 `CUDAXceed` 与全部 12 个架构分支。

---

## 核心架构亮点

- **精简独立 Volta `sm_70` Dense/VLM 专用引擎**：零 MoE 编译负担（约 173 个文件），同时输出 `vxd` 与标准 `vx` 别名。
- **Volta Extreme Collectives 与 `VTQ 1.0` `HMMA.884`**：`TP=2/4`（`NVLink LL16 RS-AG`、`PCIe CTA-TORQ`、`Cross-DMA`）、单块 `DeviceArena` 与 CUDA Graph 安全 Split-K Flash-Decoding。
- **无损 `DFlash-2` + 50L 视觉 VLM + 多协议服务**：连续批处理（`C=16`）、4-bit FP4 KV 缓存、LoRA 热加载以及 OpenAI / Anthropic / Responses / Ollama 服务。

---

## 仓库规格配置

| 属性 | 规格 |
| :--- | :--- |
| **发布版本** | **`v1.1.0`**（同步自 `CUDAXceed` main，含 `FITQ 2.0`、`XQ v2.2` 与 PR #18/#19） |
| **目标架构** | **Volta（`sm_70`）** — Tesla V100 SXM2/PCIe (16GB / 32GB), Titan V |
| **模型范围** | **精简独立通用 Dense/VLM 专用**（无 MoE 编译单元；`Muse-Glimmer`、`Gemma 2/3/4`、`Llama 3/3.3`、`Qwen 2.5/3`、`Phi-3/4`、`EXAONE`、Vision VLM） |
| **CMake 轴参数** | `CX_ARCH_PACKS=volta;portable` · `CX_MODEL_SCOPE=dense` |
| **输出二进制** | `vxd` + `vx` alias |
| **CUDA 工具链** | CUDA 12.8 / 12.9 |
| **同架构姊妹分支** | **VoltaXceed** |
| **量化编解码器（`v1.1.0`）** | VTQ 1.0 (`HMMA.884`), FITQ 1.0 / FITQ-128, 30+ GGUF + **`FITQ 2.0`**、**`XQ v2.2`** |

---

## 快速开始

### 1. 构建与测试

```bash
# CUDA build (sm_70, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVXD_CUDA=ON -DVXD_CUDA_ARCH="70-real" -DVXD_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA=OFF -DVXD_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. 运行与服务

```bash
# Synthetic GPU kernel self-check (0 failures expected)
./build-cuda/vxd kcheck

# OpenAI / Anthropic / Responses / Ollama HTTP server (lossless DFlash-2 + Vision + FP4 KV)
./build-cuda/vxd serve \
  --model ./models/model.fitq \
  --drafter ./models/drafter_dflash2.gguf \
  --max-slots 16 --paged-kv-tokens 16384 --kv-mode fp4 --no-relax \
  --host 127.0.0.1 --port 8080

# Canonical vx alias is also installed alongside vxd:
./build-cuda/vx serve ./models/model.fitq --drafter ./models/drafter_dflash2.gguf --port 8080
```

---

## 已验证物理基准测试（`v1.0.0`）

下表全部数值原样采自冻结的 `CUDAXceed v1.0.0` 满 TDP **Volta（`sm_70`）**实机测试，采用 TensorFold `sparkDash`（EN）+ `sparkDash-KO`（KO）、TTFT 分离 `vx-prefill`、剔除预热的 Best-of-3（`--reps 4`）以及严格无损校验（`--no-relax`）。

### Volta (`sm_70`) — 1x Tesla V100 (SXM2 16GB 300W / PCIe 32GB 250W)

| 模型 | 量化与内存放置 | 纯预填充（`tok/s`） | 无损 RAW 解码（`T=0.0`，`tok/s`） | 无损推测解码（`T=0.0`，`tok/s` & `E[τ]`） | 多并发服务（`tok/s`） | C1 → 最终 / 收敛验证 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** | VTQ T3.5 (~3.5 bpw, V100-SXM2-16GB 300W) | — | mean `41.89` / max `42.50` (10p) | DFlash2 (Lossless): mean `192.72` / max `322.72`, E[τ] mean 9.69 / max 15.94 | — | RAW `25.33→41.89` (1.65×); Spec `146.80→192.72` (1.31×) |
| **`Muse-Glimmer-1.5-30B`** | VTQ T4 (4.0 bpw, V100-PCIE-32GB 250W, int8 KV) | 4K: `1,351.4` / 16K: `1,265.4` / 32K: `1,100.1` | EN Struct `36.26` | DFlash2 (Lossless): mean `180.38` / max `339.94`, E[τ] mean 9.25 / max 15.94 | C=4 `186.32 → 330.51`; C=16 agg `420.29` / pure `544.76` | — |

---

## 验证与发布门禁汇总

| 验证门禁 | 已验证结果 |
| :--- | :--- |
| **上游 Linux 6 架构 CUDA 12.9（`-DVX_WERROR=ON`）** | **247/247 目标**，0 错误，0 警告，**30/30 CTest**，`119,938` 个内核（超过 64 KiB 静态 SMEM `0` 个） |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 目标**，0 错误，0 警告，**30/30 CTest** |
| **3-Lane 真实场景端到端 QA（`0 failed`）** | **178/178 通过**：Lane A Mock（`39/39`）、Lane B 真机 V100（`48/48` + `44/44`）、Lane C 真机 Win11 RTX 3060 WDDM（`47/47`） |
| **Codex PR 审查门禁 v2.1（`gpt-6.3-astra`）** | 3 轮有界审查 + 最终 5 项 P1 闭环与自审 → **`P0=0 / P1=0`** |
| **许可证与归属合规** | **MIT 许可证**（[LICENSE](LICENSE)）+ [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + 禁用许可证扫描 **0 命中** |

---

<!-- XCEED_HF_MODELS_START -->
## 预量化 Hugging Face 模型（`karwin7664`）

**VoltaXceed-Dense** 为精简 **通用 Dense 与 VLM 专用** 引擎，兼容 Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) 下的 **40** 个 Dense/VLM 检查点（全部 **40** 个已上线；不包含 MoE 模型 —— 如需 MoE + Dense 请前往兄弟仓库 [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed)）。

| 模型家族 | 检查点数 | 主力 / 推荐与兼容检查点（`karwin7664`） |
| :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | **20** (`20` 已上线) | **标准版**: ⭐ **[FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** · ⭐ **[FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw)** · ⭐ **[FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-5.5bpw)** · ⭐ **[FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k)** · ⭐ **[VTQ 3.6bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw)** · ⭐ **[VTQ 4.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw)** · ⭐ **[VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw)**<br>**Uncensored**: ⭐ **[FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw)** · ⭐ **[FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw)** · ⭐ **[FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k)** · ⭐ **[FITQ2 2.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-2.5bpw)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-5.5bpw)** · ⭐ **[FITQ2 12G-Full](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full)** · ⭐ **[FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ)** |
| **Gemma-4-31B-it** | **4** (`4` 已上线) | **标准版**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ)** |
| **G4-MeroMero-31B** | **3** (`3` 已上线) | **微调版**: ⭐ **[v1 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-31B-FITQ-3.25bpw)** · ⭐ **[v2 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw)** · ⭐ **[v2 FITQ 4.5bpw-tp2](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2)** |
| **Gemma-4-12B-it** | **5** (`5` 已上线) | **标准版**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ)** · ⭐ **[FITQ sm70-16G-32k](https://huggingface.co/karwin7664/gemma-4-12B-it-FITQ-sm70-16G-32k)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ)** |
| **Llama-3.3-70B-Instruct** | **4** (`4` 已上线) | **标准版**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ)** |
| **Qwen3-32B** | **4** (`4` 已上线) | **标准版**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ)** |

- **完整四语模型目录（`CUDAXceed`）**：**[docs/MODELS.zh-CN.md](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.zh-CN.md)** · **[English](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.md)** · **[한국어](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ko.md)** · **[日本語](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ja.md)**
- **配套量化工具与完整 MoE 兄弟仓库**：[**fitq (FITQ 2.0)**](https://github.com/Morrowmake/fitq) · [**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed)
<!-- XCEED_HF_MODELS_END -->

---

## 许可证

**MIT License** — 详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
