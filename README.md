# VoltaXceed-Dense

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **Unified Hub `v1.2.2` is Live:** Built from **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** (all 6 NVIDIA architectures `sm_70..sm_121a` + `sm_61`, MoE + Dense + Mixed-GPU). Star & Watch **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)** · [Interactive Setup Hub](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [Sponsor](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.1.0-10B981.svg" alt="Version: v1.1.0" />
  <img src="https://img.shields.io/badge/Arch-Volta%20(sm_70)-76B900.svg" alt="Volta sm_70" />
  <img src="https://img.shields.io/badge/Scope-Lean%20Dense%2FVLM-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.1.0-2563EB.svg" alt="Upstream CUDAXceed v1.1.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

Specialized derivative repository deterministically exported from upstream **[CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)** (`CX_ARCH_PACKS=volta;portable`, `CX_MODEL_SCOPE=dense`).

> [!NOTE]
> **`v1.1.0` + `XQ v2.2` Now Shipped**: Native **`FITQ 2.0`** (`Container v2`, 15 trellis codes, Plain8, Block-128 A8, 8-way AVX2 CPU offload) and **`XQ v2.2`** (`VXQ v2.1`/`ATXQ v2`/`TXQ v1`), **40-GPU Silicon Atlas Waves 1–4**, **Hopper `sm_90a`** 12-fork ecosystem, and community PRs (`#16`, `#17`, `#18`, `#19`, `VoltaXceed#76`) are now live across `CUDAXceed` and all 12 architecture forks.

---

## Key Architecture Highlights

- **Lean Standalone Volta `sm_70` Dense/VLM Engine**: Zero MoE compilation weight (~173 files), emitting `vxd` alongside the canonical `vx` alias.
- **Volta Extreme Collectives & `VTQ 1.0` `HMMA.884`**: `TP=2/4` (`NVLink LL16 RS-AG`, `PCIe CTA-TORQ`, `Cross-DMA`), single-slab `DeviceArena`, and CUDA-Graph-safe Split-K Flash-Decoding.
- **Lossless `DFlash-2` + 50L Vision VLM + Multi-Protocol Server**: Continuous batching (`C=16`), 4-bit FP4 KV cache, LoRA hot-load, and OpenAI / Anthropic / Responses / Ollama serving.

---

## Repository Profile

| Property | Value |
| :--- | :--- |
| **Release Version** | **`v1.1.0`** (synced from `CUDAXceed` main incl. `FITQ 2.0`, `XQ v2.2` & PR #18/#19) |
| **Target Architecture** | **Volta (`sm_70`)** — Tesla V100 SXM2/PCIe (16GB / 32GB), Titan V |
| **Model Scope** | **Lean Standalone Universal Dense/VLM Only** (zero MoE compilation units; `Muse-Glimmer`, `Gemma 2/3/4`, `Llama 3/3.3`, `Qwen 2.5/3`, `Phi-3/4`, `EXAONE`, Vision VLM) |
| **CMake Axes** | `CX_ARCH_PACKS=volta;portable` · `CX_MODEL_SCOPE=dense` |
| **Emitted Binaries** | `vxd` + `vx` alias |
| **CUDA Toolkit** | CUDA 12.8 / 12.9 |
| **Companion Sibling Fork** | **VoltaXceed** |
| **Quantization Codecs (`v1.1.0`)** | VTQ 1.0 (`HMMA.884`), FITQ 1.0 / FITQ-128, 30+ GGUF + **`FITQ 2.0`**, **`XQ v2.2`** |

---

## Quick Start

### 1. Build & Test

```bash
# CUDA build (sm_70, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVXD_CUDA=ON -DVXD_CUDA_ARCH="70-real" -DVXD_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA=OFF -DVXD_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. Run & Serve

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

## Verified Physical Benchmarks (`v1.0.0`)

All figures below are verified verbatim on full-TDP physical **Volta (`sm_70`)** hardware from the frozen `CUDAXceed v1.0.0` campaign using TensorFold `sparkDash` (EN) + `sparkDash-KO` (KO), TTFT-separated `vx-prefill`, Best-of-3 excluding warmup (`--reps 4`), and strict lossless verification (`--no-relax`).

### Volta (`sm_70`) — 1x Tesla V100 (SXM2 16GB 300W / PCIe 32GB 250W)

| Model | Quantization & Placement | Pure Prefill (`tok/s`) | Lossless RAW Decode (`T=0.0`, `tok/s`) | Lossless Spec Decode (`T=0.0`, `tok/s` & `E[τ]`) | Multi-User Serve (`tok/s`) | C1 → Final / Convergence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** | VTQ T3.5 (~3.5 bpw, V100-SXM2-16GB 300W) | — | mean `41.89` / max `42.50` (10p) | DFlash2 (Lossless): mean `192.72` / max `322.72`, E[τ] mean 9.69 / max 15.94 | — | RAW `25.33→41.89` (1.65×); Spec `146.80→192.72` (1.31×) |
| **`Muse-Glimmer-1.5-30B`** | VTQ T4 (4.0 bpw, V100-PCIE-32GB 250W, int8 KV) | 4K: `1,351.4` / 16K: `1,265.4` / 32K: `1,100.1` | EN Struct `36.26` | DFlash2 (Lossless): mean `180.38` / max `339.94`, E[τ] mean 9.25 / max 15.94 | C=4 `186.32 → 330.51`; C=16 agg `420.29` / pure `544.76` | — |

---

## Verification & Release Gate Summary

| Verification Gate | Verified Result |
| :--- | :--- |
| **Upstream 6-Arch Linux CUDA 12.9 (`-DVX_WERROR=ON`)** | **247/247 targets**, 0 errors, 0 warnings, **30/30 CTest**, `119,938` kernels (`0` >64 KiB static SMEM) |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 targets**, 0 errors, 0 warnings, **30/30 CTest** |
| **3-Lane Real-World E2E QA (`0 failed`)** | **178/178 passed**: Lane A Mock (`39/39`), Lane B Live V100 (`48/48` + `44/44`), Lane C Live Win11 RTX 3060 WDDM (`47/47`) |
| **Codex PR Review Gate v2.1 (`gpt-6.3-astra`)** | 3 bounded rounds + final 5 P1 closures & Self-Audit → **`P0=0 / P1=0`** |
| **License & Attribution** | **MIT License** ([LICENSE](LICENSE)) + [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + banned-license scan **0 hits** |

---

<!-- XCEED_HF_MODELS_START -->
## Pre-Quantized Hugging Face Models (`karwin7664`)

**VoltaXceed-Dense** is a lean **Universal Dense & VLM** engine supporting **40** compatible Dense/VLM checkpoints under [**`karwin7664`**](https://huggingface.co/karwin7664) (all **40** live; MoE checkpoints are intentionally excluded — see sibling [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) for MoE + Dense).

| Model Family | Checkpoints | Primary / Recommended & Compatible Checkpoints (`karwin7664`) |
| :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | **20** (`20` live) | **Standard**: ⭐ **[FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** · ⭐ **[FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw)** · ⭐ **[FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-5.5bpw)** · ⭐ **[FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k)** · ⭐ **[VTQ 3.6bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw)** · ⭐ **[VTQ 4.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw)** · ⭐ **[VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw)**<br>**Uncensored**: ⭐ **[FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw)** · ⭐ **[FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw)** · ⭐ **[FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k)** · ⭐ **[FITQ2 2.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-2.5bpw)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-5.5bpw)** · ⭐ **[FITQ2 12G-Full](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full)** · ⭐ **[FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ)** |
| **Gemma-4-31B-it** | **4** (`4` live) | **Standard**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ)** |
| **G4-MeroMero-31B** | **3** (`3` live) | **Fine-tune**: ⭐ **[v1 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-31B-FITQ-3.25bpw)** · ⭐ **[v2 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw)** · ⭐ **[v2 FITQ 4.5bpw-tp2](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2)** |
| **Gemma-4-12B-it** | **5** (`5` live) | **Standard**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ)** · ⭐ **[FITQ sm70-16G-32k](https://huggingface.co/karwin7664/gemma-4-12B-it-FITQ-sm70-16G-32k)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ)** |
| **Llama-3.3-70B-Instruct** | **4** (`4` live) | **Standard**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ)** |
| **Qwen3-32B** | **4** (`4` live) | **Standard**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ)** |

- **Full 4-Language Model Catalog (`CUDAXceed`)**: **[docs/MODELS.md](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.md)** · **[한국어](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ko.md)** · **[简体中文](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.zh-CN.md)** · **[日本語](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ja.md)**
- **Companion Quantizers & Full MoE Sibling**: [**fitq (FITQ 2.0)**](https://github.com/Morrowmake/fitq) · [**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed)
<!-- XCEED_HF_MODELS_END -->

---

## License

**MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
