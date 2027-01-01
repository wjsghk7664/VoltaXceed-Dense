# VoltaXceed-Dense

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **統合ハブ `CUDAXceed v1.2.4` リリース：** 本アーキテクチャ特化フォークは 6 世代ネイティブ統合エンジン **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**（`sm_70..sm_121a` + `sm_61`）からビルドされています。**[統合ハブを Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · [インタラクティブセットアップハブ](https://wjsghk7664.github.io/CUDAXceed/) · [XceedSimulator](https://karwin7664-xceed-simulator.static.hf.space) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [スポンサー](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.2.4-10B981.svg" alt="Version: v1.2.4" />
  <img src="https://img.shields.io/badge/Arch-Volta%20(sm_70)-76B900.svg" alt="Volta sm_70" />
  <img src="https://img.shields.io/badge/Scope-Lean%20Dense%2FVLM-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.2.4-2563EB.svg" alt="Upstream CUDAXceed v1.2.4" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

アップストリーム **[CUDAXceed v1.2.4](https://github.com/wjsghk7664/CUDAXceed)** から決定論的にエクスポートされたアーキテクチャ特化派生リポジトリです（`CX_ARCH_PACKS=volta;portable`、`CX_MODEL_SCOPE=dense`）。

> [!NOTE]
> **`v1.1.0` + `XQ v2.2` 正式リリース**：ネイティブ **`FITQ 2.0`**（`Container v2`、15コード・トレリス、Plain8、Block-128 A8、8-way AVX2 CPU オフロード）および **`XQ v2.2`**（`VXQ v2.1`/`ATXQ v2`/`TXQ v1`）、**40-GPU Silicon Atlas Waves 1–4**、**Hopper `sm_90a`** 12フォークエコシステム、コミュニティ PR（`#16`、`#17`、`#18`、`#19`、`VoltaXceed#76`）が `CUDAXceed` および全 12 アーキテクチャフォークに統合されました。

---

## アーキテクチャ主要特長

- **軽量スタンドアロン Volta `sm_70` Dense/VLM 専用エンジン**：MoE 翻訳単位を完全除外（約 173 ファイル）し、`vxd` と標準 `vx` エイリアスを出力。
- **Volta Extreme Collectives & `VTQ 1.0` `HMMA.884`**：`TP=2/4`（`NVLink LL16 RS-AG`、`PCIe CTA-TORQ`、`Cross-DMA`）、単一スラブ `DeviceArena`、CUDA Graph 対応 Split-K Flash-Decoding。
- **ロスレス `DFlash-2` + 50L ビジョン VLM + マルチプロトコルサーバー**：Continuous Batching（`C=16`）、4-bit FP4 KV キャッシュ、LoRA ホットロード、OpenAI / Anthropic / Responses / Ollama サービング。

---

## リポジトリ仕様

| 項目 | 仕様 |
| :--- | :--- |
| **リリースバージョン** | **`v1.2.4`**（`CUDAXceed` main `FITQ 2.0`・`XQ v2.2`・PR #18/#19 同期） |
| **対象アーキテクチャ** | **Volta（`sm_70`）** — Tesla V100 SXM2/PCIe (16GB / 32GB), Titan V |
| **モデル範囲** | **軽量スタンドアロン汎用 Dense/VLM 専用**（MoE 翻訳単位なし；`Muse-Glimmer`、`Gemma 2/3/4`、`Llama 3/3.3`、`Qwen 2.5/3`、`Phi-3/4`、`EXAONE`、Vision VLM） |
| **CMake 軸設定** | `CX_ARCH_PACKS=volta;portable` · `CX_MODEL_SCOPE=dense` |
| **出力バイナリ** | `vxd` + `vx` alias |
| **CUDA ツールキット** | CUDA 12.8 / 12.9 |
| **同一アーキテクチャ姉妹フォーク** | **VoltaXceed** |
| **量子化コーデック（`v1.2.4`）** | VTQ 1.0 (`HMMA.884`), FITQ 1.0 / FITQ-128, 30+ GGUF + **`FITQ 2.0`**・**`XQ v2.2`** |

---

## クイックスタート

### 1. ビルドとテスト

```bash
# CUDA build (sm_70, -Werror)
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVXD_CUDA=ON -DVXD_CUDA_ARCH="70-real" -DVXD_WERROR=ON
cmake --build build-cuda -j

# Host-only unit tests (no GPU required)
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA=OFF -DVXD_WERROR=ON
cmake --build build-host -j && ctest --test-dir build-host --output-on-failure
```

### 2. 実行とサービング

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

## 検証済み実機ベンチマーク（`v1.0.0`）

以下の全数値は凍結された `CUDAXceed v1.0.0` キャンペーンにおいてフル TDP の実機 **Volta（`sm_70`）** ハードウェアで直接計測した原数値であり、TensorFold `sparkDash`（EN）+ `sparkDash-KO`（KO）、TTFT 分離 `vx-prefill`、ウォームアップ除外 Best-of-3（`--reps 4`）、厳密ロスレス検証（`--no-relax`）に基づきます。

### Volta (`sm_70`) — 1x Tesla V100 (SXM2 16GB 300W / PCIe 32GB 250W)

| モデル | 量子化・メモリ配置 | 純粋プリフィル（`tok/s`） | ロスレス RAW デコード（`T=0.0`、`tok/s`） | ロスレス投機デコード（`T=0.0`、`tok/s` & `E[τ]`） | マルチユーザーサービング（`tok/s`） | C1 → 最終 / 収束実証 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Muse-Glimmer-1.5-30B`** | VTQ T3.5 (~3.5 bpw, V100-SXM2-16GB 300W) | — | mean `41.89` / max `42.50` (10p) | DFlash2 (Lossless): mean `192.72` / max `322.72`, E[τ] mean 9.69 / max 15.94 | — | RAW `25.33→41.89` (1.65×); Spec `146.80→192.72` (1.31×) |
| **`Muse-Glimmer-1.5-30B`** | VTQ T4 (4.0 bpw, V100-PCIE-32GB 250W, int8 KV) | 4K: `1,351.4` / 16K: `1,265.4` / 32K: `1,100.1` | EN Struct `36.26` | DFlash2 (Lossless): mean `180.38` / max `339.94`, E[τ] mean 9.25 / max 15.94 | C=4 `186.32 → 330.51`; C=16 agg `420.29` / pure `544.76` | — |

---

## 検証・リリースゲート総括

| 検証ゲート | 検証結果 |
| :--- | :--- |
| **アップストリーム Linux 6 アーキテクチャ CUDA 12.9（`-DVX_WERROR=ON`）** | **247/247 ターゲット**、0 エラー、0 警告、**30/30 CTest**、`119,938` カーネル（64 KiB 超静的 SMEM `0` 件） |
| **Windows MSVC 19.44 `/W4 /WX` + CUDA 12.9** | **236/236 ターゲット**、0 エラー、0 警告、**30/30 CTest** |
| **3-Lane 実運用 E2E QA（`0 failed`）** | **178/178 合格**：Lane A Mock（`39/39`）、Lane B 実機 V100（`48/48` + `44/44`）、Lane C 実機 Win11 RTX 3060 WDDM（`47/47`） |
| **Codex PR レビューゲート v2.1（`gpt-6.3-astra`）** | 有界 3 ラウンド + 最終 P1 5 件クローズ & 自己監査 → **`P0=0 / P1=0`** |
| **ライセンス・帰属衛生** | **MIT ライセンス**（[LICENSE](LICENSE)）+ [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) + 禁止ライセンス検査 **0 ヒット** |

---

<!-- XCEED_HF_MODELS_START -->
## 事前量子化 Hugging Face モデル（`karwin7664`）

**VoltaXceed-Dense** は軽量 **汎用 Dense & VLM 専用** エンジンとして Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664) の対応 Dense/VLM チェックポイント **40** 件（全 **40** 件公開済み）をサポートします（MoE モデルは除外 — MoE + Dense 統合は兄弟リポジトリ [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) を参照してください）。

| モデルファミリー | チェックポイント数 | 主要 / 推奨・対応チェックポイント（`karwin7664`） |
| :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | **20** (`20` 公開済み) | **標準**: ⭐ **[FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw)** · ⭐ **[FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw)** · ⭐ **[FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-5.5bpw)** · ⭐ **[FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k)** · ⭐ **[VTQ 3.6bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw)** · ⭐ **[VTQ 4.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw)** · ⭐ **[VTQ 5.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw)**<br>**Uncensored**: ⭐ **[FITQ 3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw)** · ⭐ **[FITQ 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw)** · ⭐ **[FITQ 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw)** · ⭐ **[FITQ 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k)** · ⭐ **[FITQ2 2.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-2.5bpw)** · ⭐ **[FITQ2 4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-4.5bpw)** · ⭐ **[FITQ2 5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-5.5bpw)** · ⭐ **[FITQ2 12G-Full](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full)** · ⭐ **[FITQ2 16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ)** |
| **Gemma-4-31B-it** | **4** (`4` 公開済み) | **標準**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ)** |
| **G4-MeroMero-31B** | **3** (`3` 公開済み) | **ファインチューン**: ⭐ **[v1 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-31B-FITQ-3.25bpw)** · ⭐ **[v2 FITQ 3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw)** · ⭐ **[v2 FITQ 4.5bpw-tp2](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2)** |
| **Gemma-4-12B-it** | **5** (`5` 公開済み) | **標準**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ)** · ⭐ **[FITQ sm70-16G-32k](https://huggingface.co/karwin7664/gemma-4-12B-it-FITQ-sm70-16G-32k)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ)** |
| **Llama-3.3-70B-Instruct** | **4** (`4` 公開済み) | **標準**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ)** |
| **Qwen3-32B** | **4** (`4` 公開済み) | **標準**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ)**<br>**Uncensored**: ⭐ **[AX-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ)** · ⭐ **[VX-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ)** |

- **4 言語完全モデルカタログ（`CUDAXceed`）**：**[docs/MODELS.ja.md](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ja.md)** · **[English](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.md)** · **[한국어](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.ko.md)** · **[简体中文](https://github.com/wjsghk7664/CUDAXceed/blob/main/docs/MODELS.zh-CN.md)**
- **コンパニオン量子化ツール・フル MoE 兄弟リポジトリ**：[**fitq (FITQ 2.0)**](https://github.com/Morrowmake/fitq) · [**VTQ**](https://github.com/wjsghk7664/VTQ) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) · [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed)
<!-- XCEED_HF_MODELS_END -->

---

## ライセンス

**MIT License** — [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
