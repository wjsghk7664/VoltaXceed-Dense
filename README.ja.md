# VoltaXceed-Dense

<!-- XCEED-HUB-BANNER-V1 -->
> 🚀 **統合ハブ `CUDAXceed v1.0.0` リリース：** 本アーキテクチャ特化フォークは 5 世代ネイティブ統合エンジン **[CUDAXceed](https://github.com/wjsghk7664/CUDAXceed)**（`sm_70..sm_121a` + `sm_61`）からビルドされています。**[統合ハブを Star & Watch](https://github.com/wjsghk7664/CUDAXceed)** · [GPUセットアップハブ＆シミュレーター](https://wjsghk7664.github.io/CUDAXceed/) · [Discussions](https://github.com/wjsghk7664/CUDAXceed/discussions) · [スポンサー](https://github.com/sponsors/wjsghk7664)


<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.0.0-10B981.svg" alt="Version: v1.0.0" />
  <img src="https://img.shields.io/badge/Arch-Volta%20(sm_70)-76B900.svg" alt="Volta sm_70" />
  <img src="https://img.shields.io/badge/Scope-Lean%20Dense%2FVLM-0D9488.svg" alt="Scope" />
  <img src="https://img.shields.io/badge/Upstream-CUDAXceed%20v1.0.0-2563EB.svg" alt="Upstream CUDAXceed v1.0.0" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B.svg" alt="License: MIT" /></a>
</p>

アップストリーム **[CUDAXceed v1.0.0](https://github.com/wjsghk7664/CUDAXceed)** から決定論的にエクスポートされたアーキテクチャ特化派生リポジトリです（`CX_ARCH_PACKS=volta;portable`、`CX_MODEL_SCOPE=dense`）。

> [!NOTE]
> **次期 `v1.1` 量子化ロードマップ**：専用 **`FITQ 2.0`** 量子化フォーマットのサポートは、次期 **`v1.1`** パッチ/マイナーリリースにて `CUDAXceed` および全 10 アーキテクチャフォークへ導入予定です。`v1.0.0` では検証済みの VTQ 1.0 (`HMMA.884`), FITQ 1.0 / FITQ-128, 30+ GGUF を提供します。

---

## アーキテクチャ主要特長

- **軽量スタンドアロン Volta `sm_70` Dense/VLM 専用エンジン**：MoE 翻訳単位を完全除外（約 173 ファイル）し、`vxd` と標準 `vx` エイリアスを出力。
- **Volta Extreme Collectives & `VTQ 1.0` `HMMA.884`**：`TP=2/4`（`NVLink LL16 RS-AG`、`PCIe CTA-TORQ`、`Cross-DMA`）、単一スラブ `DeviceArena`、CUDA Graph 対応 Split-K Flash-Decoding。
- **ロスレス `DFlash-2` + 50L ビジョン VLM + マルチプロトコルサーバー**：Continuous Batching（`C=16`）、4-bit FP4 KV キャッシュ、LoRA ホットロード、OpenAI / Anthropic / Responses / Ollama サービング。

---

## リポジトリ仕様

| 項目 | 仕様 |
| :--- | :--- |
| **リリースバージョン** | **`v1.0.0`**（`CUDAXceed v1.0.0` SSOT 同期） |
| **対象アーキテクチャ** | **Volta（`sm_70`）** — Tesla V100 SXM2/PCIe (16GB / 32GB), Titan V |
| **モデル範囲** | **軽量スタンドアロン汎用 Dense/VLM 専用**（MoE 翻訳単位なし；`Muse-Glimmer`、`Gemma 2/3/4`、`Llama 3/3.3`、`Qwen 2.5/3`、`Phi-3/4`、`EXAONE`、Vision VLM） |
| **CMake 軸設定** | `CX_ARCH_PACKS=volta;portable` · `CX_MODEL_SCOPE=dense` |
| **出力バイナリ** | `vxd` + `vx` alias |
| **CUDA ツールキット** | CUDA 12.8 / 12.9 |
| **同一アーキテクチャ姉妹フォーク** | **VoltaXceed** |
| **量子化コーデック（`v1.0.0`）** | VTQ 1.0 (`HMMA.884`), FITQ 1.0 / FITQ-128, 30+ GGUF *（`FITQ 2.0` は `v1.1` 対応予定）* |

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

## ライセンス

**MIT License** — [LICENSE](LICENSE) および [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
