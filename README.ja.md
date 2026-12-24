# VoltaXceed-Dense (`vxd`)

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.ko.md">한국어</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <a href="https://github.com/wjsghk7664/VoltaXceed-Dense/releases/tag/v0.1.6"><img src="https://img.shields.io/badge/release-v0.1.6-2563EB.svg" alt="Release v0.1.6" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20%7C%20Ampere%20sm__86-0D9488.svg" alt="CUDA sm_70 | sm_86" /></a>
  <a href="#マルチ-gpu-tp2--tp4-extreme-collectives--6-トポロジベンチマーク-v016"><img src="https://img.shields.io/badge/TP%3D4%20NVLink-4x%20V100%20%7C%20739%20Solo%20%C2%B7%201093%20C%3D16%20tok%2Fs-16A34A.svg" alt="4x V100 NVLink TP=4" /></a>
  <a href="#huggingface-の事前量子化済み-vtq-モデル"><img src="https://img.shields.io/badge/HuggingFace-VTQ%203.6%20%7C%204.1%20%7C%205.1%20bpw-F59E0B.svg" alt="HF VTQ" /></a>
  <a href="#マルチモーダル-vision-auto-tier-vramram"><img src="https://img.shields.io/badge/Vision-50L%20Auto--Tier%20VLM-7C3AED.svg" alt="Vision" /></a>
  <a href="#クイックスタート"><img src="https://img.shields.io/badge/Tests-15%2F15%20Host%20%7C%201--GPU%20%C2%B7%20TP%3D2%2F4%20kcheck-059669.svg" alt="Tests" /></a>
</p>

**VoltaXceed-Dense (`vxd`)** は、**NVLink、PCIe P2P（`PIX`）、非 P2P PCIe（`NODE`/Host）**の各トポロジ（`TP=1/2/4`）にわたり、**1× / 2× / 4× NVIDIA Tesla V100（`sm_70`、16 GB / 32 GB）**向けに設計されたネイティブ C++20/CUDA 推論・Continuous Batching サービングエンジンです。

- **30B–70B Dense LLM & VLM スタック**: **30B–70B クラスの Dense LLM/VLM**（`4× V100-16GB` で 100% Full-VRAM 動作する **Llama-3.3-70B `VTQ_T4` `33.89 GiB`** を含む）、**`DFlash` / `Companion` 投機的デコーディング**、**50 層 Vision**、**Paged KV プレフィックス共有**、**4-bit FWHT KV** を実行できます。
- **Volta ネイティブ量子化**: **ネイティブ Volta `VTQ 1.0` Quadpair（`3.125 / 3.625 / 4.125 / 5.125 bpw`）**および **`FITQ-128`** に対応しています。

**目次:** [事前量子化済み VTQ モデル](#huggingface-の事前量子化済み-vtq-モデル) · [クイックスタート](#クイックスタート) · [商用サービングエンジン](#商用サービングと-continuous-batching-および推論機能) · [TP=2/4 6 トポロジベンチマーク (`v0.1.6`)](#マルチ-gpu-tp2--tp4-extreme-collectives--6-トポロジベンチマーク-v016) · [マルチモデル Dense ベンチマーク (`v0.1.5`)](#マルチモデル-dense-最適化--実機シリコンベンチマーク-v015) · [2× V100 NVLink ベンチマーク](#冷却検証済み-2-v100-16gb-nvlink-tp2-ベンチマーク) · [1× V100 ベンチマーク](#冷却検証済みシングル-v100-16gb-ベンチマーク) · [VRAM 内訳](#シングル-v100-16gb-full-vram-内訳) · [マルチモーダル Vision](#マルチモーダル-vision-auto-tier-vramram)

> [!IMPORTANT]
> **Volta（`sm_70`）では必ずネイティブ `VTQ` を使用してください**
>
> - 標準の `Q4_K`（`16.36 GiB`）は KV キャッシュ確保前に 16 GB V100 の VRAM を溢れさせてしまい、汎用の `FITQ-128` は `sm_70` 上でトレリス展開のオーバーヘッドが発生します。
>
> - **ネイティブ `VTQ 1.0` Quadpair** は V100 の FP16 Tensor Core（`m8n8k4`）に直接マッピングされます。
>
> - `FITQ-128` 比で **SQNR +0.8 〜 +1.5 dB 向上**、**Prefill +27% 〜 +55% 高速化**、**Decode +25% 〜 +35% 高速化**を実現します。

<p align="center">
  <img src="docs/v0.1.1_v100_benchmark.png" alt="VoltaXceed-Dense シングル Tesla V100-16GB ベンチマーク" width="760" />
</p>

---

## HuggingFace の事前量子化済み `VTQ` モデル

各リポジトリには、`Muse-Glimmer-1.5-30B` の **`VTQ`** メイン GGUF に加え、投機的デコーディング用ドラフターと Vision エンコーダーが同梱されています。

- **公式 5 層 `DFlash-2 VTQ_T4` ドラフター**（`1.39 GiB`）
- **50 層 Vision `mmproj`**（`VTQ_T5 1.15 GiB` & `VTQ_T4 954 MiB`）

| 精度 | HuggingFace リポジトリ | 本体サイズ | 平均 SQNR | 推奨構成 |
| :--- | :--- | ---: | ---: | :--- |
| **`All-VTQ_T4` (`4.125 bpw`)** ⭐ | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | **`13.39 GiB`** | **`22.33 dB`** | **V100 16GB スイートスポット** — `14.87 / 15.21 GiB`（`30B + DF2 + 32K KV`、オフロード `0%`、**`362.9 tok/s`**） |
| **`All-VTQ_T3P5` (`3.625 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | **`11.77 GiB`** | **`18.93 dB`** | **V100 16GB Full-VRAM + Vision** — `30B + DF2 + 50L Vision VTQ_T5`（空き `651 MiB`、**`146.9 tok/s`** VLM） |
| **`All-VTQ_T5` (`5.125 bpw`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | **`16.64 GiB`** | **`28.37 dB`** | **2× V100-16GB NVLink**（`11.1 GiB/GPU`、オフロード `0%`、`349.0 tok/s`）& V100 32GB — FP16 に迫る高精度 |
| **Uncensored バンドル (`T3P5` / `T4` / `T5`)** | [`karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) | **`11.77` / `13.39` / `16.64 GiB`** | **`18.93` / `22.31` / `28.37 dB`** | **Abliterated 統合リポジトリ** — `1× V100`: **`288.1`** · `2× NVLink TP=2`: **`478.2` (`T4`) / `382.1` (`T5`)** `tok/s` ロスレス |

- **Uncensored 統合バンドル**: `T3P5`・`T4`・`T5` 全ティア分の本体に加え、`+ DFlash-2`、`50L Vision mmproj`、`SHA256SUMS.txt` を収録しています。

### マルチモデル Dense `VTQ` スイート（公式オリジナル & Uncensored）

- **同梱ドラフター & チェックサム**: すべてのリポジトリに `VTQ_T4` 版の `DFlash` / `Companion` 投機ドラフターと `SHA256SUMS.txt` を同梱しています。
- **Llama-3.3-70B Constant-RMS Norm 吸収**（`tools/vtq128/convert_hf_dense_vtq.py`）:
  - 量子化前に `37.48×` の pre-norm 外れ値を重みへ数学的に等価（FP32 丸め誤差範囲内）に畳み込みます。
  - Layer 0–5 の外れ値にわたり Layer 0 の SQNR を **`+36.8 dB`** 回復します。

| モデルファミリー | バリアント | HuggingFace リポジトリ | 本体サイズ & 同梱ドラフター | V100 収容 & Pure AR (`v0.1.5`) | 検証済みロスレス `v0.1.5` (`sparkDash` EN / KO) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemma 4 12B** | 公式オリジナル | [`karwin7664/VX-Gemma-4-12B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `1× 16GB Full-VRAM` · AR **`75.93`** · 32K PF **`1,858`** (`3.30×`) | `T=0.0` EN Struct **`507.94`** (`11.24`), KO Code **`419.38`** (`9.10`) · `T=0.7` KO Struct **`407.36`**, `C=16` **`793.01 tok/s`** |
| **Gemma 4 12B** | Uncensored (Heretic) | [`karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | `VTQ_T4` `5.73 GiB` · `VTQ_T5` `7.12 GiB` + `DFlash` `358 MiB` | `1× 16GB Full-VRAM` · AR `73.18` *(v0.1.4)* | EN Struct **`436.39`** (`10.20`) · Code **`326.27`** (`7.73`) · KO Struct **`490.60`** · JSON **`331.85 tok/s`** |
| **Gemma 4 31B** | 公式オリジナル | [`karwin7664/VX-Gemma-4-31B-it-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | 混合 `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `1× 16GB` (`T3P5`) · AR **`33.10`** · 32K PF **`680`** (`3.75×`) | `T=0.0` EN Struct **`253.68`** (`13.64`), KO Code **`175.33`** (`9.55`) · `T=0.7` KO Code **`159.84 tok/s`**（`2× 16GB` AR **`51.31`**） |
| **Gemma 4 31B** | Uncensored (Heretic) | [`karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | 混合 `VTQ_T3/T3P5` `12.05 GiB` · `VTQ_T4` `14.76 GiB` + `DFlash` `756 MiB` | `1× 16GB Full-VRAM` · AR `30.52` *(v0.1.4)* | EN Struct **`235.60`** (`13.42`) · Code **`149.99`** (`8.79`) · KO Struct **`247.69`** · Code **`166.87 tok/s`** |
| **Qwen3-32B** | 公式オリジナル | [`karwin7664/VX-Qwen3-32B-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `1× 16GB` (`T3`, AR **`34.74`**) · `32GB` (`T4`) · `2× 16GB` (AR **`52.88`**) | `16GB` EN Struct **`207.73`** (`11.24`), EN Code **`156.24`**, KO Code **`157.05`** · `32GB` **`226.88`** · `2× 16GB` EN Code **`172.90 tok/s`** |
| **Qwen3-32B** | Uncensored (Abliterated) | [`karwin7664/VX-Qwen3-32B-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | `VTQ_T3` `12.46 GiB` · `VTQ_T4` `15.74 GiB` + `DFlash` `1.23 GiB` + `0.6B` `299 MiB` | `1× 16GB Full-VRAM` (`VTQ_T3`) · AR `33.88` *(v0.1.4)* | EN Code **`184.41`** (`9.44`) · Struct **`172.92`** (`8.79`) · KO Code **`147.08 tok/s`** |
| **Llama-3.3-70B** | 公式オリジナル | [`karwin7664/VX-Llama-3.3-70B-Instruct-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `1× 32GB` (AR **`15.30`**) · `2× 16GB TP=2` Full-VRAM (AR **`26.10`**) | `32GB` `T=0.0` EN Struct **`84.19`** (`10.05`), KO Schema **`65.21`**, `T=0.7` **`78.75`** · `2× 16GB` KO Struct **`84.75`**, `T=0.7` Prose **`44.67 tok/s`** |
| **Llama-3.3-70B** | Uncensored (Abliterated) | [`karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ`](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | `VTQ_T3` `26.63 GiB` · `VTQ_T4` `33.89 GiB` + `Llama-3.2-1B` `615 MiB` | `1× 32GB Full-VRAM` (スピル `0%`) · AR `15.41` *(v0.1.4)* | EN Struct **`63.36`** (`6.89`) · Code **`49.44`** (`5.61`) · JSON **`61.23`** · KO JSON **`60.84 tok/s`** |

- **ベンチマーク計測規約**: `sparkDash` EN / KO（Best-of-3、100% ロスレス `--no-relax`）で検証しています。括弧内の数値は `E[τ]` です。全 10 ドメインの `T=0.0`/`T=0.7`、Pure Prefill（`4K/16K/32K`）、および `2× V100-16GB TP=2` の詳細は [マルチモデル Dense ベンチマーク (`v0.1.5`)](#マルチモデル-dense-最適化--実機シリコンベンチマーク-v015) を参照してください。

---

## クイックスタート

### 1. ビルド済みリリースのダウンロード（`v0.1.6` Linux `sm_70`）またはソースビルド

```bash
# オプション A: ビルド済み Linux x86_64 Volta sm_70 バイナリ（CUDA 12.x）
curl -LO \
  https://github.com/wjsghk7664/VoltaXceed-Dense/releases/download/v0.1.6/voltaxceed-dense-v0.1.6-linux-x86_64-sm70.tar.gz
tar -xzf voltaxceed-dense-v0.1.6-linux-x86_64-sm70.tar.gz
export VXD=./vxd

# オプション B: ソースからビルド（CUDA 12.8 / 12.9、-Werror クリーン）
cmake -B build-sm70 -DCMAKE_BUILD_TYPE=Release -DVXD_CUDA_ARCH=70-real -DVXD_WERROR=ON
cmake --build build-sm70 -j
export VXD=./build-sm70/vxd

# 検証: 15/15 CUDA ホストテスト & 1-GPU / TP=2 / TP=4 トポロジ全体の GPU カーネルチェック（失敗 0 件）
./build-sm70/vxd-host-tests
"$VXD" kcheck --device 0                         # シングル GPU (40/40)
"$VXD" kcheck --devices 0,1                      # デュアル GPU TP=2 (NVLink / PCIe P2P / Host)
"$VXD" kcheck --devices 0,1,2,3                  # クアッド GPU TP=4 (--tp-link auto|p2p|pcie|host)
```

### 2. `VTQ` 重みのダウンロード（または HuggingFace からの変換）

```bash
# 推奨の 4.125 bpw（V100 16GB スイートスポット: テキスト本体 + DFlash-2 + Vision mmproj）
hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw --local-dir ./vtq_models

# または 3.625 bpw（16GB Full-VRAM + 50L Vision）/ 5.125 bpw（32GB ニアロスレス）:
# hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw --local-dir ./vtq_3.6bpw
# hf download karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw --local-dir ./vtq_5.1bpw
```

<details>
<summary><b>手動での HuggingFace &rarr; VTQ 変換コマンド</b></summary>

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

### 3. CLI・Vision・Pure Prefill・OpenAI サーバーの実行

```bash
# 1. Pure Prefill ベンチマーク（4K / 16K / 32K、Best-of-3、サーマルクールダウン指定可）
"$VXD" vx-prefill \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf --drafter none \
  --prefill-only 4096 --prefill-only 16384 --prefill-only 32768 \
  --reps 3 --cooldown-temp 58 --device 0

# 2. マルチモーダル Vision + DFlash-2 CLI 推論（--vision-mode auto|vram|hybrid|stream）
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf --vision-mode auto \
  --image photo.png --ctx 32768 --max-tokens 256 --temp 0.0 \
  --prompt "Describe this image concisely."

# 3. 2-GPU / 4-GPU テンソル並列（TP=2 / TP=4）+ シャーディング版 DFlash-2（--tp-link auto|p2p|pcie|host）
#    Zero-Fence NVLink LL16 + RS-AG、PCIe P2P CTA-TORQ + 2-Step Bulk RS-AG、または非 P2P Host-TORQ を自動適用
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --max-tokens 256 --temp 0.0 --devices 0,1,2,3 \
  --prompt "Write a fast binary search in Python with unit tests."

# 4. 対話型マルチターン端末 REPL
#    ライブストリーミング + 自動 KV プレフィックス再利用 + /help /reset /system /image /stats
"$VXD" chat \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --ctx 32768 --devices 0,1

# 5. マルチリクエスト Continuous Batching: バッチ版 DFlash-2（C=2..16）または Single-Pass M=32 Q4-FWHT（C=32）
#    --devices auto は GPU を自動検出し、NVLink > PCIe P2P > Host の優先順で空き GPU を選定・スロット数を最適化
"$VXD" run \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --devices auto --ctx 4096 --max-tokens 256 --kv-q8 --concurrency 8 \
  --prompt "Write a fast binary search in Python with unit tests."

# 6. 本番対応 OpenAI 互換 HTTP/1.1 Keep-Alive + SSE サーバー + Web Playground
#    URL: http://localhost:8080 · 自動プランナー: --devices auto, --max-slots auto|1..32, --dflash-slots auto|off|1..16
#    フラグ: --chunked-prefill 512, --kv-q8|--kv-q4, 複数指定可 --lora <adapter.gguf>[:scale], --allow-remote-images
#    ルート: /v1/chat/completions, /v1/completions, /v1/embeddings, /tokenize, /detokenize, /slots, /metrics
"$VXD" serve \
  --model ./vtq_models/muse_glimmer_1_5_30b_vtq_t4.gguf \
  --drafter ./vtq_models/muse_glimmer_1_5_30b_dflash2_vtq_t4.gguf \
  --mmproj ./vtq_models/muse_glimmer_1_5_30b_mmproj_vtq_t5.gguf \
  --vision-mode auto --host 0.0.0.0 --port 8080 --ctx 32768 \
  --devices auto --max-slots auto --dflash-slots auto --chunked-prefill 512
```

---

## 商用サービングと Continuous Batching および推論機能

- **単調増加 Continuous Batching（`C = 1..32`）— Single-Pass `M=32` Volta `VTQ-QP` + マルチスロット・バッチ版 `DFlash-2`**:
  - **Single-Pass `M = 17..32` レジスタ再利用 Tensor Core カーネル（`k_vtq_qp_tc_m32_sm70`）**:
    - 各 VTQ 重みタイルを FP16x2 レジスタへ一度だけ展開し、4 つのトークンオクテット（計 `32` トークン）全体で再利用します。
    - **`STACK: 0`、`REG <= 128`、`2 CTAs/SM`**（`33.5 KiB` SMEM）で動作し、`C=32` の頭打ちを `700 → 961.90 tok/s`（**`+37.4%`**、`33.4 ms/step`）まで引き上げます。
  - **マルチスロット・バッチ版 `DFlash-2` + スロット別 `SuffixTree`（`C = 2..16`）**:
    - `B` 個のアクティブスロットを 1 つの `M <= 32` CUDA Graph 化 `propose_batch` + `evaluate_batch_spec` + ロスレス `verify_batch_spec_chain` ウェーブ（`T=0.0` および `T=0.7` SpecInfer）にまとめて処理します。
    - 低並列時のスループット落ち込みを解消（`C=4 code`: `228 → 545.30 tok/s`、**`+2.39×`**）し、あらゆるワークロードで **`C=1 → 2 → 4 → 8 → 16 → 32`** の厳密な単調スケーリングを実現します。
    - 連続長 `slot_df_valid_len` を追跡し、混在トラフィック下でも DFlash 同期済みドナー（`<0.1 ms` の D2D KV コピー）を優先選択します。
    - `vxd serve` の全アクティブスロットの 100% を高速化状態に保ちます（`C=4` SSE: `213 → 433.60 tok/s`、**`+2.03×`**）。
- **GPU トポロジ & VRAM 容量自動プランナー（`--devices auto`、`--dflash-slots auto|off|1..16`）**:
  - 可視な全 GPU とペア間のインターコネクト（**`NVLink P2P > PCIe P2P > Host-LL8`**）をプローブし、ビジーな GPU（空き `<2.5 GiB`）を自動スキップします。
  - モデルの正確な重みフットプリントに応じて、最適な 1-GPU 構成または `TP=2` ペアを選定します。
  - `max_slots`、`dflash_slots`、`batch_spec_m_cap`（Volta/Ampere NVLink および 1-GPU では `32`、Host-LL8 では `16`）、ドラフト深さ `K` を対称に算出します（`/health` と `/metrics` でリアルタイム参照可能）。
- **動的 Paged KV キャッシュ（`page_size = 16`）+ ゼロコピー・プレフィックスブロック共有**:
  - ハッシュ連鎖・参照カウント付きの物理 KV ブロック（`PagedKvPool`）に自動 Copy-on-Write および 1-GPU / `TP=2` 対応 GPU D2D SWA ドナーコピーを組み合わせています。
  - 実稼働の `2.5K` トークン共有システムプロンプトにおける TTFT を **`5.22×`** 短縮します（`1,080.1 ms → 207.1 ms`）。
- **Chunked Prefill インターリーブ（`--chunked-prefill 512`）+ 切断時の即時キャンセル**:
  - 512 トークン単位のプリフィルチャンクをアクティブな `decode_batch` ステップと交互実行するため、長文プロンプト投入時でもストリーミング中のユーザーをブロックしません。
  - **`5.92×` のテールレイテンシ削減**を達成しています（`2,801` トークン / `1,583 ms` の重いプリフィル実行中も `p50 ITL = 14.98 ms`、`max ITL = 267.3 ms`）。
  - `poll()`/`WSAPoll()` により、切断されたクライアントのスロットを即座に解放します（`<0.6 s`）。
- **4-bit Rademacher-FWHT Mid-Riser KV キャッシュ（`--kv-q4`）**:
  - ブロック単位の対合変換 Rademacher-FWHT（`R = H_128 diag(s)`）+ 16 段階対称 mid-riser ニブル（`2u - 15`）+ RMS 最適クリッピング（`2.55×RMS`）を採用しています。
  - **`INT8` 比で KV VRAM を `-49%`**（`FP16` 比 `-74%`）削減し、**`131,072` トークン・32 スロットの KV プールを `620.5 MiB/GPU`** に収めます（FP16 比 `2.64 GiB` 削減）。
  - ロスレス `DFlash-2` のコード生成品質を維持します（**`328.55 tok/s`、`E[τ]=8.50`**）。
- **完全な OpenAI 標準 API・HTTP/1.1 Keep-Alive・本番運用エンドポイント**:
  - 持続的 **HTTP/1.1 Keep-Alive**（1 接続あたり最大 128 リクエスト、アイドルタイムアウト 30 s）、**`n > 1`**（`1..16`）、および `/v1/completions` の文字列・トークン ID 配列バッチ入力に対応しています。
  - **`logprobs` / `top_logprobs`**（Chat は UTF-8 `bytes` 付き `0..20`、Completions は `0..5`）、および**厳密な制約付きツール引数 + `tools` と `response_format` の同時指定**をサポートします。
  - 運用・埋め込み系ルートも完備しています: **`POST /v1/embeddings`**（`mean`/`last` プーリング、L2 正規化、`float`/`base64`）、**`POST /tokenize`**、**`POST /detokenize`**、**`GET /slots`**、Prometheus 向け **`GET /metrics`**。
- **Gemma-4 小型 PLE（`E2B`/`E4B`）・ランタイム GGUF LoRA（`--lora`）・SSRF 対策済みリモート Vision・`vxd chat` REPL**:
  - **Per-Layer Embeddings（`ple_dim`）**の完全バインディングおよび 1-GPU / `TP=2` 実行に対応しています。
  - 7 種すべての射影（`wq/wk/wv/wgate/wo/gate/up/down`）に対し、複数指定可能な **`--lora <path.gguf>[:scale]`** をサポートします。
  - オプトインの **`--allow-remote-images`** では、厳密な DNS/IP SSRF ブロック（ループバック、プライベート、リンクローカル、IMDS、ULA、IPv4 射影アドレス）を適用します。
  - 自動マルチターン KV プレフィックス再利用（Turn-2 ヒット率 `93.6%`）を備えた対話型 **`vxd chat`** 端末 REPL を搭載しています。

<details>
<summary><b><code>v0.1.3</code> 2-GPU NVLink TP=2 &amp; シャーディング版 DFlash-2 ハイライト</b></summary>

- **2-GPU NVLink テンソル並列（`TP=2`、`--devices 0,1`、`--tp-link auto|p2p|host`）**:
  - 共有スピン起床 `DualRankExecutor` と非 P2P リンク時の自動 `Host-LL8` フォールバックを備えた Zero-Fence NVLink/P2P エンジン（`Tp2Impl`）。
  - `2× V100-16GB` 上で **`All-VTQ_T5`**（`16.64 GiB`、`28.37 dB`）が **100% Full-VRAM** 動作（`11.1 GiB/GPU`、各 GPU に `>4.8 GiB` の空き）。
  - **ダブルバッファ行スケール FP16 Prefill + 3-Way オーバーラップ**: `comm_stream` の P2P 転送を、融合済み `AddPeer + PostNorm + Res + Tap + NextNorm + FWHT` とオーバーラップ実行します。
  - `unpack_stream` の strip-0 プリフェッチと組み合わせ、`4K / 16K / 32K` で **`2,683.4 / 2,516.7 / 2,346.8 tok/s`**（`32K` で `1× V100` 比 **`2.01×` の超線形スケーリング**）を達成します。
- **2-GPU NVLink シャーディング版 `DFlash-2` ドラフター + 共有シャーディング LM Head**:
  - `w_fc`、全 5 層の `DFlash-2` レイヤー、KV キャッシュ、および Zero-Fence NVLink Top-K + LSE マージを、**同期されたデュアル GPU CUDA Graph** 内でシャーディング実行します。
  - ターゲット側のシャーディング済み `d_output_head`（`[101024, 101024]`）を直接共有することで、ドラフトレイテンシを **`-37% 〜 -43%`** 削減します（`6.33 ms → 3.62–3.97 ms/round`）。
  - Rank 0 側の重複フルヘッドを排除し（GPU 0 で **`-1.0 GiB` VRAM** 削減）、`9,780 / 9,668 MiB` の対称な VRAM 使用量を実現します。
- **Multi-CTA `LL16-F16` + 均等 `VTQ-QP` Split-K（`SK=2`）+ ロスレス AVX2 `T=0.7` Verify**:
  - 決定論的な自己リセット型 `Tp2RowBar`（`r0r1_mm=0` でビット一致、`cudaMemset` 0 回、CUDA Graph 対応）を備えた Volta ネイティブ 10-bit `FP16x2`（`±65504` クランプ）Multi-CTA 融合 AllReduce。
  - `VoltaSplitKScratch::kMaxRows = 20480` と均等な `(s * nb) / S` Split-K（デフォルト `SK=2`）を追加しました。
  - `verify_specinfer_tree_sample` に、ロスレス AVX2 FMA Cephes `expf` 読み取り専用 `(max, Z)` リダクションと遅延実体化を実装しています。
  - `T=0.7` の `DFlash-2` を最大 **`+40.2%`** 高速化しました（EN `structured`: `325.63 → 456.65 tok/s`、KO `structured`: `287.99 → 401.81 tok/s`）。
- **Dense アーキテクチャ対応 & マルチ GPU コンバーター**:
  - Llama-3 スムースステップ RoPE スケーリング（`rope.scaling.type="llama3"`）および Qwen 2.5/3・Llama-3 チャットテンプレートを追加しました。
  - プランナープリセット: `gemma4-12b`、`gemma4-31b`、`qwen3-32b`、`llama3-70b`、`muse-glimmer-30b`。
  - マルチ GPU 標準アテンション向け `VTQ`/`FITQ` コンバーター（`tools/vtq128/convert_hf_dense_vtq.py`）とネイティブ `sparkDash` `"items"[0]` JSON ローダーを追加しました。
  - cuBLAS 自動検出（`VXD_CUDATOOLKIT_LIBDIR` + `BUILD_RPATH`）。
  - テストスイートを **`vxd-host-tests` 11/11 PASS**、**`vxd kcheck --devices 4,5` 45/45 PASS（`0 failures`）** へ拡充しました。

</details>

<details>
<summary><b><code>v0.1.2</code> サーバー / ツール / Vision の堅牢化 &amp; マルチ NUMA ハイライト</b></summary>

- **Muse-Glimmer 1.5 推論パース & ATEM OpenAI ツール呼び出し**:
  - `vxd serve` と `vxd run` の双方に `MuseStreamParser`（`to=self`/`to=user`/`to=commentary`/`to=<tool>`）を適用し、思考文やヘッダーの漏洩を解消しました。
  - 完全な ATEM `<atem:function_calls>` OpenAI ツール呼び出し（`tools`、`tool_choice`、`role: "tool"`、ストリーミング/非ストリーミング `tool_calls`、`finish_reason: "tool_calls"`）に対応しました。
- **HTTP サーバーの堅牢化 & 完全 OpenAI 仕様準拠**:
  - 全ルート（`/chat/completions` を含む）での `--api-key` 認証、HTTP 画像の `data:` 限定（`--allow-local-images` はオプトイン）、`stbi_info_from_memory` による PNG ボム防御、localhost 限定 CORS。
  - 30 秒ソケットタイムアウト、最大 64 同時接続と結合シャットダウン、`poll()` + IPv6 `getaddrinfo()`、`Expect: 100-continue`、厳格な `Content-Length`/chunked TE 処理。
  - `HEAD /health`、`GET /v1/models/{id}`、`POST /v1/completions`、`include_usage`、およびロスレスな `vxd serve` デフォルト値（`0.0 / 0.0`）に対応しました。
  - 全 OpenAI サンプラー（`top_p`、`top_k`、`min_p`、各種ペナルティ、`logit_bias`）と機能強化版 Web Playground（API キー、Stop ボタン、`auto` 推論エフォート）を備えています。
- **トークナイザー・JSON Schema 文法制約 & SpecInfer**:
  - `O(L log L)` BPE、RFC 3629 UTF-8 `U+FFFD` 対応 `StreamDecoder` および `json_escape()`、サロゲートペアのデコードに対応しました。
  - `JsonSchemaGrammar`（256B 超のキー、`enum`/`const`/nullable/`$ref`/`anyOf`、再帰/キャッシュ上限）、`T > 0` 文法制約 SpecInfer の修正、共有ターゲットバケット EWMA 永続化を実装しました。
- **マルチ NUMA CPU オフロード・WDDM/NVML プランナー & 安全性**:
  - `num_threads < numa_nodes` 時の `CpuFfnPool` ストライプクランプ（`vxd kcheck` **22/22 PASS**）と、`FITQ_T2/T2P5/T3` AVX2 の `kBiasInt <= 30` ガードを修正しました。
  - 重複していた WDDM `-1024 MiB` 控除を削除し、NVML PCI バス ID 照合、`--vram-margin-mb`、`mmproj` 用予約を追加しました。
  - 厳格な境界外（OOB）チェック、`ev_embd_raw_copied` 同期、Windows UTF-8 CLI argv 処理を追加しました。

</details>

<details>
<summary><b><code>v0.1.1</code> カーネル最適化ハイライト</b></summary>

- **専用カーネル `k_flash_tree_attention_d128`**: `4.7 KiB` SMEM（旧 `18.5 KiB`）、`o_acc[4]`、Volta SFU `__expf`、分岐なし SWA リングラップにより Decode/Tree FlashAttention を **`1.53×–1.65×`** 高速化しました。
- **104 箇所の融合 `PostNorm + Residual + NextRMSNorm + FWHT-128/2×64`**: 全 52 層 + FinalNorm にわたる `PostNorm+Res` 実行時間を `0.94 ms` → **`0.015 ms/step`** へ短縮しました。
- **Volta `sm_70` `SPLIT_K`（`2×SMs`）+ 除算なし SMEM-X `m16`**: verify ステップを `39.68 ms` → **`31.63 ms/step`（`-20.3%`）** へ短縮しました。
- **デュアルレジーム過信ツリー較正**: べき乗則 `p^cal_exp` と Root/Step-1 広幅分岐パッキングにより、高ヒット領域の長鎖を維持しつつ散文（prose）でも高速化します（100% ロスレス）。

</details>

---

## マルチ GPU TP=2 & TP=4 Extreme Collectives & 6 トポロジベンチマーク (`v0.1.6`)

`v0.1.6` では、テンソル並列ランタイム全体（`DualRankExecutor`、`Tp2Impl`、`DFlashDrafter::Tp2Impl`、`DensePlanner`、`vxd serve`、`vxd kcheck`）を **NVLink**、**PCIe P2P（`PIX`）**、および **非 P2P PCIe（`NODE`/Host）**ファブリック上の **`W ∈ {2, 4}`** へと一般化しました（`--devices d0,d1[,d2,d3]`、`--tp-link auto|p2p|pcie|host`）。

- **Zero-Fence 128-bit NVLink `LL16` + パケットパイプライン化 2 フェーズ `RS-AG LL16`（`W ∈ {2, 4}`）**:
  - アライン済み 16 バイト volatile 読み書き（`st/ld.volatile.global.v4.u32`、`6× FP16 + seq` または `3× FP32 + seq`）を採用し、**`MEMBAR.SYS` ゼロ・フラグ RTT ゼロ**のまま、`PostNorm + Residual + LayerScalar + BF16 Tap + NextRMSNorm + FWHT` およびパケットパイプライン化 2 フェーズ Reduce-Scatter → AllGather（フェーズ間の CTA バリア `0` 回）とエンドツーエンドで融合しています。
  - **Muse-Glimmer-30B `NVLink 4-GPU`** において、**`739.30 tok/s`**（`T=0.0`、`E[τ]=12.14`、フェンス付き TORQ 比 **`+48.7%`**）、Pure AR **`96.06 tok/s`**、`4K` Prefill **`4,576.3 tok/s`**、`C=16` で **`1,093.00 tok/s`**（`DFlash-2` ドラフト `124.2 → 58.9 ms`、`2.11×` 高速化）を引き出します。
- **CTA シャーディング 2 フェーズ `RS-AG CTA-TORQ` + 2-Step Bulk `RS-AG` Prefill（`PCIe 4-GPU PIX`）**:
  - ターゲットデコードとシャーディング版 `DFlash-2` の双方で、`3×` All-to-All による PCIe スイッチ輻輳を 2 フェーズ CTA シャーディング Reduce-Scatter/AllGather（`owner = cta_id & 3`、PCIe ワイヤ転送量を `2.0×` 削減）へ置き換え、さらに `TP=4` プリフィル向けに 2-Step パイプライン化 Bulk `RS-AG` を導入しました（`PCIe 4-GPU PIX` で **`+79.7%`**、`544 → 978.5 tok/s`）。
  - **`PCIe 4-GPU PIX`** の `structured_c1` を初期 `215.72 → 427.44 tok/s`（**`+98.1%`**）へ引き上げ、`Llama-3.3-70B` の PCIe 4-GPU Pure AR では **`40.34 tok/s`**（`NVLink 4-GPU` の `42.61 tok/s` に対して **94.7%**）に到達しています。
- **Zero-CPU Cross-DMA & AVX2-F16C `HostBulkReducePool`（`非 P2P PCIe NODE / Host`）**:
  - 非 P2P デュアル GPU PCIe `NODE` 環境における CPU ホストステージングのボトルネックを、直接クロス GPU ピン留め DMA によって解消しました（`2× V100-16GB NODE` の `4K/16K/32K` Prefill で **`1,662.1 / 1,593.5 / 1,470.7 tok/s`** を記録し、`PCIe 2-GPU PIX` の `1,661.2 tok/s` に匹敵）。`4-GPU Host` ではマルチスレッド AVX2+F16C リダクションを実行します。
- **パイプライン化トークンリング Full-Logits D2H（`world > 2`、`T > 0` & 文法制約ガイド）**:
  - 4 系統同時転送による PCIe スイッチ／ルート DMA 調停スラッシング（`12.9–16.8 MB` の FP32 語彙シャードで 1 ラウンド `13.6–17.3 ms` → `~1.1 ms`）を解消しつつ、rank `r` の `std::memcpy` と rank `r+1` の D2H 転送をオーバーラップします（TP=2 は並列転送を維持）。
  - `NVLink 4-GPU` の `T=0.7` および `json_guided_c1` を全ドメインで **`+40.1% 〜 +53.2%`** 高速化（`EN structured T=0.7`: `411.68 → 600.99 tok/s`、`EN json_guided T=0.0`: `235.58 → 339.90 tok/s`）し、`PCIe 4-GPU PIX` でも **`+18.5% 〜 +29.9%`** の向上を達成しました。
- **全 5 ハードウェアトポロジで検証完了**: `vxd-host-tests`（MSVC `/W4 /WX` `12/12`、Linux Host `-Werror` `12/12`、Linux CUDA `-Werror` `14/14`）および `vxd kcheck` にて、`NVLink 4-GPU`、`NVLink 2-GPU`、`PCIe 4-GPU PIX`、`PCIe 2-GPU PIX`、`PCIe 4-GPU Host`、`PCIe 2-GPU NODE` すべて **0 failures** を確認済みです。

### 1. 6 トポロジ・スケーリングマトリクス — `Muse-Glimmer-1.5-30B VTQ_T4` + `DFlash-2`（100% Full-VRAM、Best-of-3、ロスレス `--no-relax`）

すべての実測は **`sparkDash` EN + `sparkDash-KO`**、`256` トークンデコード（`reps=3`、ウォームアップ除外、`--no-relax`）、`vxd vx-prefill` による Pure Prefill、および **`Tesla V100-SXM2-16GB`（`300 W` TDP）** で実施しています。

| トポロジ · リンクプロトコル | Pure Prefill (`4K / 16K / 32K`) | Pure AR (`EN / KO`) | `DFlash-2` `T=0.0` EN (`Struct / Code / Prose / JSON / Guided`) | `DFlash-2` `T=0.7` EN (`Struct / Code / Prose / JSON / Guided`) | `DFlash-2` `T=0.0` KO (`Struct / Code / Prose / JSON / Guided`) | `C=16` バッチ `DFlash-2` (`Struct / Code`) |
| :--- | ---: | :---: | :--- | :--- | :--- | ---: |
| **`1× V100-16GB`** *(ベースライン)* | `1,462.8 / 1,327.7 / 1,168.2` | `39.70` | `362.92 / 260.21 / 96.94 / 156.39 / 149.36` | — | `359.35 / 247.76 / 63.53 / 182.70 / 179.79` | — |
| **`PCIe 2-GPU NODE`** *(非 P2P `Host-TORQ`)* | `1,662.1 / 1,593.5 / 1,470.7` | `59.75 / 56.61` | `352.20` (`12.14`) / `214.69` (`6.89`) / `125.03` (`3.75`) / `230.03` (`7.73`) / `186.73` (`6.71`) | `351.82` (`15.00`) / `184.15` (`6.71`) / `103.89` (`3.36`) / `183.21` (`7.08`) / `217.49` (`9.81`) | `300.68` (`10.20`) / `201.16` (`6.71`) / `81.86` (`2.43`) / `185.00` (`5.93`) / `215.08` (`8.50`) | `526.84 / 486.40 tok/s` |
| **`PCIe 2-GPU PIX`** *(`PCIe-P2P-TORQ-F16`)* | `1,661.2 / 1,589.2 / 1,518.3` | `60.71 / 60.18` | `383.50` (`12.14`) / `259.95` (`7.97`) / `138.94` (`3.81`) / `259.98` (`7.97`) / `199.52` (`6.71`) | `383.54` (`15.00`) / `206.70` (`6.89`) / `118.22` (`3.49`) / `210.21` (`7.73`) / `238.03` (`9.81`) | `337.31` (`10.20`) / `217.39` (`6.38`) / `89.37` (`2.38`) / `209.02` (`5.93`) / `233.98` (`8.23`) | `620.89 / 569.52 tok/s` |
| **`NVLink 2-GPU`** *(`NVLink-LL16-F16`)* | `2,690.2 / 2,506.7 / 2,331.5` | `63.28 / 62.74` | `456.54` (`12.14`) / `288.75` (`7.50`) / `162.11` (`4.25`) / `290.29` (`7.73`) / `243.19` (`7.29`) | `455.73` (`15.00`) / `257.85` (`7.50`) / `145.81` (`3.70`) / `242.90` (`7.29`) / `287.51` (`10.20`) | `480.87` (`12.75`) / `241.46` (`6.07`) / `105.87` (`2.41`) / `249.98` (`6.22`) / `278.22` (`8.23`) | `783.61 / 722.72 tok/s` |
| **`PCIe 4-GPU Host`** *(非 P2P `Host-TORQ`)* | `247.4 / 247.2 / —` | `73.71` | `344.00` (`12.14`) / `218.15` (`6.89`) / `127.86` (`3.81`) / `230.45` (`7.73`) / `159.17` (`6.38`) | — | — | — |
| **`PCIe 4-GPU PIX`** *(`PCIe-P2P-TORQ-F16` + `RS-AG`)* | `978.5 / 965.8 / 953.2` | `78.85 / 78.13` | `427.44` (`12.14`) / `269.85` (`7.97`) / `150.18` (`3.75`) / `264.20` (`7.73`) / **`222.84`** (`7.08`) | **`392.59`** (`15.00`) / **`251.65`** (`9.11`) / **`131.69`** (`3.49`) / **`221.04`** (`7.50`) / **`257.81`** (`10.20`) | `377.75` (`10.20`) / `231.60` (`6.22`) / `108.20` (`2.55`) / `229.21` (`5.93`) / **`245.47`** (`7.97`) | **`648.38 / 600.81 tok/s`** |
| **`NVLink 4-GPU`** *(`NVLink-LL16-F16` + `RS-AG`)* | **`4,576.3 / 4,294.5 / 3,607.7`** | **`96.06 / 95.06`** | **`739.30`** (`12.14`) / **`424.98`** (`7.29`) / **`220.95`** (`4.05`) / **`419.34`** (`7.50`) / **`339.90`** (`7.29`) | **`600.99`** (`15.00`) / **`298.59`** (`5.80`) / **`191.27`** (`3.45`) / **`335.80`** (`7.29`) / **`361.23`** (`9.44`) | **`665.08`** (`11.09`) / **`366.13`** (`6.54`) / **`159.21`** (`2.87`) / **`392.77`** (`7.50`) / **`352.49`** (`7.73`) | **`1,093.00 / 970.31 tok/s`** |

- **`NVLink 4-GPU` KO `T=0.7`（`Muse-30B + DFlash-2`、ロスレス）**: Struct **`533.70`** (`11.09`)、Code **`410.43`** (`8.50`)、Prose **`136.67`** (`2.36`)、Free JSON **`357.48`** (`7.29`)、Guided JSON **`413.73 tok/s`** (`11.09`)。
- **`PCIe 4-GPU PIX` KO `T=0.7`（`Muse-30B + DFlash-2`、ロスレス）**: Struct **`335.21`** (`11.09`)、Code **`247.41`** (`8.23`)、Prose **`93.38`** (`2.58`)、Free JSON **`218.40`** (`7.08`)、Guided JSON **`276.72 tok/s`** (`11.09`)。
- *補足*: `NVLink 4-GPU`（`1× V100` vs `4× V100`）は、Pure Prefill（`4K`）で **`3.13×`**、`32K` で **`3.09×`**、Pure AR で **`2.42×`**、Solo `DFlash-2` で **`2.04×`**（`362.92 → 739.30 tok/s`）のスケーリングを達成しています。

### 2. マルチモデル TP=4 / TP=2 Full-VRAM マトリクス — `Llama-3.3-70B`・`Qwen3-32B`・`Gemma-4-31B`（`VTQ_T4`、Best-of-3、ロスレス `--no-relax`）

`4× V100-16GB` では、**`Llama-3.3-70B-Instruct VTQ_T4`（`33.89 GiB`）+ `Llama-3.2-1B` Companion + `16K–36K` `INT8` KV** が **100% Full-VRAM（`10.8–12.3 GiB/GPU`、CPU オフロード `0%`）** に収まり、Solo ロスレスで **`224.14 tok/s`**（`T=0.0`）/ **`188.84 tok/s`**（`T=0.7`）、`C=16`（`131K` Paged KV プール）で **`457.98 tok/s`** に到達します。

| モデル (`VTQ_T4`) · トポロジ · ドラフター | Pure Prefill (`4K / 16K / 32K`) | Pure AR (`EN / KO`) | Temp | EN `structured` | EN `code` | EN `prose` | EN `json` *(自由形式)* | EN `json_guided` *(スキーマ制約)* | KO `structured` | KO `code` | KO `prose` | KO `json` *(自由形式)* | KO `json_guided` *(スキーマ制約)* |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Llama-3.3-70B `VTQ_T4`**<br>`NVLink 4-GPU` · `1B Companion` | **`1,850.9 / 1,311.9 / 897.7`** | **`42.61 / 41.16`** | `T=0.0`<br>`T=0.7` | **`224.14`** (`12.75`)<br>**`188.84`** (`12.14`) | **`158.89`** (`9.44`)<br>**`136.68`** (`8.79`) | **`111.08`** (`4.90`)<br>**`98.63`** (`4.64`) | **`164.53`** (`8.79`)<br>**`146.37`** (`9.44`) | **`142.79`** (`8.79`)<br>**`131.40`** (`8.79`) | **`154.62`** (`5.57`)<br>**`134.47`** (`5.57`) | **`173.61`** (`10.30`)<br>**`156.59`** (`10.84`) | **`74.65`** (`2.87`)<br>**`66.79`** (`2.71`) | **`167.96`** (`9.44`)<br>**`134.22`** (`8.50`) | **`166.93`** (`11.09`)<br>**`133.29`** (`9.81`) |
| **Llama-3.3-70B `VTQ_T4`**<br>`PCIe 4-GPU PIX` · `1B Companion` | `484.4 / 458.1 / 427.2` | `40.34 / 40.35` | `T=0.0`<br>`T=0.7` | **`164.74`** (`12.14`)<br>**`145.58`** (`12.14`) | **`119.55`** (`8.50`)<br>**`110.47`** (`9.11`) | **`87.91`** (`4.81`)<br>**`80.04`** (`4.64`) | **`116.11`** (`7.50`)<br>**`114.10`** (`8.23`) | **`108.23`** (`7.97`)<br>**`110.75`** (`9.11`) | **`111.50`** (`4.88`)<br>**`109.76`** (`5.57`) | **`128.17`** (`9.81`)<br>**`109.39`** (`7.72`) | **`62.82`** (`3.11`)<br>**`56.79`** (`3.00`) | **`122.99`** (`9.11`)<br>**`112.50`** (`8.79`) | **`117.93`** (`9.44`)<br>**`107.31`** (`9.11`) |
| **Qwen3-32B `VTQ_T4`**<br>`NVLink 4-GPU` · `DFlash` | **`3,684.8 / 2,130.4 / 1,445.0`** | **`89.74 / 85.03`** | `T=0.0`<br>`T=0.7` | **`604.58`** (`10.62`)<br>**`495.26`** (`11.09`) | **`482.24`** (`8.50`)<br>**`380.77`** (`8.34`) | **`243.93`** (`3.75`)<br>**`181.28`** (`3.04`) | **`352.66`** (`6.22`)<br>**`328.41`** (`6.89`) | **`274.44`** (`5.54`)<br>**`242.07`** (`5.20`) | **`532.56`** (`9.44`)<br>**`514.31`** (`11.59`) | **`476.52`** (`8.50`)<br>**`319.26`** (`6.89`) | **`177.01`** (`3.11`)<br>**`136.77`** (`2.32`) | **`374.62`** (`6.71`)<br>**`308.78`** (`6.71`) | **`285.71`** (`6.07`)<br>**`324.21`** (`7.97`) |
| **Qwen3-32B `VTQ_T4`**<br>`NVLink 2-GPU` · `DFlash` | `2,062.8 / 1,513.9 / 1,119.2` | `57.67 / 56.83` | `T=0.0`<br>`T=0.7` | `373.17` (`10.62`)<br>`330.24` (`10.62`) | `233.34` (`6.38`)<br>`219.02` (`7.08`) | `152.78` (`3.64`)<br>`116.06` (`3.00`) | `212.72` (`5.93`)<br>`223.29` (`7.08`) | `180.33` (`5.10`)<br>`161.96` (`5.00`) | — | — | — | — | — |
| **Qwen3-32B `VTQ_T4`**<br>`PCIe 4-GPU PIX` · `DFlash` | `969.6 / 889.2 / —` | `75.42 / 73.97` | `T=0.0`<br>`T=0.7` | `352.38` (`10.62`)<br>`297.28` (`10.20`) | `267.62` (`7.73`)<br>`213.00` (`7.08`) | `157.31` (`3.59`)<br>`118.89` (`2.97`) | `203.59` (`5.67`)<br>`182.51` (`6.07`) | `194.17` (`5.00`)<br>`149.67` (`4.64`) | — | — | — | — | — |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`NVLink 4-GPU` · `DFlash` | **`3,715.5 / 2,925.6 / 2,105.9`** | **`84.21 / 82.67`** | `T=0.0`<br>`T=0.7` | **`650.13`** (`12.75`)<br>**`497.93`** (`13.42`) | **`365.87`** (`7.29`)<br>**`316.66`** (`8.50`) | **`213.06`** (`3.54`)<br>**`159.62`** (`3.15`) | **`330.09`** (`6.38`)<br>**`256.40`** (`6.38`) | **`312.61`** (`7.29`)<br>**`232.19`** (`6.54`) | **`719.40`** (`14.17`)<br>**`507.29`** (`14.17`) | **`486.73`** (`9.44`)<br>**`383.43`** (`10.20`) | **`132.58`** (`2.30`)<br>**`106.43`** (`1.99`) | **`347.50`** (`6.71`)<br>**`251.27`** (`6.38`) | **`301.19`** (`6.54`)<br>**`249.29`** (`7.50`) |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`NVLink 2-GPU` · `DFlash` | `2,149.7 / 1,756.4 / 1,426.4` | `55.99 / 55.29` | `T=0.0`<br>`T=0.7` | `425.78` (`12.75`)<br>`357.63` (`13.42`) | `229.31` (`6.71`)<br>`226.63` (`8.23`) | `142.38` (`3.49`)<br>`109.78` (`3.07`) | `208.20` (`5.93`)<br>`175.68` (`6.22`) | `219.45` (`6.89`)<br>`176.86` (`6.38`) | — | — | — | — | — |
| **Gemma-4-31B-IT `VTQ_T4`**<br>`PCIe 4-GPU PIX` · `DFlash` | `982.5 / 930.7 / —` | `71.39 / 70.28` | `T=0.0`<br>`T=0.7` | `397.73` (`12.75`)<br>`332.48` (`13.42`) | `236.98` (`7.73`)<br>`210.01` (`8.23`) | `147.70` (`3.59`)<br>`106.51` (`3.00`) | `211.42` (`6.22`)<br>`169.45` (`6.38`) | `209.90` (`6.54`)<br>`167.53` (`6.38`) | — | — | — | — | — |

- **`Llama-3.3-70B VTQ_T4` `C=16` Continuous Batching（`131K` Paged `INT8` KV、`100%` Full-VRAM、`T=0.0`）**:
  - **`NVLink 4-GPU`**: `code_c16` **`457.98 tok/s`**（`28.62/user`、`ITL 35.07 ms`、Pure AR 比 **`10.75×`**）、`structured_c16` **`308.00 tok/s`**（`19.25/user`、`ITL 30.15 ms`）。
  - **`PCIe 4-GPU PIX`**: `code_c16` **`309.06 tok/s`**（`19.32/user`、`ITL 51.97 ms`）、`structured_c16` **`219.45 tok/s`**（`13.72/user`、`ITL 38.46 ms`）。

---

## マルチモデル Dense 最適化 & 実機シリコンベンチマーク (`v0.1.5`)

`v0.1.5` では、`1× V100-SXM2-16GB (300 W)`、`1× V100-PCIE-32GB (250 W)`、および `2× V100-SXM2-16GB (TP=2, PCIe Host-LL8)` 上で、**Gemma-4（`12B-it` / `31B-it`）**、**Qwen3-32B**、**Llama-3.3-70B** に対して Volta `sm_70` カーネル・VRAM アリーナ・投機的デコーディングの完全パリティを実現しました。

- **ゼロスピル・ネイティブ Volta `m8n8k4` Large FlashPrefill（`HEAD_DIM=256/512`、`STACK: 0, LOCAL: 0`）+ Gemma-4 パックド `QKV` Prefill の解放**:
  - `32K` の Pure Prefill を Gemma-4 12B で **`3.30×`**（`562.1 → 1,857.5 tok/s`）、Gemma-4 31B で **`3.75×`**（`181.2 → 679.9 tok/s`）高速化しました。
- **ゼロ SMEM `k_qkv_prep_fast<128/256/512>` + 高速レジスタ Tree/Batch Attention + ビット一致融合 `AttnOut → VTQ 2×64 FWHT` + 高速 `VTQ_T3/T3P5` 3-bit ニブルデコーダー**:
  - `k_eq_v`、`v_norm`、proportional RoPE、Llama-3 スムースステップ RoPE をレジスタ上で統合し、`VTQ_T3/T3P5` の Pure AR デコードを **`+5.2% 〜 +8.9%`** 引き上げました。
- **統合 DFlash v1 GPU Top-16 Proposal（`STACK: 0`）+ Marginal-Correlation Floor + マルチスレッド・ゼロライト AVX2 `T=0.7` バッチ Verify**:
  - Gemma-4 12B/31B および Qwen3-32B のロスレス `T=0.7` DFlash スループットを **`+24% 〜 +98.6%`** 向上させ、Gemma-4 12B の `C=16 T=0.7` バッチサービングを `601.50 → 793.01 tok/s`（**`+31.8%`**）へ引き上げました。
- **単一スラブ・ゼロ VMM 断片化 `DeviceArena` / `Tp2DeviceArena` + 柔軟な `d_w_full_f16` スクラッチ + Companion Rank-0 VRAM バジェッティング + ライブ `cudaMemGetInfo` クランプ**:
  - レイヤーごとの CUDA 2 MiB VMM 丸めロス **`524–650+ MiB`** を回収し、Gemma-4 31B・Qwen3-32B・Llama-3.3-70B の 32K `--kv-q8` OOM や Llama-70B+1B の `8K --kv-q8` OOM を解消しました。さらに **Llama-3.3-70B `VTQ_T3` + `Llama-3.2-1B` Companion の `2× V100-16GB` 100% Full-VRAM 動作（`15.8 / 14.8 GiB`）** を実現しています。
- **Volta タイル認識・不偏 EMA 比率型 Companion Spec（`K ∈ {5,6,7,10,12,14,15}`）**:
  - `Llama-3.3-70B + 1B` における Jensen 下方バイアスと `M=9` の 2-pass 段差を解消し、ロスレス Companion デコードを **`+51.7%`**（`T=0.0`: `55.51 → 84.19 tok/s`）および **`+68.5%`**（`T=0.7`: `46.74 → 78.75 tok/s`）高速化しました。
- **自動 `TP=2` インターコネクト安全機構（`NativeAtomicSupported` + キャッシュ付き 150 ms 双方向 `LL16` プローブ + 早期離脱タイムアウトガード）**:
  - 非 NVLink デュアル GPU ホストでのマルチ SM PCIe `NODE` スピン待機デッドロックを防止（`0 ms` で `Host-LL8` へ自動フォールバック）しつつ、NVLink 環境ではフルスピードの `NVLink/P2P-LL16` を維持します。

### 1. 冷却検証済み Pure Prefill（`vxd vx-prefill`、`32K` ctx、Best-of-3、`v0.1.4` vs `v0.1.5`）

| モデル & ティア | ハードウェア & トポロジ | KV キャッシュ | `v0.1.4` (`4K / 16K / 32K`) | **`v0.1.5` (`4K / 16K / 32K`)** | 向上率 / 修正内容 |
| :--- | :--- | :---: | ---: | ---: | :--- |
| **Gemma-4 12B-it** (`VTQ_T4`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | `1,889.3 / 970.0 / 562.1` | **`2,916.2 / 2,323.0 / 1,857.5 tok/s`** | **`+54.4% / +139.5% / +230.5%` (`3.30×`)** |
| **Gemma-4 31B-it** (`VTQ_T3P5`) | `1× V100-SXM2-16GB` (`300 W`) | `Q4-FWHT` | `643.2 / 308.2 / 181.2` | **`1,034.8 / 838.1 / 679.9 tok/s`** | **`+60.9% / +171.9% / +275.2%` (`3.75×`)** |
| **Gemma-4 31B-it** (`VTQ_T3P5`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | *OOM* | **`959.8 / 788.2 / 644.6 tok/s`** | **32K Q8 OOM 解消 + フル `HMMA.884`** |
| **Qwen3-32B** (`VTQ_T3`) | `1× V100-SXM2-16GB` (`300 W`) | `Q4-FWHT` | `982.5 / 695.7 / 497.9` | **`984.7 / 697.7 / 498.4 tok/s`** | **`-540 MiB` VRAM 削減 (`16,059 → 15,519 MiB`)** |
| **Qwen3-32B** (`VTQ_T3`) | `1× V100-SXM2-16GB` (`300 W`) | `INT8` (`Q8`) | *OOM* | **`764.2` (4K) / `585.0` (16K) `tok/s`** | **32K Q8 3-Way Hybrid OOM 解消** |
| **Llama-3.3-70B** (`VTQ_T3`) | `1× V100-PCIE-32GB` (`250 W`) | `Q4-FWHT` | `510.1 / 408.7 / 309.8` | **`507.4 / 409.4 / 319.2 tok/s`** | **32K で `+3.0%`、`-186 MiB` VRAM 削減** |
| **Llama-3.3-70B** (`VTQ_T3`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | *OOM* | **`391.2 tok/s`** *(4K 3-Way Hybrid)* | **32K Q8 3-Way Hybrid OOM 解消** |
| **Gemma-4 31B-it** (`VTQ_T4`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | — | **`1,068.5 / 875.8 / 710.7 tok/s`** | `100%` Full-VRAM (`20.8 / 32 GiB`) |
| **Qwen3-32B** (`VTQ_T4`) | `1× V100-PCIE-32GB` (`250 W`) | `INT8` (`Q8`) | — | **`1,031.6 / 753.0 / 555.2 tok/s`** | `100%` Full-VRAM (`22.2 / 32 GiB`) |
| **Gemma-4 31B-it** (`VTQ_T4`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `INT8` (`Q8`) | — | **`1,165.0 / 1,031.7 / 895.2 tok/s`** | 対称 `10.9 / 10.9 GiB`、`1× 32GB` 比 **`+26.0%`** |
| **Qwen3-32B** (`VTQ_T4`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `INT8` (`Q8`) | — | **`1,143.1 / 941.7 / 736.8 tok/s`** | 対称 `11.6 / 11.6 GiB`、`1× 32GB` 比 **`+32.7%`** |
| **Llama-3.3-70B** (`VTQ_T3`) | `2× V100-SXM2-16GB` (`TP=2`, PCIe Host-LL8) | `Q4-FWHT` | — | **`540.9 / 469.2 / 397.5 tok/s`** | 対称 `15.8 / 15.8 GiB`、`1× 32GB` 比 **`+24.5%`** |

### 2. ロスレス投機的デコーディング A/B 比較（`v0.1.4` → `v0.1.5`、`sparkDash` EN + `sparkDash-KO`、Best-of-3、`--no-relax`）

すべての行は **100% ロスレス（`--no-relax`）** で、`192` トークン生成時の **`tok/s` (`E[τ]`)** を記載しています（`json_c1` = 自由形式 JSON、`json_guided_c1` = JSON Schema 文法制約）。

| モデル · ハードウェア · ドラフター | AR (`M=1`, code/prose) | Temp | EN `structured` | EN `code` | EN `prose` | EN `json` *(自由形式)* | EN `json_guided` *(スキーマ制約)* | KO `structured` | KO `code` | KO `prose` | KO `json` *(自由形式)* | KO `json_guided` *(スキーマ制約)* |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma-4 12B `VTQ_T4`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | **`75.54 / 75.93`**<br>*(v0.1.4: 73.6/71.0)* | `T=0.0` | **`507.94`** (`11.24`)<br>*+5.4%* | **`393.09`** (`8.68`)<br>*+2.6%* | **`177.25`** (`3.35`)<br>***+24.7%*** | **`245.57`** (`5.31`)<br>*+8.0%* | **`245.17`** (`5.62`)<br>***+39.5%*** | **`498.29`** (`11.24`)<br>*+6.5%* | **`419.38`** (`9.10`)<br>***+16.8%*** | **`124.18`** (`2.36`)<br>***+43.7%*** | **`259.90`** (`5.46`)<br>*+11.8%* | **`286.61`** (`7.64`)<br>***+41.7%*** |
| **Gemma-4 12B `VTQ_T4`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | *(同上)* | `T=0.7` | **`388.05`** (`10.61`)<br>***+39.4%*** | **`326.75`** (`9.10`)<br>***+38.9%*** | **`148.50`** (`3.18`)<br>***+79.7%*** | **`224.59`** (`5.62`)<br>***+51.8%*** | **`215.07`** (`6.16`)<br>***+80.2%*** | **`407.36`** (`11.24`)<br>***+47.2%*** | **`319.82`** (`8.30`)<br>***+38.6%*** | **`102.19`** (`2.20`)<br>***+98.6%*** | **`200.06`** (`5.16`)<br>***+42.7%*** | **`209.95`** (`6.16`)<br>***+66.3%*** |
| **Gemma-4 31B `VTQ_T3P5`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | **`33.10 / 30.61`**<br>*(v0.1.4: 30.4/28.3)* | `T=0.0` | **`253.68`** (`13.64`)<br>*+5.2%* | **`139.57`** (`7.07`)<br>*+9.3%* | **`78.61`** (`3.41`)<br>***+39.0%*** | **`114.01`** (`5.97`)<br>*-0.3%* | **`131.87`** (`6.82`)<br>***+16.9%*** | **`245.29`** (`13.64`)<br>*+5.9%* | **`175.33`** (`9.55`)<br>*-2.5%* | **`56.86`** (`2.62`)<br>***+49.8%*** | **`124.62`** (`6.59`)<br>*+11.4%* | **`124.81`** (`6.37`)<br>***+20.7%*** |
| **Gemma-4 31B `VTQ_T3P5`**<br>`1× V100-16GB` · `DFlash` (`8K Q8`) | *(同上)* | `T=0.7` | **`228.29`** (`13.64`)<br>***+37.0%*** | **`125.51`** (`7.35`)<br>*-3.9%* | **`62.86`** (`2.98`)<br>***+40.2%*** | **`105.52`** (`5.97`)<br>***+15.6%*** | **`113.61`** (`6.82`)<br>***+35.2%*** | **`228.27`** (`13.64`)<br>***+23.9%*** | **`159.84`** (`10.05`)<br>*+12.1%* | **`49.28`** (`2.36`)<br>***+70.5%*** | **`108.24`** (`6.37`)<br>*+12.8%* | **`116.60`** (`7.07`)<br>***+25.5%*** |
| **Qwen3-32B `VTQ_T3`**<br>`1× V100-16GB` · `DFlash` (`4K Q8`) | **`34.74 / 32.52`**<br>*(v0.1.4: 33.0/30.8)* | `T=0.0` | **`207.73`** (`11.24`)<br>*+2.1%* | **`156.24`** (`7.35`)<br>***+22.4%*** | **`81.97`** (`3.47`)<br>***+43.3%*** | **`113.65`** (`5.62`)<br>***+19.3%*** | **`99.46`** (`4.66`)<br>***+24.0%*** | **`202.88`** (`10.61`)<br>***+23.6%*** | **`157.05`** (`7.96`)<br>***+27.1%*** | **`57.49`** (`2.65`)<br>***+41.9%*** | **`132.90`** (`6.82`)<br>*+13.4%* | **`137.22`** (`7.07`)<br>***+18.3%*** |
| **Qwen3-32B `VTQ_T3`**<br>`1× V100-16GB` · `DFlash` (`4K Q8`) | *(同上)* | `T=0.7` | **`195.12`** (`10.61`)<br>***+24.7%*** | **`137.38`** (`7.35`)<br>***+32.9%*** | **`66.96`** (`3.13`)<br>***+48.4%*** | **`111.22`** (`6.37`)<br>***+20.1%*** | **`100.12`** (`5.79`)<br>*+8.9%* | **`171.90`** (`10.05`)<br>*+10.0%* | **`145.03`** (`8.30`)<br>***+31.3%*** | **`55.86`** (`2.62`)<br>***+63.4%*** | **`121.98`** (`7.35`)<br>***+22.2%*** | **`139.93`** (`7.96`)<br>***+41.7%*** |
| **Llama-3.3-70B `VTQ_T3`**<br>`1× V100-32GB` · `1B Companion` (`4K Q4`) | **`15.30 / 13.32`**<br>*(v0.1.4: 14.9/13.1)* | `T=0.0` | **`84.19`** (`10.05`)<br>***+51.7%*** | **`58.39`** (`6.28`)<br>***+23.8%*** | **`35.90`** (`3.60`)<br>*+12.9%* | **`46.81`** (`5.79`)<br>*+11.3%* | **`59.31`** (`8.68`)<br>***+23.3%*** | **`59.71`** (`7.80`)<br>***+63.4%*** | **`47.13`** (`5.31`)<br>*+12.3%* | **`23.47`** (`2.51`)<br>***+29.0%*** | **`55.99`** (`7.96`)<br>*+8.1%* | **`65.21`** (`10.05`)<br>***+45.9%*** |
| **Llama-3.3-70B `VTQ_T3`**<br>`1× V100-32GB` · `1B Companion` (`4K Q4`) | *(同上)* | `T=0.7` | **`78.75`** (`11.94`)<br>***+68.5%*** | **`47.03`** (`6.71`)<br>***+17.9%*** | **`27.94`** (`3.54`)<br>*81°C 定常時* | **`47.76`** (`6.59`)<br>*+5.1%* | **`55.38`** (`8.30`)<br>***+20.1%*** | **`45.97`** (`6.50`)<br>*+15.0%* | **`33.84`** (`4.15`)<br>*+5.6%* | **`21.91`** (`2.42`)<br>*+12.6%* | **`51.36`** (`7.64`)<br>*+7.3%* | **`48.62`** (`7.64`)<br>*+3.4%* |

- **Gemma-4 12B `C=16` バッチ DFlash（`1× V100-16GB`、`2K Q8`、ロスレス）**:
  - `T=0.0`: `structured_c16` **`956.07 tok/s`**（`59.75/u`、`E[τ]=1.98`、`ITL 33.47 ms`）、`code_c16` **`821.65 tok/s`**（`51.35/u`、`E[τ]=1.91`）。
  - `T=0.7`: `structured_c16` **`793.01 tok/s`**（`v0.1.4` の `601.50` 比 **`+31.8%`**、`ITL 53.20 → 40.35 ms`）、`code_c16` **`698.35 tok/s`**（`v0.1.4` の `567.03` 比 **`+23.2%`**）。
- **Llama-3.3-70B `8K --kv-q8` + `1B Companion` の OOM 解消（`1× V100-32GB`、`code_c1`、`T=0.0`）**: `v0.1.4` *OOM* → `v0.1.5` **`68.69 tok/s`**（`E[τ]=8.47`、ロスレス）。

### 3. `1× V100-PCIE-32GB` & `2× V100-SXM2-16GB (TP=2, PCIe Host-LL8)` Full-VRAM マトリクス（`v0.1.5`）

PCIe `NODE` トポロジ構成の AMD EPYC ホスト上で計測しています（NVLink なし — `vxd` は追加フラグ不要かつ `0 ms` で `Host-LL8` を自動検出）。

PCIe `Host-LL8` 経由であっても、`2× V100-16GB` により **Gemma-4 31B `VTQ_T4`**、**Qwen3-32B `VTQ_T4`**、および **Llama-3.3-70B `VTQ_T3` + `Llama-3.2-1B` Companion** を 100% Full-VRAM（オフロード `0%`）で実行できます。

| モデル · ハードウェア & リンク | VRAM / GPU | AR (`code/prose`) | Temp | EN `structured` | EN `code` | EN `prose` | EN `json` *(自由形式)* | EN `json_guided` *(スキーマ制約)* | KO `structured` | KO `code` | KO `prose` | KO `json` *(自由形式)* | KO `json_guided` *(スキーマ制約)* |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma-4 31B `VTQ_T4`**<br>`1× V100-PCIE-32GB` (`8K Q8`) | `21.2 GiB` | `31.73 / 28.31` | `T=0.0`<br>`T=0.7` | **`253.93`** (`13.64`)<br>**`211.68`** (`12.73`) | **`124.78`** (`6.59`)<br>**`113.20`** (`7.07`) | **`72.07`** (`3.98`)<br>**`58.12`** (`3.13`) | **`104.69`** (`5.79`)<br>**`94.56`** (`5.97`) | **`122.61`** (`6.59`)<br>**`106.89`** (`6.82`) | **`224.72`** (`13.64`)<br>**`209.03`** (`13.64`) | **`171.51`** (`9.55`)<br>**`180.80`** (`11.24`) | **`42.01`** (`2.17`)<br>**`41.48`** (`2.22`) | **`125.71`** (`6.82`)<br>**`118.03`** (`7.35`) | **`122.50`** (`6.82`)<br>**`114.64`** (`7.35`) |
| **Gemma-4 31B `VTQ_T4`**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8) | `12.1 / 10.8 GiB` | **`51.31 / 49.11`** | `T=0.0`<br>`T=0.7` | **`237.88`** (`13.64`)<br>**`206.27`** (`13.64`) | **`129.12`** (`6.59`)<br>**`116.13`** (`7.07`) | **`83.33`** (`3.35`)<br>**`68.18`** (`2.89`) | **`109.89`** (`5.62`)<br>**`97.65`** (`5.79`) | **`125.74`** (`5.62`)<br>**`113.02`** (`6.37`) | **`236.85`** (`13.64`)<br>**`214.28`** (`14.69`) | **`165.14`** (`8.68`)<br>**`161.00`** (`10.61`) | **`53.70`** (`2.17`)<br>**`53.21`** (`2.25`) | **`130.60`** (`6.82`)<br>**`113.23`** (`7.07`) | **`149.01`** (`7.07`)<br>**`117.97`** (`7.35`) |
| **Qwen3-32B `VTQ_T4`**<br>`1× V100-PCIE-32GB` (`8K Q8`) | `20.9 GiB` | `32.16 / 28.81` | `T=0.0`<br>`T=0.7` | **`226.88`** (`11.94`)<br>**`183.17`** (`10.61`) | **`150.13`** (`7.35`)<br>**`156.73`** (`9.10`) | **`84.08`** (`3.75`)<br>**`63.23`** (`3.29`) | **`99.15`** (`5.16`)<br>**`99.40`** (`5.97`) | **`107.28`** (`5.46`)<br>**`97.25`** (`5.46`) | **`201.15`** (`11.24`)<br>**`183.00`** (`11.24`) | **`166.02`** (`9.10`)<br>**`139.64`** (`7.96`) | **`52.69`** (`2.69`)<br>**`50.54`** (`2.65`) | **`118.39`** (`6.37`)<br>**`102.09`** (`5.97`) | **`100.16`** (`5.62`)<br>**`140.11`** (`9.10`) |
| **Qwen3-32B `VTQ_T4`**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8) | `12.1 / 10.3 GiB` | **`52.88 / 50.24`** | `T=0.0`<br>`T=0.7` | **`192.74`** (`7.64`)<br>**`174.13`** (`10.61`) | **`172.90`** (`8.68`)<br>**`153.70`** (`9.10`) | **`94.34`** (`3.75`)<br>**`73.66`** (`3.18`) | **`100.35`** (`5.03`)<br>**`101.75`** (`5.79`) | **`122.19`** (`5.16`)<br>**`87.77`** (`4.55`) | **`196.97`** (`10.05`)<br>**`171.46`** (`10.61`) | **`163.55`** (`8.30`)<br>**`148.62`** (`9.10`) | **`65.75`** (`2.69`)<br>**`60.64`** (`2.48`) | **`112.21`** (`5.62`)<br>**`108.42`** (`6.37`) | **`120.08`** (`5.31`)<br>**`115.73`** (`7.07`) |
| **Llama-3.3-70B `VTQ_T3` + 1B**<br>`2× V100-16GB` (`TP=2`, PCIe Host-LL8, `4K Q4`) | **`15.8 / 14.8 GiB`** | **`26.10 / 24.23`** | `T=0.0`<br>`T=0.7` | **`84.05`** (`9.10`)<br>**`77.65`** (`8.68`) | **`59.37`** (`5.03`)<br>**`51.38`** (`4.66`) | **`43.10`** (`3.54`)<br>**`44.67`** (`3.98`) | **`53.87`** (`4.66`)<br>**`56.93`** (`5.16`) | **`61.05`** (`5.31`)<br>**`58.57`** (`5.46`) | **`84.75`** (`7.80`)<br>**`75.91`** (`6.50`) | **`50.35`** (`4.44`)<br>**`44.31`** (`4.06`) | **`35.98`** (`2.85`)<br>**`31.01`** (`2.51`) | **`59.59`** (`5.46`)<br>**`60.53`** (`5.62`) | **`63.57`** (`5.97`)<br>**`56.10`** (`5.31`) |

---

## シングル V100 16GB Full-VRAM 内訳

`embed_tokens` をホスト RAM（VRAM `0.00 GiB`、`O(1)` ルックアップ）へ配置し、32K KV を対称 `INT8` に圧縮することで、**`All-VTQ_T4` + `DFlash-2`** が 16 GB HBM2 内に 100% 収まります（オフロード `0%`）。

**`All-VTQ_T3P5`** ではさらに余裕が生まれ、**50/50 層すべての Vision レイヤー（`VTQ_T5`、`1.15 GiB`）** を同時に VRAM へ常駐させられます。

| コンポーネント | **`All-VTQ_T4` (`4.125 bpw`, 推奨)** | **`All-VTQ_T3P5` (`3.625 bpw`, +Vision)** | **`All-VTQ_T5` (`5.125 bpw`, 32GB)** |
| :--- | ---: | ---: | ---: |
| `embed_tokens` (`202K × 6656`) | **0.00 GiB** (`0.65 GiB` RAM) | **0.00 GiB** (`0.57 GiB` RAM) | **0.00 GiB** (`0.80 GiB` RAM) |
| 52L Gated Attention + `lm_head` + Norms | **2.78 GiB** (`22.33 dB`) | **2.44 GiB** (`18.93 dB`) | **3.45 GiB** (`28.37 dB`) |
| 52L SwiGLU FFN (`19968` dim) | **9.96 GiB** (`22.33 dB`) | **8.75 GiB** (`18.93 dB`) | **12.37 GiB** (`28.37 dB`) |
| 公式 5L `DFlash-2` + `CandidateSelector` | **1.62 GiB** (`VTQ_T4`+`Q8_0`) | **1.62 GiB** (`VTQ_T4`+`Q8_0`) | **1.62 GiB** (`VTQ_T4`+`Q8_0`) |
| 32K KV キャッシュ（`39` SWA + `13` Global）+ スクラッチ | **0.51 GiB** (`INT8` KV) | **0.51 GiB** (`INT8` KV) | **0.51 GiB** (`INT8` KV) |
| **テキスト + DFlash 合計 VRAM** | **14.87 GiB** *(V100-16G オフロード `0%`)* | **13.33 GiB** *(+1.15G Vision 50/50)* | **17.95 GiB** *(V100-32G / 24G+)* |

> 8–12 GB クラスの GPU（例: `RTX 3060 12GB`、`sm_86`）では、`vxd` が自動的に 3-Way ハードウェアオーバーラップ（`VRAM || 非同期 PCIe DMA || Dual-NUMA AVX2`）を有効化します。

---

## 冷却検証済み 2× V100-16GB NVLink (`TP=2`) ベンチマーク

**`2× Tesla V100-SXM2-16GB NVLink`**（`sm_70`、各定格 `300 W` TDP、`NV2` NVLink、`32K` ctx、`100%` Full-VRAM）で計測しています。

`--cooldown-temp 58 --cooldown-sec 3` により **`≤58°C`** まで冷却し、ウォームアップ除外の Best-of-3、環境変数なしで検証しています（`v0.1.3`）。

### 1. `All-VTQ_T4`（`4.125 bpw`、`13.39 GiB`、`22.31 dB`）— Prefill & Pure AR

`DFlash-2 TP=2` + `32K` KV 込みの対称 VRAM 使用量: **`9,780 / 9,668 MiB`**（各 V100-16GB に `> 6 GiB` の空き）。

| ワークロード | `1× V100` | `2× V100` 初期 TP=2 | **`2× V100` `v0.1.3`** | 最適化による向上 | vs `1× V100` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Pure Prefill `4K`** (`vxd vx-prefill`) | `1,462.8` | `2,395.8` | **`2,683.4 tok/s`** | **+12.0%** | **1.83×** |
| **Pure Prefill `16K`** (`vxd vx-prefill`) | `1,327.7` | `2,254.3` | **`2,516.7 tok/s`** | **+11.6%** | **1.90×** |
| **Pure Prefill `32K`** (`vxd vx-prefill`) | `1,168.2` | `2,117.1` | **`2,346.8 tok/s`** | **+10.9%** | **2.01×** |
| **Pure AR `M=1`** (NVLink) | `39.70` | `63.51` | **`68.09 tok/s`** | **+7.2%** | **1.72×** |
| **Pure AR `M=1`** (Host-LL8 フォールバック) | — | `54.65` | **`56.07 tok/s`** | **+2.6%** | — |

### 2. `All-VTQ_T4` — 10 ドメイン `sparkDash` EN + `sparkDash-KO` `DFlash-2` ロスレス（`T=0.0` & `T=0.7`）

| ドメイン (`32K ctx`, `256 tok`, `lossless=yes`) | ルート | **`T=0.0` `v0.1.3`** (`E[τ]`) | 初期 TP=2 比 | **`T=0.7` `v0.1.3`** (`E[τ]`) | 初期 TP=2 比 |
| :--- | :---: | ---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=self` | **`478.39 tok/s`** (`12.14`) | **+13.8%** | **`456.65 tok/s`** (`15.00`) | **+40.2%** |
| **`sparkDash` EN — `code_c1`** | `to=self` | **`297.76 tok/s`** (`7.29`) | **+14.5%** | **`272.18 tok/s`** (`7.97`) | **+26.2%** |
| **`sparkDash` EN — `json_c1`** *(自由形式)* | `to=self` | **`314.98 tok/s`** (`7.97`) | **+11.2%** | **`257.33 tok/s`** (`7.73`) | **+36.9%** |
| **`sparkDash` EN — `json_guided_c1`** *(スキーマ制約)* | `to=user` | **`244.71 tok/s`** (`7.08`) | **+11.2%** | **`279.39 tok/s`** (`10.20`) | **+9.5%** |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`171.33 tok/s`** (`3.92`) | **+16.4%** | **`145.77 tok/s`** (`3.75`) | **+23.1%** |
| **`sparkDash-KO` — `structured_c1`** | `to=self` | **`448.21 tok/s`** (`11.59`) | **+20.4%** | **`401.81 tok/s`** (`12.14`) | **+39.5%** |
| **`sparkDash-KO` — `code_c1`** | `to=self` | **`260.58 tok/s`** (`6.71`) | **+16.3%** | **`240.36 tok/s`** (`6.89`) | **+13.6%** |
| **`sparkDash-KO` — `json_c1`** *(自由形式)* | `to=self` | **`269.76 tok/s`** (`6.71`) | **+34.0%** | **`256.94 tok/s`** (`7.73`) | **+19.0%** |
| **`sparkDash-KO` — `json_guided_c1`** *(スキーマ制約)* | `to=user` | **`263.19 tok/s`** (`7.97`) | **+5.3%** | **`289.05 tok/s`** (`10.62`) | *-7.0% ms/rnd* |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`114.35 tok/s`** (`2.52`) | **+14.7%** | **`99.63 tok/s`** (`2.41`) | **+17.8%** |

- **Adaptive Relax（`--relax 0.30 --relax-prose 0.10`、`T=0.0`）**:
  - EN `structured` **`545.90 tok/s`**（`E[τ]=14.17`、`rel=2`） · EN `code` **`340.84 tok/s`**（`8.79`、`rel=5`）。
  - EN `prose` **`188.78 tok/s`**（`4.90`、`rel=17`） · KO `prose` **`123.13 tok/s`**（`3.19`、`rel=18`）。

### 3. `All-VTQ_T5`（`5.125 bpw`、`16.64 GiB`、`28.37 dB`）— `2× V100-16GB` で 100% Full-VRAM

`DFlash-2 TP=2` + `32K` KV を含めて **HBM2 内に 100% 収容（オフロード `0%`）**でき、使用量は **`11,344 / 11,234 MiB`**（各 GPU に約 `4.8 GiB` の空き）です。

| ワークロード (`All-VTQ_T5`, `32K ctx`, `lossless=yes`) | 初期 TP=2 (`E[τ]`) | **`v0.1.3` 最適化版** (`E[τ]`) | 最適化による向上 |
| :--- | ---: | ---: | ---: |
| **Pure Prefill `4K / 16K / 32K`** | `2,396.9 / 2,254.3 / 2,119.7` | **`2,672.3 / 2,503.8 / 2,336.4 tok/s`** | **+11.5% / +11.1% / +10.2%** |
| **Pure AR `M=1`** (NVLink) | `39.27` (`1.00`) | **`41.22 tok/s`** (`1.00`) | **+5.0%** |
| **`DFlash-2` EN `structured_c1`** (`T=0.0`) | `307.81` (`12.14`) | **`349.02 tok/s`** (`12.14`) | **+13.4%** |
| **`DFlash-2` EN `code_c1`** (`T=0.0`) | `186.73` (`7.29`) | **`222.21 tok/s`** (`7.73`) | **+19.0%** |
| **`DFlash-2` EN `json_guided_c1`** (`T=0.0`, スキーマ制約) | — | **`187.33 tok/s`** (`7.50`, valid-prefix) | — |
| **`DFlash-2` EN `prose_c1`** (`T=0.0`) | `106.35` (`4.18`) | **`116.77 tok/s`** (`4.05`) | **+9.8%** (`-11.8%` ms/rnd) |
| **`DFlash-2` KO `prose_c1`** (`T=0.0`) | — | **`85.60 tok/s`** (`2.97`) | — |

### 4. 単調増加 Continuous Batching（`C = 1..32`）、マルチスロット・バッチ `DFlash-2`、Single-Pass `M=32` & 実稼働 `vxd serve`（`All-VTQ_T4`）

**`2× Tesla V100-SXM2-16GB NVLink`**（GPU 4 & 5、定格 `300 W` TDP、`ctx=4096`、`256 tok`、`T=0.0`、`--no-relax`、**`≤58°C`** 冷却、ウォームアップ除外 Best-of-3）で計測しています。

TensorFold `sparkDash` プロンプトにおいて、合計スループットは落ち込みゼロで全ドメインにわたり **`C=1 → 2 → 4 → 8 → 16 → 32` へ厳密に単調増加**します。

| 並列数 | モード / 投機 / KV | `structured` (`E[τ]`) | `code` (`E[τ]`) | `prose` (`E[τ]`) | `ITL` (`ms/step`) | 旧 AR バッチ比 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`C = 1`** | Solo `DFlash-2` (`K=16`, `INT8`) | **`471.02 tok/s`** (`12.14`) | **`312.10 tok/s`** (`7.97`) | **`166.21 tok/s`** (`3.75`) | `22.7–25.9 ms` | `1.00×` *(ロスレス)* |
| **`C = 2`** | バッチ `DFlash-2` (`K=16, M=32`, `INT8`) | **`662.22 tok/s`** (`331/u`, `12.44`) | **`474.79 tok/s`** (`237/u`, `9.44`) | **`185.85 tok/s`** (`93/u`, `3.54`) | `34.8–36.8 ms` | **`C=1` 比 +1.41–1.52×** |
| **`C = 4`** | バッチ `DFlash-2` (`K=8, M=32`, `INT8`) | **`753.69 tok/s`** (`188/u`, `7.08`) | **`545.30 tok/s`** (`136/u`, `5.73`) | **`347.90 tok/s`** (`87/u`, `3.29`) | `37.6–37.7 ms` | **`+2.39×`** *(旧 `228`)* |
| **`C = 8`** | バッチ `DFlash-2` (`K=4, M=32`, `INT8`) | **`816.88 tok/s`** (`102/u`, `3.88`) | **`661.50 tok/s`** (`83/u`, `3.36`) | **`558.09 tok/s`** (`70/u`, `2.69`) | `37.3–38.0 ms` | **`+1.54×`** *(旧 `429`)* |
| **`C = 16`** | バッチ `DFlash-2` (`K=2, M=32`, `INT8`) | **`824.48 tok/s`** (`51.5/u`, `1.98`) | **`748.76 tok/s`** (`46.8/u`, `1.87`) | **`727.31 tok/s`** (`45.5/u`, `1.77`) | `38.5–38.6 ms` | **`+1.17×`** *(旧 `707`)* |
| **`C = 16`** | バッチ `DFlash-2` (`K=2, M=32`, **`Q4-FWHT`**) | **`813.42 tok/s`** (`50.8/u`, `1.97`) | **`757.24 tok/s`** (`47.3/u`, `1.89`) | **`708.22 tok/s`** (`44.3/u`, `1.75`) | `38.7–39.2 ms` | **`+1.10×`** *(`691` AR 比)* |
| **`C = 32`** | **Single-Pass `m32`** (`K=1, M=32`, **`Q4-FWHT`**) | **`961.90 tok/s`** (`30.1/u`, `1.00`) | **`948.60 tok/s`** (`29.6/u`, `1.00`) | **`956.65 tok/s`** (`29.9/u`, `1.00`) | **`33.4–33.9 ms`** | **`+1.37×`** *(旧 `700`)* |

- **ロスレス `T = 0.7` SpecInfer バッチ `DFlash-2`（`code`）**:
  - `C=1` `244.36 tok/s`（`E[τ]=6.89`） → `C=4` **`419.67 tok/s`**（`104.9/u`、`E[τ]=5.57`） → `C=8` **`508.15 tok/s`**（`63.5/u`、`E[τ]=3.45`、`lossless=yes`）。
- **自動トポロジ実機検証（`--devices auto`、手動 GPU 指定なし）**:
  - 6× V100-16GB を自動プローブし、NVLink ペア `(2, 3)`（対称空き `15.8 GiB/GPU`）を自動選定して `dflash_slots=4, M_cap=32` を決定しました。
  - `C=4 code` で **`534.87 tok/s`**（`133.7/u`、`E[τ]=5.73`）を記録しています。

#### 実稼働 OpenAI HTTP/SSE サーバー（`vxd serve --devices 4,5 --max-slots 16 --chunked-prefill 512 --kv-q8`、16/16 E2E PASS）

| 実稼働 HTTP/SSE サービングシナリオ (`2× V100-16GB NVLink`) | 実測結果 | レイテンシ / 検証項目 |
| :--- | :--- | :--- |
| **Solo `C=1` `DFlash-2` SSE** (`structured`, 256 tok) | **`476.36 tok/s`** | `TTFT = 188.3 ms`（ゼロオーバーヘッド Slot-0 ファストパス） |
| **同時実行 `C=2` SSE** (`code`, 128 tok/req, バッチ `DFlash-2`) | **`273.00 tok/s`** (`136.50/user`) | `wall = 0.94 s` · `TTFT = 135 ms` |
| **同時実行 `C=4` SSE** (`code`, 128 tok/req, バッチ `DFlash-2`) | **`433.60 tok/s`** (`108.40/user`) | **旧 AR (`213.3`) 比 `+2.03×`** · `wall = 1.18 s` · `TTFT = 144 ms` |
| **同時実行 `C=8` SSE** (`code`, 128 tok/req, バッチ `DFlash-2`) | **`590.93 tok/s`** (`73.87/user`) | **旧 AR (`403.6`) 比 `+1.46×`** · `wall = 1.73 s` · `TTFT = 250 ms` |
| **同時実行 `C=16` SSE** (`code`, 128 tok/req, バッチ `DFlash-2`) | **`684.55 tok/s`** (`42.78/user`) | **旧 AR (`594.1`) 比 `+1.15×`** · `wall = 2.99 s` · `TTFT = 482 ms` |
| **Paged プレフィックスブロック共有** (`2,492`-tok 共有システムプロンプト) | **`5.64×` TTFT 高速化** | コールド `1,074.1 ms` → ウォーム **`190.6 ms`**（`603` ヒットブロック + `<0.1 ms` DFlash-2 D2D コピー、`E[τ]=3.2–5.2`） |
| **Chunked Prefill インターリーブ** (デコード中の `2,801`-tok `1,676 ms` 重プリフィル) | **テール ITL を `5.64×` 低減** | アクティブデコード `p50 ITL = 0.02 ms` · **`max ITL = 297.3 ms`** |
| **商用 API・トポロジ `/health` & `vxd chat` E2E** | **16/16 PASS** | `/health` トポロジ · Keep-Alive · Embeddings · `n=2`/`logprobs` · 厳密 `tools` · SSRF `400` · Cancel · `vxd chat` |

- **商用 API & E2E 検証（`16/16 PASS`）**:
  - `/health` が `dflash_slots=16, M_cap=32, p2p=true, nvlink=true` を返却 · Keep-Alive FD 再利用 · 切断キャンセル `<0.6 s`。
  - Embeddings（`dim=6656`、`norm=1.00000`） · `n=2` & `logprobs` · 厳密 `tools` + `response_format` · SSRF `400` · `vxd chat` Turn-2 KV ヒット `93.6%`。

---

## 冷却検証済みシングル V100-16GB ベンチマーク

**`1× Tesla V100-SXM2-16GB`**（`sm_70`、定格 `300 W` TDP、`32K` ctx、`100%` Full-VRAM）で計測しています。

`--cooldown-temp 58 --cooldown-sec 3` により **`≤58°C`** まで冷却し、ウォームアップ除外の Best-of-3 で検証しています（`v0.1.1` ベースラインと `v0.1.2` で性能一致を確認済み）。

### 1. Pure Prefill（`vxd vx-prefill`、TTFT 分離計測）

**8-Warp XOR スウィズル `48 KiB` Volta `m8n8k4` FlashPrefill**、**パックド連続 `QKV+Gate` 単一 GEMM**、**クロス Op Strip-0 プリフェッチ**、および **`4096` トークンチャンキング**によって高速化されています。

| コンテキスト長 | **`All-VTQ_T4` (`4.125 bpw`)** | **`FITQ-128` (`3.73 bpw`)** | VTQ 高速化率 |
| :--- | ---: | ---: | ---: |
| **`4K`** (`4,096` tok) | **`1,462.8 tok/s`** (`2.80 s`) | `1,155.4 tok/s` (`3.55 s`) | **+26.6%** |
| **`16K`** (`16,384` tok) | **`1,327.7 tok/s`** (`12.34 s`) | `926.0 tok/s` (`17.69 s`) | **+43.4%** |
| **`32K`** (`32,768` tok) | **`1,168.2 tok/s`** (`28.05 s`) | `754.4 tok/s` (`43.44 s`) | **+54.9%** |

### 2. Decode & `DFlash-2` 投機的デコーディング（`sparkDash` EN + `sparkDash-KO`、`T=0.0`）

- **Pure AR（`M=1`、`--drafter none`）**: **`39.54 – 39.83 tok/s`**（`All-VTQ_T4`、`v0.1.0` の `34.79 – 38.01` から向上）。
- **自動ドメインルーター（`--reasoning-effort auto`）**: 直接 `to=user`（Structured/Code/JSON）と `to=self (low)`（Prose/Q&A）を自動切り替えします。`none|low|medium|high|xhigh` で上書き可能です。
- **Adaptive Relax（`--relax 0.30 --relax-prose 0.10`）**: 高ヒットドメインでは自動バイパス（`rel=0`）し、KO JSON を **`195.65`**、EN Prose を **`103.86`**、KO Prose を **`78.26 tok/s`** へ引き上げます。

| ドメイン (`All-VTQ_T4`, `T=0.0`, `256 tok`) | 自動ルート | **ロスレス `T=0.0`** (`E[τ]`) | `v0.1.0` 比 | **Adaptive Relax `T=0.0`** (`E[τ]`, `rel`) |
| :--- | :---: | ---: | ---: | ---: |
| **`sparkDash` EN — `structured_c1`** | `to=user` | **`362.92 tok/s`** (`15.94`) | **+9.6%** | **`360.28 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash` EN — `code_c1`** | `to=user` | **`260.21 tok/s`** (`11.09`) | **+11.3%** | **`258.18 tok/s`** (`11.09`, `rel=0`) |
| **`sparkDash` EN — `json_c1` (自由形式)** | `to=user` | **`156.39 tok/s`** (`6.54`) | **+8.5%** | **`173.59 tok/s`** (`7.50`, `rel=4`) |
| **`sparkDash` EN — `json_guided_c1`** *(スキーマ制約)* | `to=user` | **`149.36 tok/s`** (`6.71`) | **+6.6%** | *(100% ロスレス文法制約)* |
| **`sparkDash` EN — `prose_c1`** | `to=self` | **`96.94 tok/s`** (`3.75`) | *100% ロスレス* | **`103.86 tok/s`** (`4.40`, `rel=16`) |
| **`sparkDash-KO` — `structured_c1`** | `to=user` | **`359.35 tok/s`** (`15.94`) | **+9.4%** | **`359.80 tok/s`** (`15.94`, `rel=0`) |
| **`sparkDash-KO` — `code_c1`** | `to=user` | **`247.76 tok/s`** (`10.62`) | **+13.6%** | **`244.99 tok/s`** (`10.62`, `rel=2`) |
| **`sparkDash-KO` — `json_c1` (自由形式)** | `to=user` | **`182.70 tok/s`** (`7.73`) | **+19.0%** | **`195.65 tok/s`** (`8.50`, `rel=5`) |
| **`sparkDash-KO` — `json_guided_c1`** *(スキーマ制約)* | `to=user` | **`179.79 tok/s`** (`8.23`) | **+20.7%** | *(100% ロスレス文法制約)* |
| **`sparkDash-KO` — `prose_c1`** | `to=self` | **`63.53 tok/s`** (`2.43`) | **+1.0%** | **`78.26 tok/s`** (`3.15`, `rel=27`) |

---

## マルチモーダル Vision (Auto-Tier VRAM/RAM)

`vxd` は依存関係ゼロの C++/CUDA 製 **`Muse-Glimmer-1.5` 50 層 Vision エンコーダー**を内蔵しており、`--image` および OpenAI `image_url`（`data:image/...;base64,...`）に対応しています。

- **内蔵パイプライン**: `stb_image`、Lanczos-3 `smart_resize`、2D Axial RoPE、Volta `D=96` 双方向 FlashAttention、pixel shuffle、`perception_emb_norm`。
- **VLM 高速化**: **マルチターン画像 KV プレフィックス再利用**および `DFlash-2` に対応しています。

- **`FULL-VRAM`（`50/50` 層すべて HBM2 常駐）**:
  - 余剰 VRAM に収まる場合に自動で有効化され、シングル **16 GB V100** 上で `All-VTQ_T3P5` + `DFlash-2` + `VTQ_T5` Vision の実機動作を検証済みです。
  - 空き VRAM `651.5 MiB` を残し、`239.2 ms` で画像をエンコードして VLM Q&A で **`146.93 tok/s`** に達します。
- **`HYBRID` / `RAM-STREAM`**:
  - VRAM がタイトな 16 GB V100 構成（`4.125 bpw` + DF2 + 32K KV）では、収まる層を VRAM にピン留めし、残りの層をピン留め RAM からピンポン・ストリーミングします。
  - **テキスト層退避 `0%`** かつ Full-VRAM との差分 **`0.00e+00`** を達成しています。

| Vision `mmproj` | サイズ | HF とのコサイン類似度 (`448×336`) | 階層間の一致精度 | V100-16GB 実機検証済み VLM (`30B + DF2 + 32K`) |
| :--- | ---: | ---: | ---: | :--- |
| **`F16`** | `3.58 GiB` | **`0.999905`** (`MAE 0.0033`) | `0.00e+00` | 16GB で `RAM-STREAM` / 32GB で `FULL-VRAM` |
| **`VTQ_T5` (`5.125 bpw`)** ⭐ | `1.15 GiB` | **`0.937170`** (`28.36 dB`) | `0.00e+00` | **`3.6bpw` → `FULL-VRAM`、`239ms`、`146.9 tok/s`** \| **`4.1bpw` → `186.6 tok/s`、`381/399` KV ヒット** |
| **`VTQ_T4` (`4.125 bpw`)** | `0.93 GiB` | **`0.855389`** (`22.30 dB`) | `0.00e+00` | 余剰 VRAM がある場合に自動で **`FULL-VRAM (50/50)`**（ロード `0.48 s`） |
