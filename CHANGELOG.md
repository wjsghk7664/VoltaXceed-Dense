# Changelog

All notable changes to **VoltaXceed-Dense** (NVIDIA Volta (`sm_70`: 1× / 2× / 4× Tesla V100 16/32 GB, Titan V)) are documented in this file.

---

## [1.0.0] - 2026-12-24 — Ecosystem Convergence Release (VoltaXceed-Dense · SSOT Sync)

### English

- Lean standalone export from **CUDAXceed v1.0.0 SSOT** (`170` total files, **zero MoE dead weight**, standalone `CMakeLists.txt` v1.0.0 + unified GitHub Actions CI + `audit_ptxas_spills.py` zero-spill gate).
- Preserves all Volta `sm_70` strengths (**TP=2/TP=4 Extreme Collectives** `NVLink LL16 RS-AG`, `PCIe CTA-TORQ`, `Cross-DMA`, `Token-Ring D2H`, single-slab `DeviceArena`, lossless DFlash `T>0`, `lora_adapter`, PR #8 CUDA-Graph-safe **Split-K Flash-Decoding** `VXD_DECODE_SPLIT`/`CX_DECODE_SPLIT`).
- Absorbs cross-repo Dense v1.0.0 upgrades (**Pipeline Parallelism `pp_engine.cu`**, `kv_page_pool`, `gguf_writer`, **Hyper-W3** policies, unified `vx::KvInvalidatedError`, clean fail-closed 3-language WebUI `~97.8 KB` replacing the over-engineered PR #7 CRDT draft).
- Verified on Linux GCC 13.3 `-Werror` (**4/4 CTest PASS**, 0 warnings). Pre-release low-VRAM & high-VRAM Vast.ai physical benchmarks are scheduled before tagging `v1.0.0`.

### 한국어

- **CUDAXceed v1.0.0 SSOT**에서 MoE 데드웨이트 없이 경량 독립 추출(`170` 파일, 독립 `CMakeLists.txt` v1.0.0 + 통합 GitHub Actions CI + `audit_ptxas_spills.py` zero-spill 게이트)했습니다.
- 기존 Volta `sm_70` 핵심 강점(**TP=2/TP=4 Extreme Collectives** `NVLink LL16 RS-AG`, `PCIe CTA-TORQ`, `Cross-DMA`, `Token-Ring D2H`, 단일 슬랩 `DeviceArena`, 무손실 DFlash `T>0`, `lora_adapter`, PR #8 CUDA Graph 호환 **Split-K Flash-Decoding** `VXD_DECODE_SPLIT`/`CX_DECODE_SPLIT`)을 100% 보존했습니다.
- 생태계 통합 Dense v1.0.0 업그레이드(**Pipeline Parallelism `pp_engine.cu`**, `kv_page_pool`, `gguf_writer`, **Hyper-W3** 정책, 통합 `vx::KvInvalidatedError`, 과도한 PR #7 CRDT 초안을 대체하는 깔끔한 3개국어 WebUI `~97.8 KB`)를 반영했습니다.
- Linux GCC 13.3 `-Werror` **4/4 CTest PASS**(경고 0건)를 통과했으며, 정식 `v1.0.0` 태그·배포 전 저용량/고용량 Vast.ai 실측 벤치마크를 진행할 예정입니다.

---

