# Basalt-Mixed-GPU

Mixed-architecture multi-GPU patches, CUDA/PTX fallback kernels, VRAM tuning guides, and reproducible benchmarks for running modern FP4/BF16 models across **Blackwell (`sm_120`) + Ampere (`sm_86`)** GPUs on `basalt` (tested on **RTX 5070 12GB + RTX 3060 12GB**).

**Languages:** English | [한국어](README.ko.md) | [日本語](README.ja.md)

> **Hardware Note (Consumer PCIe x4 Slot & Role of the RTX 3060):** This setup targets a **standard consumer motherboard** where the secondary card (RTX 3060 12GB) sits in a chipset **PCIe x4 slot** (no dual x16 or NVLink). Splitting or offloading main LLM weights onto the RTX 3060 (`split` / `peer`) is primarily an **experimental push** to see how far mixed consumer hardware can go under x4 bandwidth limits. In practical daily use on a consumer x4 board, the most important and bottleneck-free role for the RTX 3060 12GB is hosting **independent sub-models** (Embedding, STT, TTS, Reranker, Vision/OCR, image generation — see companion repo [Support-3060-GPU](https://github.com/DoHyunBak/Support-3060-GPU)), which run inside its own 12GB VRAM with negligible PCIe x4 traffic while leaving the primary x16 card dedicated to the main LLM.

## Reference Dual-GPU Rig (RTX 5070 12GB + RTX 3060 12GB)

**Front View (Top: RTX 5070 12GB / Bottom: RTX 3060 12GB)**

![RTX 5070 12GB and RTX 3060 12GB dual-GPU rig front view](assets/rig-5070-3060-front.jpg)

*All photos are re-encoded pixel-only with EXIF, GPS, XMP, and camera metadata stripped and verified by the sanitization scanner.*

## Why This Repo Exists

Upstream `basalt v0.10.0` runs Muse Glimmer 1.5 30B NVFP4 at native speed on Blackwell (`sm_120`), using TMA (`cp.async.bulk.tensor`) and FP4 Tensor Cores. Adding an Ampere card (`sm_86`, such as an RTX 3060 12GB) in `--gpu-mode split` fails at multiple layers: architecture gating, CMake per-file compile flags, occupancy queries, DFlash-2 tap event initialization, and `sm_120`-only kernels.

This repository ships **deterministic, idempotent patch scripts and standalone Ampere kernels only** (no upstream source trees or model binaries).

## Split Architecture

```text
Card 0: Blackwell (sm_120, e.g. RTX 5070 12GB)
  - Embedding, final norm, LM head
  - DFlash-2 speculative drafter (5 layers, blocks of 16)
  - Dynamic vision room
  - Layers 0-18: native Blackwell FP4 + TMA prompt attention
        |
        |  PCIe boundary activation + l0_attn_norm_ copy
        v
Card 1: Ampere (sm_86, e.g. RTX 3060 12GB)
  - Layers 19-51:
      * T == 1 decode: barrier-free coalesced uint4 NVFP4-planes x BF16 GEMV
      * T >= 2 verify: BF16 Tensor Core mma.sync.aligned.m16n8k16 (4 warps, 64 rows/block)
      * Prompt prefill: NVFP4 -> BF16 tiled cuBLAS + non-TMA FP16 FlashAttention-2
```

## Verified Results (RTX 5070 12GB + RTX 3060 12GB)

Measured with `Muse-Glimmer-1.5-30B-NVFP4.basalt` on pinned `basalt v0.10.0` (`a4cfc94f79`), CUDA 13.0, `--gpu-mode split`, `--kv nvfp4`.

### Kernel Optimization Impact (512K Context)

| Metric | Naive Scalar FMA | BF16 MMA + T=1 GEMV | Speedup |
| --- | ---: | ---: | ---: |
| DFlash-2 verify (`T=16`) | 984.42 ms / window | 85.82 ms / window | 11.5x |
| `T=1` decode (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | 2.0x |
| Greedy parity (`--spec 0` vs `--spec 16`) | - | 16 / 16 exact match | Verified |

### `basalt-bench` Summary (512K, `--kv nvfp4`, Ready in 6 s)

| Test | Throughput (t/s) | Draft Accept % | Avg Draft Len |
| --- | ---: | ---: | ---: |
| `pp4096` | 828 | - | - |
| `pp16384` | 827 | - | - |
| `pp65536` | 686 | - | - |
| `tg conv` | 32 | 12.9 | 14.84 |
| `tg struct` | 158 | 95.0 | 14.89 |
| `tg prose` | 23 | 7.9 | 14.90 |

### Extreme Dual-12GB Tuning (768K, `kv-pool=full`, `vram-reserve-mib=256`, `vision=dynamic`)

| Card | Idle VRAM | Peak VRAM (15,773-tok prefill) | Free Headroom at Idle |
| --- | ---: | ---: | ---: |
| RTX 5070 (12,227 MiB) | 10,632 MiB | 10,638 MiB (+6 MiB) | 1,143 MiB |
| RTX 3060 (12,288 MiB) | 10,957 MiB | 10,973 MiB (+16 MiB) | 955 MiB |

Full details: [ALL_MODELS_RTX5070_RTX3060.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.md) and [rtx5070-12g_rtx3060-12g.md](engines/basalt-v0.10/models/muse-glimmer-1.5/benchmarks/rtx5070-12g_rtx3060-12g.md).

## All Tested Models on RTX 5070 12GB + RTX 3060 12GB

| Model & Engine | Mode | Max Context | Headline Speed | Host RAM Offload | Setup Guide |
| --- | --- | ---: | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` patched) | `split` | **768K** | `pp4096 828 t/s`, `tg struct 158 t/s`, `T=1 26.8 t/s` | **0 B** | [GUIDE.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.md) |
| Qwen4-35B-A3B NVFP4 (`basalt`, 5-slot) | `peer` | **512K** pool | `48K 228.5 t/s`, `120K 225.7 t/s`, warm agg **`338.1 t/s`** | ~14-18 GiB | [GUIDE.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.md) |
| Qwen4-35B-A3B NVFP4 (`basalt`, 5070 only) | `solo` | **512K** | `4K 220.0 t/s`, `120K 197.3 t/s`, `480K 141.1 t/s` | ~14-18 GiB | [GUIDE.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.md) |
| Inkling-2-Mini NVFP4 (`basalt`, 5070 only) | `solo` | ~60K target | Deferred after validation | None | [GUIDE.md](engines/basalt-v0.10/models/inkling-2-mini/GUIDE.md) |
| Muse Glimmer 1.5 30B INT4 (`llama.cpp` CUDA) | `split 9,9` | `128K q8_0` / `256K q4_0` | `448K` OOM on both `q8_0` and `q4_0` | None | [GUIDE.md](engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.md) |
| Qwen4-35B-A3B UD-IQ4_XS (GGUF / Strata) | Dual GPU | **1M** | `4K 109.6 t/s`, `120K 95.3 t/s`, `1M 17.9 t/s` | Yes | Retired (see matrix) |

Full SHA-256 registry, 1-5 slot sweeps, OOM logs, and aux AI coexistence footprints: [ALL_MODELS_RTX5070_RTX3060.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.md).

## Repository Layout

- `docker/` - `Dockerfile.cuda13-builder`, `.env.example`, `compose.muse-glimmer-split.yml`, `compose.qwen4-peer.yml`, `compose.aux-cpu.example.yml`
- `scripts/setup_mixed_gpu.sh` - Turn-key idempotent builder (image, pinned clone, patch, offline CUDA 13 build, cubin check, venv, configs)
- `docs/01-why-50xx-30xx-fails.md` - All 7 root causes and exact fixes for mixed `sm_120 + sm_86` split
- `docs/02-ampere-bf16-mma.md` - Register-spill analysis and Ampere BF16 `m16n8k16` MMA kernel design
- `docs/03-vram-11g-tuning.md` - Dual-12GB VRAM accounting, `kv-pool=full`, `vision_room`, and `768K` tuning
- `engines/basalt-v0.10/UPSTREAM_PIN.json` - Pinned upstream repo, tag, commit, and CUDA version
- `engines/basalt-v0.10/models/muse-glimmer-1.5/` - Patcher, standalone pytest suite, example config, [GUIDE.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.md), and benchmark report
- `engines/basalt-v0.10/models/qwen4-35b-a3b/` - 5-slot PEER config, multi-profile router config, and [GUIDE.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.md)
- `engines/basalt-v0.10/models/inkling-2-mini/` - Solo config profile and [GUIDE.md](engines/basalt-v0.10/models/inkling-2-mini/GUIDE.md)
- `engines/llama-cpp/models/muse-glimmer-1.5/` - Router presets, hardened Compose, and [GUIDE.md](engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.md)
- `benchmarks/ALL_MODELS_RTX5070_RTX3060.md` - Complete model, pack SHA-256, OOM, and speed compendium (`EN`/`KO`/`JA`)
- `benchmarks/stream_bench.py` - OpenAI-compatible SSE streaming benchmark (TTFT, prefill/decode t/s, warm cache hit, optional peak VRAM)
- `scripts/audit_public_sanitization.py` - Reusable pre-push privacy and secret leak scanner for public repositories

## Quick Start (Turn-Key RTX 5070 + RTX 3060)

1. Copy `docker/.env.example` to `docker/.env` and set your GPU UUIDs (`GPU_BLACKWELL`, `GPU_AMPERE`) and `BASALT_ROOT`.
2. Build the CUDA 13 image, patch `basalt v0.10.0`, compile both `museglimmer` and `qwen4exp`, verify `sm_120` + `sm_86` cubins, and seed configs in one command:
   ```bash
   bash scripts/setup_mixed_gpu.sh all
   ```
3. Place your `.basalt` pack inside `$BASALT_ROOT/models/` (SHA-256 list in [ALL_MODELS_RTX5070_RTX3060.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.md)).
4. Launch either stack on `127.0.0.1:18990`:
   ```bash
   docker compose --env-file docker/.env -f docker/compose.muse-glimmer-split.yml up -d
   # or 5-slot Qwen4-35B-A3B PEER:
   docker compose --env-file docker/.env -f docker/compose.qwen4-peer.yml up -d
   ```
5. Measure live SSE throughput with `python3 benchmarks/stream_bench.py --base-url http://127.0.0.1:18990`. Step-by-step manual details live in [GUIDE.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.md).

## License & Notices

Released under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for upstream `basalt` (MIT) and model attributions.

If you spot any copyright, license, attribution, privacy, or security issue, **we would sincerely appreciate it if you let us know**. Please open a GitHub Issue for copyright, license, or attribution concerns, or use the repository **Security** tab (**Report a vulnerability**) for private security or privacy reports. Details: [SECURITY.md](SECURITY.md).
