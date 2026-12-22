# Basalt-Mixed-GPU

![CI](https://github.com/DoHyunBak/Basalt-Mixed-GPU/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Basalt v0.10.0](https://img.shields.io/badge/basalt-v0.10.0-0f766e.svg)
![CUDA 13.0](https://img.shields.io/badge/CUDA-13.0-76b900.svg)
![GPUs sm_120 + sm_86](https://img.shields.io/badge/GPUs-sm__120%20%2B%20sm__86-1e293b.svg)

Mixed-architecture multi-GPU patches, CUDA/PTX fallback kernels, a unified single-container router, a zero-dependency VRAM/RAM planner, and reproducible benchmarks for running modern FP4/BF16 models across **Blackwell (`sm_120`) + Ampere (`sm_86`)** GPUs on `basalt` (tested on **RTX 5070 12GB + RTX 3060 12GB**).

**Languages:** English | [한국어](README.ko.md) | [日本語](README.ja.md)

> **Hardware Note (Consumer PCIe x4 Slot & Role of the RTX 3060):** This setup targets a **standard consumer motherboard** where the secondary card (RTX 3060 12GB) sits in a chipset **PCIe x4 slot** (no dual x16 or NVLink). Splitting or offloading main LLM weights onto the RTX 3060 (`split` / `peer`) is primarily an **experimental push** to see how far mixed consumer hardware can go under x4 bandwidth limits. In practical daily use on a consumer x4 board, the most important and bottleneck-free role for the RTX 3060 12GB is hosting **independent sub-models** (Embedding, STT, TTS, Reranker, Vision/OCR, image generation — see companion repo [Support-3060-GPU](https://github.com/DoHyunBak/Support-3060-GPU)), which run inside its own 12GB VRAM with negligible PCIe x4 traffic while leaving the primary x16 card dedicated to the main LLM.

## Reference Dual-GPU Rig (RTX 5070 12GB + RTX 3060 12GB)

| Front View (Top: RTX 5070 12GB / Bottom: RTX 3060 12GB) | Close-Up & Dual-GPU Support Bracket |
| :---: | :---: |
| ![RTX 5070 12GB and RTX 3060 12GB dual-GPU rig front view](assets/rig-5070-3060-front.jpg) | ![RTX 5070 12GB and RTX 3060 12GB dual-GPU rig angled close-up](assets/rig-5070-3060-angle.jpg) |

*All photos are re-encoded pixel-only with EXIF, GPS, XMP, and camera metadata stripped and verified by the sanitization scanner.*

## Why This Repo Exists

Upstream `basalt v0.10.0` runs Muse Glimmer 1.5 30B NVFP4 at native speed on Blackwell (`sm_120`), using TMA (`cp.async.bulk.tensor`) and FP4 Tensor Cores. Adding an Ampere card (`sm_86`, such as an RTX 3060 12GB) in `--gpu-mode split` fails at multiple layers: architecture gating, CMake per-file compile flags, occupancy queries, DFlash-2 tap event initialization, and `sm_120`-only kernels.

This repository ships **deterministic, idempotent patch scripts and standalone Ampere kernels only** (no upstream source trees or model binaries).

## Split & Unified Router Architecture

```mermaid
flowchart LR
  Client["OpenAI API Client (127.0.0.1:18990)"] --> Router["basalt v0.10.0 Unified Router (max-loaded-models: 1)"]
  Router -->|"POST /v1/load (hot-switch)"| Qwen["Qwen4-35B-A3B NVFP4 (PEER 5-slot 512K / Solo)"]
  Router -->|"POST /v1/load (hot-switch)"| Muse["Muse-Glimmer-1.5 30B NVFP4 (SPLIT 768K / 4-slot 256K)"]
  Qwen --> GPU0["Card 0: Blackwell sm_120 (RTX 5070 12GB)"]
  Qwen --> GPU1["Card 1: Ampere sm_86 (RTX 3060 12GB)"]
  Muse --> GPU0
  Muse --> GPU1
```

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

Measured with `Muse-Glimmer-1.5-30B-NVFP4.basalt` and `Qwen4-35B-A3B-NVFP4.basalt` on pinned `basalt v0.10.0` (`a4cfc94f79`), CUDA 13.0, power limit `175 W`.

### Kernel Optimization Impact (512K Context)

| Metric | Naive Scalar FMA | BF16 MMA + T=1 GEMV | Speedup |
| --- | ---: | ---: | ---: |
| DFlash-2 verify (`T=16`) | 984.42 ms / window | 85.82 ms / window | 11.5x |
| `T=1` decode (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | 2.0x |
| Greedy parity (`--spec 0` vs `--spec 16`) | - | 16 / 16 exact match | Verified |

### Unified `basalt-bench` Live Results (`build a4cfc94f79`, `175 W`)

| Scenario | Size | `pp4096` (wall) | `pp16384` (wall) | `tg conv` (acc / len) | `tg struct` (acc / len) | `tg prose` (acc / len) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| **`Qwen4-35B-A3B` PEER (`5070+3060`)** | 32.02 GiB | **7,718** (6,661) | **12,867** (11,239) | **263** (`60.0%` / `2.74`) | **594** (`93.4%` / `6.91`) | **227** (`51.9%` / `2.33`) |
| **`Qwen4-35B-A3B` Solo (`5070`)** | 32.02 GiB | **7,747** (7,074) | **12,887** (12,114) | **247** (`52.6%` / `2.46`) | **612** (`92.7%` / `6.92`) | **226** (`48.4%` / `2.06`) |
| **`Muse Glimmer 1.5 30B` `SPLIT_AMPERE`** | 17.98 GiB | **894** (885) | **891** (888) | **33** (`12.5%` / `14.87`) | **165** (`93.2%` / `14.89`) | **25** (`8.2%` / `14.93`) |
| `Gemma-4-12B-it-F8` Solo (`5070`) | 13.40 GiB | - | - | - | - | OOM at `blk.47.ffn_gate` (12 GB FP8 ceiling) |

### Extreme Dual-12GB Tuning (768K, `kv-pool=full`, `vram-reserve-mib=256`, `vision=dynamic`)

| Card | Idle VRAM | Peak VRAM (15,773-tok prefill) | Free Headroom at Idle |
| --- | ---: | ---: | ---: |
| RTX 5070 (12,227 MiB) | 10,632 MiB | 10,638 MiB (+6 MiB) | 1,143 MiB |
| RTX 3060 (12,288 MiB) | 10,957 MiB | 10,973 MiB (+16 MiB) | 955 MiB |

Full details: [ALL_MODELS_RTX5070_RTX3060.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.md) and [rtx5070-12g_rtx3060-12g.md](engines/basalt-v0.10/models/muse-glimmer-1.5/benchmarks/rtx5070-12g_rtx3060-12g.md).

## All Tested Models on RTX 5070 12GB + RTX 3060 12GB

| Model & Engine | Mode | Max Context | Headline Speed | Host RAM Offload | Setup Guide |
| --- | --- | ---: | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` patched) | `split` | **768K** | `pp4096 894 t/s`, `tg struct 165 t/s`, `T=1 26.8 t/s` | **0 B** | [GUIDE.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.md) |
| Qwen4-35B-A3B NVFP4 (`basalt`, 5-slot) | `peer` | **512K** pool | `pp16384 12,867`, `tg conv 263`, warm agg **`338.1 t/s`** | ~14-18 GiB | [GUIDE.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.md) |
| Qwen4-35B-A3B NVFP4 (`basalt`, 5070 only) | `solo` | **512K** | `pp16384 12,887`, `tg conv 247`, `480K 141.1 t/s` | ~14-18 GiB | [GUIDE.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.md) |
| `Gemma-4-12B-it-F8` (`basalt`, 5070 only) | `solo` | - | OOM at `blk.47.ffn_gate` (13.40 GiB FP8) | - | [FAQ](docs/04-troubleshooting-and-faq.md) |
| Inkling-2-Mini NVFP4 (`basalt`, 5070 only) | `solo` | ~60K target | Deferred after validation | None | [GUIDE.md](engines/basalt-v0.10/models/inkling-2-mini/GUIDE.md) |
| Muse Glimmer 1.5 30B INT4 (`llama.cpp` CUDA) | `split 9,9` | `128K q8_0` / `256K q4_0` | `448K` OOM on both `q8_0` and `q4_0` | None | [GUIDE.md](engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.md) |
| Qwen4-35B-A3B UD-IQ4_XS (GGUF / Strata) | Dual GPU | **1M** | `4K 109.6 t/s`, `120K 95.3 t/s`, `1M 17.9 t/s` | Yes | Retired (see matrix) |

Full SHA-256 registry, 1-5 slot sweeps, OOM logs, and aux AI coexistence footprints: [ALL_MODELS_RTX5070_RTX3060.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.md).

## Repository Layout

- `.github/workflows/ci.yml` - SHA-pinned GitHub Actions CI (patcher tests, planner self-test, syntax checks, sanitization audit)
- `docker/` - `Dockerfile.cuda13-builder`, `.env.example`, `compose.unified-router.yml`, `compose.multi-gpu-3card.yml`, `compose.muse-glimmer-split.yml`, `compose.qwen4-peer.yml`, `compose.aux-cpu.example.yml`
- `scripts/setup_mixed_gpu.sh` - Turn-key idempotent builder (image, pinned clone, patch, offline CUDA 13 build with `--secondary-archs`, cubin check, venv, configs)
- `scripts/check_mixed_gpu_env.sh` - Read-only GPU topology, compute capability, RAM, and cubin check (zero UUIDs printed)
- `scripts/mixed_gpu_planner.py` - Zero-dependency VRAM/RAM fit planner, 13 GPU-pair presets, and Basalt v2 JSON config emitter
- `docs/01-why-50xx-30xx-fails.md` - All 7 root causes and exact fixes for mixed `sm_120 + sm_86` split
- `docs/02-ampere-bf16-mma.md` - Register-spill analysis and Ampere BF16 `m16n8k16` MMA kernel design
- `docs/03-vram-11g-tuning.md` - Dual-12GB VRAM accounting, `kv-pool=full`, `vision_room`, and `768K` tuning
- `docs/04-troubleshooting-and-faq.md` - Common build/runtime errors, `12B FP8` ceiling, hot-switching, and PCIe x4 guidance
- `docs/05-custom-gpu-combinations.md` - (optional) Custom Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), asymmetric VRAM, and 3-GPU setup guide
- `engines/basalt-v0.10/UPSTREAM_PIN.json` - Pinned upstream repo, tag, commit, and CUDA version
- `engines/basalt-v0.10/unified-router.example.json` - Single-container router config (`Qwen4-35B-A3B` + `Muse-Glimmer-1.5` 768K / 4-slot)
- `engines/basalt-v0.10/models/muse-glimmer-1.5/` - Patcher, standalone pytest suite, example config, [GUIDE.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.md), and benchmark report
- `engines/basalt-v0.10/models/qwen4-35b-a3b/` - 5-slot PEER config, multi-profile router config, and [GUIDE.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.md)
- `engines/basalt-v0.10/models/inkling-2-mini/` - Solo config profile and [GUIDE.md](engines/basalt-v0.10/models/inkling-2-mini/GUIDE.md)
- `engines/llama-cpp/models/muse-glimmer-1.5/` - Router presets, hardened Compose, and [GUIDE.md](engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.md)
- `benchmarks/ALL_MODELS_RTX5070_RTX3060.md` - Complete model, pack SHA-256, OOM, and speed compendium (`EN`/`KO`/`JA`)
- `benchmarks/stream_bench.py` - OpenAI-compatible SSE streaming benchmark (TTFT, prefill/decode t/s, warm cache hit, optional peak VRAM)
- `scripts/audit_public_sanitization.py` - Reusable pre-push privacy and secret leak scanner for public repositories

## Quick Start (Turn-Key RTX 5070 + RTX 3060)

1. Check host readiness (without printing GPU UUIDs) and plan your VRAM/RAM budget:
   ```bash
   bash scripts/check_mixed_gpu_env.sh
   python3 scripts/mixed_gpu_planner.py --main-vram-gb 12 --sec-vram-gb 12 --host-ram-gb 32 --mode unified
   ```
2. Copy `docker/.env.example` to `docker/.env` and set your GPU UUIDs (`GPU_BLACKWELL`, `GPU_AMPERE`) and `BASALT_ROOT`.
3. Build the CUDA 13 image, patch `basalt v0.10.0`, compile both `museglimmer` and `qwen4exp`, verify `sm_120` + `sm_86` cubins, and seed configs (including `unified_router.json`) in one command:
   ```bash
   bash scripts/setup_mixed_gpu.sh all
   ```
4. Place your `.basalt` packs inside `$BASALT_ROOT/models/` (SHA-256 list in [ALL_MODELS_RTX5070_RTX3060.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.md)).
5. Launch the **Unified Router** (hot-switch `Qwen4-35B-A3B` <-> `Muse-Glimmer-1.5` via `POST /v1/load`) or a dedicated stack on `127.0.0.1:18990`:
   ```bash
   docker compose --env-file docker/.env -f docker/compose.unified-router.yml up -d
   # Or standalone stacks:
   docker compose --env-file docker/.env -f docker/compose.muse-glimmer-split.yml up -d
   docker compose --env-file docker/.env -f docker/compose.qwen4-peer.yml up -d
   ```
6. Measure live SSE throughput with `python3 benchmarks/stream_bench.py --base-url http://127.0.0.1:18990`. Errors and tips: [docs/04-troubleshooting-and-faq.md](docs/04-troubleshooting-and-faq.md).

> **Note (Other GPU Combinations):** Want to pair another Blackwell primary card with Ampere (`sm_80`/`sm_86`), Ada Lovelace (`sm_89`), Hopper (`sm_90`), or a 3-GPU layout? The patcher (`-DBASALT_SPLIT_ARCHS`), `setup_mixed_gpu.sh --secondary-archs auto`, `mixed_gpu_planner.py --list-presets`, and `docker/compose.multi-gpu-3card.yml` support custom pairs as an optional setup (unbenchmarked outside RTX 5070 + RTX 3060) — see [docs/05-custom-gpu-combinations.md](docs/05-custom-gpu-combinations.md).

## License & Notices

Released under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for upstream `basalt` (MIT) and model attributions.

If you spot any copyright, license, attribution, privacy, or security issue, **we would sincerely appreciate it if you let us know**. Please open a GitHub Issue for copyright, license, or attribution concerns, or use the repository **Security** tab (**Report a vulnerability**) for private security or privacy reports. Details: [SECURITY.md](SECURITY.md).
