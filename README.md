# Basalt-Mixed-GPU

Mixed-architecture multi-GPU patches, CUDA/PTX fallback kernels, VRAM tuning guides, and reproducible benchmarks for running modern FP4/BF16 models across **Blackwell (`sm_120`) + Ampere (`sm_86`)** GPUs on `basalt` (tested on **RTX 5070 12GB + RTX 3060 12GB**).

**Languages:** English | [한국어](README.ko.md) | [日本語](README.ja.md)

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

Full details and live `basalt serve` checks: [rtx5070-12g_rtx3060-12g.md](engines/basalt-v0.10/models/muse-glimmer-1.5/benchmarks/rtx5070-12g_rtx3060-12g.md).

## Repository Layout

- `docs/01-why-50xx-30xx-fails.md` - All 7 root causes and exact fixes for mixed `sm_120 + sm_86` split
- `docs/02-ampere-bf16-mma.md` - Register-spill analysis and Ampere BF16 `m16n8k16` MMA kernel design
- `docs/03-vram-11g-tuning.md` - Dual-12GB VRAM accounting, `kv-pool=full`, `vision_room`, and `768K` tuning
- `engines/basalt-v0.10/UPSTREAM_PIN.json` - Pinned upstream repo, tag, commit, and CUDA version
- `engines/basalt-v0.10/models/muse-glimmer-1.5/` - Patcher, standalone pytest suite, example config, guide, and benchmark report
- `benchmarks/stream_bench.py` - OpenAI-compatible SSE streaming benchmark (TTFT, prefill/decode t/s, warm cache hit, optional peak VRAM)
- `scripts/audit_public_sanitization.py` - Reusable pre-push leak scanner for public repositories

## Quick Start (5 Steps)

1. Export GPU UUIDs in your shell (never rely on hardcoded numeric indices):
   ```bash
   export GPU_BLACKWELL="GPU-your-blackwell-uuid"
   export GPU_AMPERE="GPU-your-ampere-uuid"
   ```
2. Clone upstream `basalt` at the pinned commit:
   ```bash
   git clone https://github.com/jesdga/basalt.git "$HOME/basalt-v0.10/src"
   git -C "$HOME/basalt-v0.10/src" checkout a4cfc94f798402d9895a55a68fdd3fafcc6ec429
   ```
3. Dry-run and apply the idempotent patcher:
   ```bash
   PATCH="engines/basalt-v0.10/models/muse-glimmer-1.5/patch_basalt_v10_muse_ampere.py"
   python3 "$PATCH" --src "$HOME/basalt-v0.10/src" --check
   python3 "$PATCH" --src "$HOME/basalt-v0.10/src" --apply
   ```
4. Build offline inside a CUDA 13 container with `-DSPLIT_AMPERE=ON -DPEER_AMPERE=ON` (full copy-paste command in [GUIDE.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.md)).
5. Run `basalt-bench`, `basalt serve`, or `python3 benchmarks/stream_bench.py --base-url http://127.0.0.1:18990`.

## License & Notices

Released under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for upstream `basalt` (MIT) and model attributions.
