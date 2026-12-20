# 03. Pushing Dual 12GB GPUs to ~11 GiB Safely

**Languages:** English | [한국어](ko/03-vram-11g-tuning.md) | [日本語](ja/03-vram-11g-tuning.md)

Both RTX 5070 (`12,227 MiB`) and RTX 3060 (`12,288 MiB`) sit around 12 GiB per card (`~24.5 GiB` total). This guide explains how `basalt v0.10.0` budgets VRAM in `--gpu-mode split` and how to reach **768K context (`786,432`)** with `kv-pool=full` without OOM.

## Why Host RAM Stays Free (vs Large MoE Models)

A 30B-class MoE pack (~32 GiB) spills experts into host RAM (`resident-experts`). Muse Glimmer 1.5 30B NVFP4 with DFlash-2 is **16.33 GiB** of dense weights (`14.59 GiB` base + `1.74 GiB` drafter), so **100% of weights and KV caches stay inside the two 12GB GPUs** with zero RAM offload.

## How `split.cpp` Budgets Each Card

In `src/models/museglimmer/split.cpp`, placement checks:

- **`main_fixed_bytes` (Card 0):** embedding, final norm, LM head, DFlash-2 drafter weights, fixed per-session scratch, and **`vision_room`** (~800 MiB when `"vision": "dynamic"`).
- **`card_fixed_bytes` (Every card):** prompt path workspace, rotary tables, cuBLAS scratch, `kCardSlack`, and per-slot CUDA graph memory (`kSessionGraphs`).
- **`main_reserve`:** controlled by `engine.vram-reserve-mib` (defaulting higher than necessary when you want maximum context).
- **`kv-pool: "full"`:** reserves the KV pool upfront during engine startup so peak VRAM during long prefills stays almost flat.

## Why `fp8` and `int8` at 512K Were Refused with `vision=dynamic`

With `vram-reserve-mib=256` and `vision=dynamic` enabled on Card 0, Card 1 (RTX 3060, layers 19-51) had `11.0 GiB` free after fixed allocations:

| Config Attempt | Outcome | Engine Reason |
| --- | --- | --- |
| `int8`, `512K`, `reserve=256`, `vision=dynamic` | Skipped | GPU 1 needs `11.6 GiB`, `11.0 GiB` free |
| `fp8`, `512K`, `reserve=256`, `vision=dynamic` | Skipped | GPU 1 needs `11.5 GiB`, `11.0 GiB` free |
| `nvfp4`, `512K`, `reserve=512`, `vision=dynamic` | Accepted | Idle `10,280 / 10,401 MiB`, 6K prefill OK (`7.92 s`) |
| **`nvfp4`, `768K`, `reserve=256`, `vision=dynamic`** | **Accepted** | **Idle `10,632 / 10,957 MiB`, 15.7K prefill OK (`19.69 s`)** |

## Observed Prefill Headroom (768K, `nvfp4`, `kv-pool=full`)

| Card | Idle Used | Peak Used (15,773-tok prefill) | Delta | Remaining Free |
| --- | ---: | ---: | ---: | ---: |
| RTX 5070 (`12,227 MiB`) | 10,632 MiB | 10,638 MiB | +6 MiB | 1,143 MiB |
| RTX 3060 (`12,288 MiB`) | 10,957 MiB | 10,973 MiB | +16 MiB | 955 MiB |

Because `kv-pool=full` pre-allocates the KV pool and the prompt path uses bounded tiled buffers, a 15.7K-token prefill only added **+6 MiB** on GPU 0 and **+16 MiB** on GPU 1.

## Trade-Off Knobs

- **Need `fp8` or `int8` KV precision?** Set `"vision": "off"` to reclaim `vision_room` on Card 0, or lower `"max-context"` below `512K`, or tune `"gpu-share"`.
- **Keep `"vram-reserve-mib": 256` minimum** if running desktop/compositor workloads on either GPU; if headless, monitor peak VRAM with `benchmarks/stream_bench.py --nvidia-smi` across `4K..256K` prompts before lowering further.
