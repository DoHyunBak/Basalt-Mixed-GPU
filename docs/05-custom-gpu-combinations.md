# 05. Custom Mixed-GPU Combinations (Ampere, Ada Lovelace, Hopper, and 3-GPU Rigs)

**Languages:** English | [한국어](ko/05-custom-gpu-combinations.md) | [日本語](ja/05-custom-gpu-combinations.md)

The patcher, builder, planner, and Docker templates are no longer locked to `RTX 5070 12GB + RTX 3060 12GB`. Any **Blackwell (`sm_120` / `sm_121`)** primary card can be paired with **Compute Capability >= 8.0** secondary card(s), because the streaming W4A16 decode and tiled BF16 `mma.sync.aligned.m16n8k16` Tensor Core kernels share one portable PTX instruction baseline across Ampere, Ada Lovelace, and Hopper.

> **Provenance note:** Only **`RTX 5070 12GB (sm_120) + RTX 3060 12GB (sm_86)`** carries `[Measured]` benchmarks in this repository. All other pairs below are **`[Architecture-Compatible / Unbenchmarked]`** — please measure live throughput on your rig with `benchmarks/stream_bench.py`.

## 1. Architecture Compatibility Matrix

| Secondary Architecture | Example GPUs | `BASALT_SPLIT_ARCHS` | `Muse Glimmer 1.5` Split | `Qwen4-35B-A3B` PEER | Status |
| --- | --- | :---: | :---: | :---: | --- |
| **Ampere (`sm_86`)** | RTX 3060 / 3070 / 3080 / 3090 | `86` | Supported | `PEER_AMPERE=ON` | **`[Measured]`** on 5070+3060 (`12+12 GB`) |
| **Ampere DC (`sm_80`)** | A100 40GB / 80GB | `80` | Supported | `PEER_AMPERE=ON` | `[Architecture-Compatible]` |
| **Ada Lovelace (`sm_89`)** | RTX 4060 Ti / 4070 Ti / 4080 / 4090 | `89` | Supported | `PEER_ADA=ON` | `[Architecture-Compatible]` |
| **Hopper (`sm_90`)** | H100 | `90` | Supported | Solo on card 0 (no `PEER_HOPPER`) | `[Architecture-Compatible]` |
| **Blackwell (`sm_120`/`sm_121`)** | RTX 5060 Ti / 5070 / 5070 Ti / 5080 / 5090 | `none` | Native | Native | `[Native]` |
| **Turing (`sm_75`) & older** | RTX 20xx / T4 | - | **Unsupported** | Solo on card 0 | **No hardware BF16 MMA `m16n8k16`** |

## 2. Built-In Planner Presets

List all 13 built-in presets with exact build flags and provenance labels:

```bash
python3 scripts/mixed_gpu_planner.py --list-presets
```

Includes `5070+3060` (`[Measured]`), `5060ti-16g+3060`, `5070ti+3060`, `5070+3080-10g`, `5070+3090`, `5080+3090`, `5090+3090`, `5070+4060ti-16g`, `5080+4070ti-12g`, `5090+4090`, `5080+a100-40g`, `5090+5070`, and the 3-GPU preset `5080+3060+3060`.

## 3. End-to-End Workflow for Any Supported Rig

1. **Detect GPUs and recommended `--secondary-archs`** (zero UUIDs printed):
   ```bash
   bash scripts/check_mixed_gpu_env.sh
   ```
2. **Plan VRAM/RAM and emit a Basalt v2 JSON config** (preset or custom flags):
   ```bash
   # Preset example (RTX 5090 32GB + RTX 4090 24GB, Ada sm_89):
   python3 scripts/mixed_gpu_planner.py --preset 5090+4090
   python3 scripts/mixed_gpu_planner.py --preset 5090+4090 --emit-config > "$BASALT_ROOT/configs/unified_router.json"

   # Custom example (RTX 5070 Ti 16GB + RTX 3090 24GB, Ampere sm_86):
   python3 scripts/mixed_gpu_planner.py --main-vram-gb 16 --sec-arch sm_86 --sec-vram-gb 24 --host-ram-gb 64 --emit-config > "$BASALT_ROOT/configs/unified_router.json"
   ```
3. **Compile only the architectures your host needs** (or `auto` to detect via `nvidia-smi`):
   ```bash
   bash scripts/setup_mixed_gpu.sh all --secondary-archs auto
   # Or pin explicitly, e.g. Ada-only (faster compile):
   bash scripts/setup_mixed_gpu.sh all --secondary-archs 89
   # Or multiple secondary families in one binary:
   bash scripts/setup_mixed_gpu.sh all --secondary-archs "80;86;89"
   ```
   Verify embedded cubins afterwards:
   ```bash
   bash scripts/check_mixed_gpu_env.sh --basalt-bin "$BASALT_ROOT/src/bin/basalt" --expect-archs auto
   ```
4. **Configure `docker/.env`** using neutral variables (legacy `GPU_BLACKWELL` and `GPU_AMPERE` continue to work as fallbacks):
   ```bash
   GPU_PRIMARY=GPU-replace-with-your-primary-blackwell-uuid
   GPU_SECONDARY=GPU-replace-with-your-secondary-gpu-uuid
   # Optional for 3-GPU rigs:
   # GPU_TERTIARY=GPU-replace-with-your-tertiary-gpu-uuid
   BASALT_ROOT=/path/to/basalt-v0.10
   BASALT_CONFIG=/configs/unified_router.json
   ```
5. **Launch the matching Compose file:**
   ```bash
   # 2-GPU rigs:
   docker compose --env-file docker/.env -f docker/compose.unified-router.yml up -d
   # 3-GPU rigs:
   docker compose --env-file docker/.env -f docker/compose.multi-gpu-3card.yml up -d
   ```

## 4. Asymmetric VRAM: `split_main_first` vs `--gpu-share`

By default, Muse Glimmer 1.5 uses `split_main_first = true` so `basalt` fills the fast Blackwell primary card first and spills only the remaining layers onto secondary card(s). Leave `gpu-share` omitted unless you want to balance VRAM headroom across asymmetric cards manually (for example, keeping display/aux headroom free on card 0). To emit an explicit `gpu-share`, pass `--gpu-share` directly to the planner:

```bash
python3 scripts/mixed_gpu_planner.py --preset 5080+3060+3060 --gpu-share 15,11,11 --emit-config > "$BASALT_ROOT/configs/unified_router_3gpu.json"
```

## 5. Related References

- Troubleshooting & PCIe x4 slot guidance: [04-troubleshooting-and-faq.md](04-troubleshooting-and-faq.md)
- Reference measured numbers (`5070 + 3060`): [ALL_MODELS_RTX5070_RTX3060.md](../benchmarks/ALL_MODELS_RTX5070_RTX3060.md)
