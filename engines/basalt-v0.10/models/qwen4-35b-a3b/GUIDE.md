# Qwen4-35B-A3B Setup Guide (`basalt` Expert-Tier PEER & Solo, `sm_120 + sm_86`)

**Languages:** English | [한국어](GUIDE.ko.md) | [日本語](GUIDE.ja.md)

Complete settings used to run **Qwen4-35B-A3B NVFP4** (35B MoE, `32.02 GiB` pack) on **RTX 5070 12GB (`sm_120`) + RTX 3060 12GB (`sm_86`)** at up to **5 concurrent slots** inside a **512K KV pool** (up to `338.1 t/s` aggregate warm decode, `135/135` NIAH).

## 1. Verified Packs & SHA-256

| Alias | Hugging Face Repo | File | Size | SHA-256 |
| --- | --- | --- | ---: | --- |
| `Qwen4-official` | `jesdga/Qwen4-35B-A3B-Basalt` | `Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` |
| `Qwen4-swift` | `ukisai/Swift-Qwen4-35B-A3B-Basalt` | `Swift-Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052` |
| `Qwen4-uncensored` | `nokeepai/Qwen4-35B-A3B-Unbound-Basalt` | `Qwen4-35B-A3B-Unbound-NVFP4.basalt` | 32.02 GiB | `bbb7b9e60006ad5665f79d268019fb1d3bb7ec97ab38c3025a12c9ebab294c82` |
| `Qwen4-cybersecurity` (historical) | `johnlockejrr/Qwen4-35B-A3B-Cyber-Basalt` | `Qwen4-35B-A3B-Cyber.basalt` | 32.02 GiB | `e78d840e3e3775e1b1b0ba2b68ca42b0e8fb5a298fd383906d6fccce89b86479` |

## 2. Exact Settings Used

Single-model 5-slot config: [config.example.json](config.example.json)
Multi-alias router config (`max-loaded-models: 1`, 3 packs): [config.multi-profile.example.json](config.multi-profile.example.json)

| Key | Value | Why |
| --- | --- | --- |
| Build flags | `-DBASALT_MODELS="museglimmer;qwen4exp" -DPEER_AMPERE=ON` | Enables Ampere `sm_86` Expert-Tier PEER kernels |
| `gpu` / `gpu-mode` | `"0,1"` / `"peer"` (`"0"` for Solo) | `CUDA_DEVICE_ORDER=PCI_BUS_ID` keeps RTX 5070 as GPU 0 |
| `kv` / `max-context` | `"int8"` / `524288` | Shared `512K` KV pool across concurrent slots |
| `server.parallel` | `5` | `qwen4exp` requires fixed slot count (`--batch` / `parallel`, not `--max-running 1`) |
| `engine.ple-io` | `"direct"` | Keeps N-gram/PLE table overhead bounded |
| `engine.resident-experts` | `true` (with `ulimits.memlock: -1`) | Pins ~14-18 GiB experts in host RAM for `228.5 t/s` speed |
| `vram-reserve-mib` / `peer-reserve-mib` / `ram-reserve-mib` | `384` / `2048` / `6144` | Leaves room for ~2 GiB aux AI on 3060 and OS RAM headroom |
| `vision` / `script-filter` | `"dynamic"` / `"auto"` | Keeps vision tower on pinned host RAM |
| `Qwen4-uncensored` sampling | `temp 0.6`, `top-p 0.95`, `top-k 20`, `min-p 0.05`, `reasoning-budget-tokens 5000` | Verified Unbound sampling profile |

## 3. Critical Tuning Lessons

- **Concurrent KV budget (`<= ~400K`):** On `30.6 GiB` host RAM, keep total active KV across all 5 slots at or below `~400K` to prevent KV eviction cliffs (observed when all 5 slots hit `200K` simultaneously).
- **`btop` `Available` vs `Free`:** With `resident-experts: true`, Linux page cache makes `Free` look tiny while `Available` reflects real headroom (~`6,599 MiB` minimum during 5-slot sweeps).
- **Solo vs PEER:** Choose `"gpu": "0"` (Solo) to leave RTX 3060 completely idle (`1 MiB`) for heavy TTS/image jobs while keeping `197.3-220.0 t/s` decode; choose `"gpu-mode": "peer"` for `+58.3%` faster 3-slot cold aggregate decode and up to `338.1 t/s` warm aggregate decode.

## 4. Launch Command (From Repository Root)

```bash
cp engines/basalt-v0.10/models/qwen4-35b-a3b/config.example.json "$BASALT_ROOT/configs/qwen4_peer_5slot.json"
docker compose --env-file docker/.env -f docker/compose.qwen4-peer.yml up -d
```

Compare against all other tested models: [ALL_MODELS_RTX5070_RTX3060.md](../../../../benchmarks/ALL_MODELS_RTX5070_RTX3060.md).
