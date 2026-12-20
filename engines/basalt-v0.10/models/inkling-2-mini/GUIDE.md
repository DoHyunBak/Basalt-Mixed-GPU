# Inkling-2-Mini Setup Guide (`basalt`, RTX 5070 Solo `sm_120`)

**Languages:** English | [한국어](GUIDE.ko.md) | [日本語](GUIDE.ja.md)

Configuration profile evaluated for **Inkling-2-Mini** on RTX 5070 12GB (`sm_120`, GPU 0). Kept in this repository for reproducible reference; later deferred in favor of `Muse Glimmer 1.5` (768K dense split) and `Qwen4-35B-A3B` (512K 5-slot PEER).

## 1. Verified Packs & SHA-256

| Alias | Hugging Face Repo | File | Size | SHA-256 | KV |
| --- | --- | --- | ---: | --- | --- |
| `Inkling2-official` | `jesdga/Inkling-2-Mini-Basalt` | `Inkling-2-Mini-NVFP4-MX8.basalt` | 19.61 GB | `28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99` | `int8` |
| `Inkling2-uncensored` | `nokeepai/Inkling-2-Mini-Unbound-Basalt` | `Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt` | 19.73 GB | `4daef29325bae3dc8cb07d435204087855be0cfda78dc9ac7c7e317a10c7301c` | `fp8` |
| `Inkling2-cybersecurity` | `Saiko016/Inkling-2-Mini-Cyber-Basalt-v2` | `inkling-cyber-v2.basalt` | 17.70 GB | `4437752581b9594c3a20167492e53100ad496f76f4fd79a1bc6258d5ecb3cabd` | `fp8` |

## 2. Exact Profile Parameters ([config.example.json](config.example.json))

- **`gpu: "0"`:** With `CUDA_DEVICE_ORDER=PCI_BUS_ID`, container GPU 0 always stays pinned to RTX 5070 (`sm_120`).
- **`kv`:** `int8` for `Inkling2-official`, `fp8` for `Inkling2-uncensored` and `Inkling2-cybersecurity`.
- **Sampling & loop guard:** `temperature: 0.6`, `top-p: 1.0`, `thinking-loop-tokens: 128`, `reasoning-budget-tokens: 8192` (official) / `4096` (unbound, cyber).
- **Build flag:** Include `inkling2` in `-DBASALT_MODELS="museglimmer;qwen4exp;inkling2"` when rebuilding via `scripts/setup_mixed_gpu.sh`.

## 3. Why Deferred

Compared to `Muse Glimmer 1.5` (30B dense, `768K` context, `0 B` host RAM offload) and `Qwen4-35B-A3B` (512K pool, 5 concurrent slots, `228.5 t/s`), `Inkling-2-Mini` offered a smaller context budget (~`60K` window target) and lower overall utility, so its packs were retired after validation.

All models comparison: [ALL_MODELS_RTX5070_RTX3060.md](../../../../benchmarks/ALL_MODELS_RTX5070_RTX3060.md).
