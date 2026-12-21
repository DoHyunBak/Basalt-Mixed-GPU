# Complete Model & Benchmark Compendium (RTX 5070 12GB + RTX 3060 12GB)

**Languages:** English | [한국어](ALL_MODELS_RTX5070_RTX3060.ko.md) | [日本語](ALL_MODELS_RTX5070_RTX3060.ja.md)

Every model, engine, memory-fit failure, and verified benchmark speed measured on a single **NVIDIA GeForce RTX 5070 (`12,227 MiB`, `sm_120`) + RTX 3060 (`12,288 MiB`, `sm_86`)** workstation (30.6 GiB host RAM, CUDA 13.0 container runtime). All numbers are copied verbatim from live runs with zero estimates.

## 1. Master Decision Matrix

| Model & Engine | Mode | Max Verified Context | Headline Speed | Host RAM Offload | Status / Guide |
| --- | --- | ---: | --- | --- | --- |
| **Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` patched)** | `split` (`sm_120 + sm_86`) | **768K** (`786,432`) | `pp4096 828 t/s`, `tg struct 158 t/s`, `tg conv 32 t/s`, `T=1 26.8 t/s` | **0 B** (100% VRAM) | Active ([GUIDE](../engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.md)) |
| **Qwen4-35B-A3B NVFP4 (`basalt`, Expert-Tier)** | `peer` (5 slots) | **512K** pool (`200K`/slot sweep) | `4K 219 t/s`, `48K 228.5 t/s`, `120K 225.7 t/s`, 5-slot warm agg **`338.1 t/s`** | ~14-18 GiB experts | Active ([GUIDE](../engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.md)) |
| **Qwen4-35B-A3B NVFP4 (`basalt`, 5070 only)** | `solo` | **512K** | `4K 220.0 t/s`, `48K 203.7 t/s`, `120K 197.3 t/s`, `480K 141.1 t/s` | ~14-18 GiB experts | Keeps 3060 free ([GUIDE](../engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.md)) |
| **Inkling-2-Mini NVFP4 (`basalt`, 5070 only)** | `solo` | ~60K target | Evaluated (`int8` / `fp8`) | None | Deferred ([GUIDE](../engines/basalt-v0.10/models/inkling-2-mini/GUIDE.md)) |
| **Qwen4-35B-A3B UD-IQ4_XS (GGUF / Strata)** | Dual GPU | **1M** (`1,048,576`) | `4K 109.6 t/s`, `120K 95.3 t/s`, `1M 17.9 t/s` | Yes | Retired (2x slower than Basalt) |
| **Muse Glimmer 1.5 30B INT4-Q4_K (`llama.cpp` CUDA)** | `split-mode layer 9,9` | `128K q8_0` (Vision ON) / `256K q4_0` (Vision OFF) | Memory-fit validated; `448K` OOM on both `q8_0` and `q4_0` | None | Superseded ([GUIDE](../engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.md)) |
| **InVRAM 12GB-1M (`.g8d`, ~2.5 bpw)** | Single GPU | 1M (claimed) | Rejected before deploy | - | Rejected (< 4-bit quality floor) |

## 2. Verified Model Packs & SHA-256 Registry

| Family | Hugging Face Repo | File | Size | SHA-256 |
| --- | --- | --- | ---: | --- |
| Muse Glimmer 1.5 (Official) | `jesdga/Muse-Glimmer-1.5-Basalt` | `Muse-Glimmer-1.5-30B-NVFP4.basalt` | 17.98 GiB | `81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e` |
| Muse Glimmer 1.5 (Uncensored) | `pfrdn/Muse-Glimmer-1.5-30B-NVFP4-Uncensored-Basalt` | `Muse-Glimmer-1.5-30B-NVFP4-Uncensored.basalt` | 17.982 GiB | `4cdbe76038ec152c90b0c27214aa3a79970500ea32f98437c18c88ef2c134efc` |
| Qwen4-35B-A3B (Official) | `jesdga/Qwen4-35B-A3B-Basalt` | `Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` |
| Qwen4-35B-A3B (Swift) | `ukisai/Swift-Qwen4-35B-A3B-Basalt` | `Swift-Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052` |
| Qwen4-35B-A3B (Unbound) | `nokeepai/Qwen4-35B-A3B-Unbound-Basalt` | `Qwen4-35B-A3B-Unbound-NVFP4.basalt` | 32.02 GiB | `bbb7b9e60006ad5665f79d268019fb1d3bb7ec97ab38c3025a12c9ebab294c82` |
| Inkling-2-Mini (Official) | `jesdga/Inkling-2-Mini-Basalt` | `Inkling-2-Mini-NVFP4-MX8.basalt` | 19.61 GB | `28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99` |
| Muse Glimmer 1.5 (GGUF) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15.69 GB | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| Muse Glimmer DFlash-2 (GGUF) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.88 GB | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| Muse Glimmer mmproj (GGUF) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1.66 GB | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |

Note: `Inkling-2-Mini` and `Qwen4-35B-A3B-Cyber` were evaluated during multi-model pack validation and later deferred in favor of the active `Muse Glimmer 1.5` and `Qwen4-35B-A3B` profiles.

## 3. Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` `a4cfc94f79` Patched Split)

| Metric | Naive Scalar FMA | BF16 MMA + T=1 GEMV | Speedup / Note |
| --- | ---: | ---: | --- |
| DFlash-2 verify (`T=16`) | 984.42 ms / window | 85.82 ms / window | **11.5x faster** |
| `T=1` decode (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | **2.0x faster** |
| Greedy parity (`--spec 0` vs `--spec 16`) | - | 16 / 16 exact match | Verified |
| `basalt-bench` `pp4096` / `pp16384` / `pp65536` | - | **828 / 827 / 686 t/s** | Ready in 6 s |
| `basalt-bench` `tg conv` / `struct` / `prose` | - | **32 / 158 / 23 t/s** | Accept 12.9% / 95.0% / 7.9% |
| Live `basalt serve` (Korean + Python) | - | 18.6 tok/s (219 tok in 11.79 s) | Incl. reasoning tokens |
| Extreme `768K` (`nvfp4`, `kv-pool=full`, `reserve=256`) | - | Idle `10,632 / 10,957 MiB` | 15,773-tok prefill peak `10,638 / 10,973 MiB` (`19.69 s`) |

## 4. Qwen4-35B-A3B NVFP4 (`basalt` PEER vs Solo vs GGUF Strata, 4K-480K)

| Context | Strata GGUF (`UD-IQ4_XS`) TTFT / Prefill / Decode | Basalt 5070 Solo TTFT / Prefill / Decode | Basalt 5070+3060 PEER TTFT / Prefill / Decode | PEER vs Strata |
| --- | --- | --- | --- | --- |
| `4K` | 1.91s / 2,224.8 / **109.6 t/s** | 0.63s / 6,877.4 / **220.0 t/s** | 0.67s / 6,354.5 / **219.0 t/s** | 2.86x prefill / **2.00x decode** |
| `48K` | 12.64s / 3,985.5 / **101.5 t/s** | 4.16s / 12,189.7 / **203.7 t/s** | 4.62s / 11,115.9 / **228.5 t/s** | 2.79x prefill / **2.25x decode** |
| `120K` | 32.63s / 3,763.2 / **95.3 t/s** | 10.76s / 11,574.0 / **197.3 t/s** | 11.25s / 11,062.3 / **225.7 t/s** | 2.94x prefill / **2.37x decode** |
| `256K` | - | 25.69s / 10,491.0 / **164.1 t/s** | 27.08s / 10,148.0 / **192.6 t/s** | 6/6 NIAH PASS |
| `384K` | - | 42.68s / 9,541.6 / **144.4 t/s** | 44.97s / 9,065.9 / **153.5 t/s** | 6/6 NIAH PASS |
| `480K` | - | 72.63s / 7,013.0 / **141.1 t/s** | 119.85s / 4,256.7 / **145.0 t/s** | 6/6 NIAH PASS |

Extended Strata GGUF context probe (`128K` to `1M`, all PASS): `128K` `102.0 t/s` (`2.10s`), `192K` `92.7 t/s`, `256K` `90.8 t/s`, `384K` `44.5 t/s`, `512K` `42.9 t/s`, `768K` `29.7 t/s`, `1M` `17.9 t/s` (`7.30s` TTFT, `6,678 MiB` host RAM free).

## 5. Qwen4-35B-A3B 1-5 Slot Concurrent Scaling (`basalt` PEER, 200K Waves)

| Config | 1-Stream Baseline | 16K Warm Agg (Per-Stream) | 48K Warm Agg (Per-Stream) | 120K Warm Agg (Per-Stream) | NIAH | Max VRAM (5070 / 3060) | Min RAM Free |
| --- | ---: | ---: | ---: | ---: | :---: | --- | ---: |
| PEER 1-slot | 223.8 t/s | 187.5 (187.5) | 186.1 (186.0) | 191.3 (191.3) | 11/11 | 11,280 / 9,944 MiB | 6,155 MiB |
| PEER 2-slot | 219.3 t/s | 256.8 (134.9) | 271.3 (139.3) | 249.8 (133.2) | 19/19 | 11,284 / 9,904 MiB | 6,404 MiB |
| PEER 3-slot | 171.5 t/s | 222.2 (98.3) | 317.4 (107.2) | 71.6 (61.1) | 27/27 | 11,282 / 9,908 MiB | 6,069 MiB |
| PEER 4-slot | 214.6 t/s | 336.2 (87.7) | 294.3 (79.5) | 191.4 (52.8) | 35/35 | 11,292 / 9,906 MiB | 6,108 MiB |
| **PEER 5-slot** | **228.2 t/s** | **338.1 (75.2)** | **286.2 (64.0)** | **205.2 (42.4)** | **43/43** | 11,296 / 9,906 MiB | 6,599 MiB |

- Total NIAH across 1-5 slots: **`135 / 135` (100%)**, `0` auxiliary errors.
- Keep aggregate active KV across concurrent slots at or below **`~400K`** inside a `512K` pool to avoid KV eviction latency cliffs (seen in the `200K x 5` cold/warm waves at `8.6 / 12.0 t/s`).
- 3-slot A/B (`Solo` vs `PEER`): `PEER` lifted cold aggregate decode from `147.1 t/s` to `232.9 t/s` (`+58.3%` on the tested wave).
- Prefix-cached RAG warm turn: Solo `6.73s -> 0.518s` (**-92.3%** TTFT), PEER `6.925s -> 0.406s` (**-94.1%** TTFT).
- Long-context `440K` check: Solo `51.863s / 122.3 t/s`, PEER `71.154s / 157.7 t/s`.

## 6. Muse Glimmer 1.5 (`llama.cpp` CUDA `sm_86;120a` GGUF) Memory-Fit Log

| Attempt | Context / KV | Split | Vision | Aux Services on 3060 | Result |
| --- | --- | --- | --- | --- | --- |
| 1 | `256K` | `11,7` | ON | 4 running (`6,255 MiB`) | GPU 1 OOM (`5,655.68 MiB` needed vs `5,658 MiB` free) |
| 2 | `256K` | `9,9` | ON | 3 running (no TTS) | `dflash` GPU 1 OOM (`526.56 / 465.41 MiB`) |
| **3** | **`128K q8_0`** | **`9,9`** | **ON** | **0 (stopped)** | **PASS (`11,344 / 10,547 MiB`, `21,891 MiB` total)** |
| 4 | `448K q8_0` | `9,9` | OFF | 0 (stopped) | GPU 0 OOM (`878.87 MiB` loading `dflash`) |
| 5 | `448K q4_0` | `9,9` | OFF | 0 (stopped) | GPU 1 OOM (`526.56 / 465.41 MiB`) |
| 6 | `256K q4_0` | `9,9` | OFF | 0 (stopped / CPU) | Configured target (`1.06x` KV of `128K q8_0`) |

Result: Patched `basalt v0.10.0` (`768K`, `nvfp4`, `vision=dynamic`, `10.63 / 10.96 GiB`) outclassed the `llama.cpp` GGUF ceiling by **3x context length** while keeping dynamic vision enabled.

### Basalt v0.10.0 (`build a4cfc94f79`, 175W) Unified `basalt-bench` Snapshot

| Scenario | Size | Ready / Wall | `pp4096` (wall) | `pp16384` (wall) | `tg conv` (accept / len) | `tg struct` (accept / len) | `tg prose` (accept / len) |
| --- | ---: | --- | ---: | ---: | --- | --- | --- |
| `Qwen4-35B-A3B` PEER (`5070+3060`) | 32.02 GiB | 18 s / 47 s | **7,718** (6,661) | **12,867** (11,239) | **263** (`60.0%` / `2.74`) | **594** (`93.4%` / `6.91`) | **227** (`51.9%` / `2.33`) |
| `Qwen4-35B-A3B` Solo (`5070`) | 32.02 GiB | 13 s / 39 s | **7,747** (7,074) | **12,887** (12,114) | **247** (`52.6%` / `2.46`) | **612** (`92.7%` / `6.92`) | **226** (`48.4%` / `2.06`) |
| `Muse Glimmer 1.5 30B` `SPLIT_AMPERE` | 17.98 GiB | 6 s / 150 s | **894** (885) | **891** (888) | **33** (`12.5%` / `14.87`) | **165** (`93.2%` / `14.89`) | **25** (`8.2%` / `14.93`) |
| `Gemma-4-12B-it-F8` Solo (`5070`) | 13.40 GiB | 3 s wall | - | - | - | - | OOM at `blk.47.ffn_gate` (12 GB FP8 ceiling) |

## 7. Coexisting Auxiliary AI Footprints (GPU vs CPU Override)

| Service | Model | RTX 3060 VRAM (GPU mode) | Concurrent Latency under Qwen4 PEER | CPU Override VRAM |
| --- | --- | ---: | --- | ---: |
| Embed | `embeddinggemma-2-Q8_0.gguf` | 760 MiB | 6.5 ms avg (`0` err) | **0 MiB** |
| STT | `whisper-server` | 888 MiB | - | **0 MiB** |
| Rerank | `mmarco` | 350 MiB | 4.9 ms avg (`0` err) | **0 MiB** |
| TTS (heavy) | `Qwen3-TTS-12Hz-1.7B` (`bf16`) | 4,232 MiB | On-demand | **0 MiB** (CPU TTS) |

Subtotal without heavy `Qwen3-TTS`: **`1,998 MiB`** (fits comfortably alongside Qwen4-35B-A3B PEER). For **Muse Glimmer 1.5 `768K`**, move Embed/STT/Rerank/TTS to CPU (`0 MiB` VRAM) so all `24.5 GiB` of dual-GPU VRAM stays dedicated to the LLM.
