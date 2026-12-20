# Muse Glimmer 1.5 Setup Guide (`llama.cpp` CUDA GGUF, `sm_86;120a`)

**Languages:** English | [한국어](GUIDE.ko.md) | [日本語](GUIDE.ja.md)

Alternative dual-GPU GGUF setup tested on **RTX 5070 12GB + RTX 3060 12GB** before switching to patched `basalt v0.10.0` (`768K` NVFP4). Kept fully reproducible for users who prefer standard `llama.cpp` or Abliterated GGUF weights.

## 1. Verified GGUF Files & SHA-256

| Role | Hugging Face Repo | File | Size | SHA-256 |
| --- | --- | --- | ---: | --- |
| Main (4-bit) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15.69 GB | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| DFlash-2 Drafter | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.88 GB | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| Vision (`mmproj`) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1.66 GB | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |
| Uncensored (IQ4_XS) | `satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF` | `Muse-Glimmer-1.5-30B-Abliterated-IQ4_XS.gguf` | 15.97 GB | `3ca341a672a66c42f8576a739cc4a65dbe977bf2a67e5ce709a3a0c10ab3ae01` |
| Uncensored DFlash-2 | `satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF` | `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` | 1.57 GB | `ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a` |

## 2. Offline CUDA 13 Build (`llama.cpp` commit `cd2112d`)

Key build flags used inside the `basalt-mixed-gpu:cuda13-py312` container (`--network none`):

- `-DCMAKE_CUDA_ARCHITECTURES="86;120a"`
- `-DGGML_CUDA_FA_ALL_QUANTS=ON`
- `-DLLAMA_OPENSSL=OFF`
- Offline link fix for `libllama-server-impl.so`: provide a `libcuda.so.1` stub under `/tmp/cuda-stubs/` and pass `-Wl,-rpath-link` when building without an attached GPU driver.

## 3. Router Presets & Launch

Files included:
- [presets.example.ini](presets.example.ini) (3 router profiles: `Muse-Glimmer-1.5`, `Muse-Glimmer-1.5-workers` 4-slot unified KV, `Muse-Glimmer-1.5-uncensored`)
- [compose.llama-cpp-muse.yml](compose.llama-cpp-muse.yml) (hardened read-only Compose with UUID pins)
- CPU-only aux override (`0 MiB` VRAM): [compose.aux-cpu.example.yml](../../../../docker/compose.aux-cpu.example.yml)

```bash
docker compose --env-file docker/.env -f engines/llama-cpp/models/muse-glimmer-1.5/compose.llama-cpp-muse.yml up -d
```

## 4. Measured Memory-Fit Boundaries (`RTX 5070 + RTX 3060`)

- **`128K q8_0`, `9,9`, DFlash-2, Vision ON (aux stopped):** PASS (`11,344 / 10,547 MiB`, `21,891 MiB` total).
- **`256K q4_0`, `9,9`, DFlash-2, Vision OFF (aux CPU):** Target configured profile (`1.06x` KV of `128K q8_0`).
- **`448K q8_0`:** GPU 0 OOM (`878.87 MiB` loading `dflash`).
- **`448K q4_0`:** GPU 1 OOM (`526.56 / 465.41 MiB` `dflash` compute buffer).
- **Harmless log notice:** `dflash requires ctx_other to be set (this warning is normal during memory fitting)`.

All models comparison: [ALL_MODELS_RTX5070_RTX3060.md](../../../../benchmarks/ALL_MODELS_RTX5070_RTX3060.md).
