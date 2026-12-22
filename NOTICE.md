# Third-Party Notices

This repository (`Basalt-Mixed-GPU`) contains standalone patch generators, custom Ampere fallback CUDA/PTX kernels, configuration templates, documentation, and benchmark scripts. It does **not** redistribute upstream `basalt` source trees, compiled binaries, or model weights.

## Upstream Engine

- **Project:** `basalt` (`jesdga95/basalt`)
- **URL:** https://github.com/jesdga95/basalt
- **Pinned Tag:** `v0.10.0`
- **Pinned Commit:** `a4cfc94f798402d9895a55a68fdd3fafcc6ec429`
- **License:** MIT License (`Copyright (c) 2026 Jesús Gulfo`)
- `patch_basalt_v10_muse_ampere.py` and `test_patch_basalt_v10_muse_ampere.py` contain short verbatim anchor snippets from `jesdga95/basalt` strictly for deterministic patching and unit-testing under the MIT License below.
- Users clone upstream `basalt` directly and apply the patch script locally. If you redistribute patched binaries or derived source files based on upstream `basalt`, retain the upstream MIT copyright and permission notice below.

```text
MIT License

Copyright (c) 2026 Jesús Gulfo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Referenced Secondary Engines

- **Project:** `llama.cpp` (`ggml-org/llama.cpp`)
- **License:** MIT License
- No `llama.cpp` source code or compiled binaries are redistributed in this repository; only example configuration templates and documentation are included.
- **Project:** **Strata** — referenced third-party inference runtime mentioned strictly in benchmark comparisons (not bundled or redistributed).

## Referenced Model Releases

- **Meta Muse Glimmer 1.5 30B (Apache-2.0)** — Basalt Pack: `jesdga/Muse-Glimmer-1.5-Basalt` (https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt)
- **Qwen4-35B-A3B (Apache-2.0)** — Basalt Packs: `jesdga/Qwen4-35B-A3B-Basalt` and referenced community Basalt packs
- **Inkling-2-Mini** — Referenced Basalt Packs: `jesdga/Inkling-2-Mini-Basalt` and community packs listed in the per-model guide
- **Gemma 4** — Referenced Basalt Pack: `jesdga/Gemma-4-Basalt` (`Gemma-4-12B-it-F8.basalt`, benchmarked strictly to document the single-12GB FP8 OOM ceiling; not bundled)
- **SDXL** — Referenced strictly in secondary-GPU workload routing notes (`Support-3060-GPU`); verify terms on the upstream model card
- **DFlash-2** — Referenced speculative drafter; verify terms on the upstream model card
- **Qwen3-TTS (Apache-2.0)** — Referenced strictly in benchmark and stack comparisons (not bundled)
- **mMARCO** — Referenced reranker mentioned strictly in benchmark and CPU auxiliary stack comparisons; verify terms on the upstream model card
- **EmbeddingGemma 2** — Referenced strictly in the CPU auxiliary stack example; verify terms on the upstream model card
- No model weights, tokenizers, or upstream model source code are redistributed here. Model weights are downloaded separately from their official distributors and remain governed by their respective licenses.

## CUDA / Container Toolchains

- `ampere_split.hpp` and `ampere_split.cu` are original clean-room implementations using public CUDA, PTX, and cuBLAS APIs.
- No NVIDIA binaries, runtime libraries (such as `libcublasLt.so.13`), SDK headers, or container images are redistributed in this repository.

## Trademarks & Non-Affiliation

NVIDIA, GeForce, RTX, CUDA, cuBLAS, Blackwell, Ampere, Ada Lovelace, Hopper, Meta, and Muse Glimmer are trademarks or registered trademarks of their respective owners. `Basalt-Mixed-GPU` is an independent community project and is not affiliated with, sponsored by, or endorsed by NVIDIA, Meta, or the upstream `basalt` authors.

## Reporting Attribution or License Concerns

If you discover any attribution error, missing credit, license mismatch, copyright concern, or accidental sensitive-data exposure, please let us know — **your help is genuinely appreciated**. Open a GitHub Issue for attribution, license, or copyright fixes, or see [SECURITY.md](SECURITY.md) for private security and privacy reporting.
