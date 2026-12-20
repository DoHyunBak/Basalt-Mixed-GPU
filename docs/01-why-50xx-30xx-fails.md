# 01. Why Mixing RTX 50xx (`sm_120`) and RTX 30xx (`sm_86`) Fails in `basalt v0.10.0`

**Languages:** English | [한국어](ko/01-why-50xx-30xx-fails.md) | [日本語](ja/01-why-50xx-30xx-fails.md)

When splitting Muse Glimmer 1.5 30B NVFP4 across a Blackwell main card (`sm_120`, e.g. RTX 5070) and an Ampere secondary card (`sm_86`, e.g. RTX 3060), seven distinct failures occur in sequence. This document captures each root cause and the exact fix applied by `patch_basalt_v10_muse_ampere.py`.

## 1. `sm_120`-Only TMA Instructions in `attn_prompt.cu`

- **Symptom:** Prompt attention fails to compile for `sm_86` or traps at runtime with `no kernel image is available for execution on the device`.
- **Root Cause:** `src/models/museglimmer/kernels/attn_prompt.cu` uses Blackwell Tensor Memory Accelerator (`cp.async.bulk.tensor`) instructions unavailable on Ampere.
- **Fix:** Keep `attn_prompt.cu` compiled strictly for `sm_120`. Dispatch runtime calls on `sm_86` (`amp_current_device_is_ampere()`) to `amp_attn_prompt(...)`, a non-TMA FlashAttention-2 kernel using `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` supporting `KvType::F16`, `F8`, `I8`, and `N4`.

## 2. `gpu_select.cpp` Rejects Non-Main-Arch Split Cards

- **Symptom:** Startup aborts refusing the Ampere secondary card with `split and tensor run on sm_120 cards`.
- **Root Cause:** `gpu_select.cpp` only checked `gpu_main_supported(g)` in `GpuMode::Split` and had no separate capability flag for models carrying Ampere split fallback kernels.
- **Fix:** Add `-DSPLIT_AMPERE=ON` in `CMakeLists.txt` / `cmake/core_libs.cmake`, add `cuda_cc_split_compiled(major, minor)` in `include/basalt/core/cuda_cc.hpp`, add `GpuModes::split_ampere` in `include/basalt/program/gpu_select.hpp`, and allow `sm_86` secondary cards in `GpuMode::Split` only when the model declares `split_ampere = true` (set on Muse Glimmer's `adapter.cpp`).

## 3. CMake Include Order Drops `sm_86` Cubins from `museglimmer_kernels`

- **Symptom:** Binary links and contains `sm_86` overall (`cuobjdump --list-elf basalt`), yet crashes on the first layer with `museglimmer amp_w4a16_gemm: no kernel image is available for execution on the device`.
- **Root Cause:** Setting `BASALT_PEER_ARCH_FLAGS` in `cmake/core_libs.cmake` did not cover `museglimmer_kernels`, so `ampere_split.cu.o`, `attn.cu.o`, `attn_mma.cu.o`, and `glue.cu.o` only carried `sm_120` cubins while `elementwise.cu.o` carried `sm_120 sm_80 sm_86`.
- **Fix:** Inside `src/models/museglimmer/museglimmer.cmake`, set `COMPILE_OPTIONS` (`--generate-code=arch=compute_86,code=sm_86` and `compute_80,code=sm_80`) directly on `ampere_split.cu`, `attn.cu`, `attn_mma.cu`, and `glue.cu` **before** `add_library(museglimmer_kernels ...)`, while explicitly excluding `attn_prompt.cu`.

## 4. `window_gemm.cu` Queries Occupancy on the Wrong Device

- **Symptom:** Load completes across both cards and then immediately crashes with `window gemm: occupancy: no kernel image is available for execution on the device`.
- **Root Cause:** `active_blocks()` called `cudaOccupancyMaxActiveBlocksPerMultiprocessor` on the current CUDA device (`cuda1` = `sm_86`) even though planning targets `plan_dev` (`cuda0` = `sm_120`).
- **Fix:** Add an RAII `RestoreDev` guard inside `window_gemm.cu` so occupancy queries temporarily switch to `plan_dev` (when set and different from the current device) and restore the caller's device on scope exit.

## 5. DFlash-2 Tap Events Skipped Alongside `MainCardBlas`

- **Symptom:** Model loads with drafter enabled and fails at first decode step with `window gemm: pack: invalid resource handle`.
- **Root Cause:** In `PromptPath::init`, guarding the entire secondary-card branch with `!ampere_` accidentally skipped creating `tap_sent_` and `tap_used_` CUDA events needed by DFlash-2.
- **Fix:** Keep the outer `if (m.cut().split() && dev != m.device())` block intact and guard only `MainCardBlas` initialization with `if (!ampere_)`, ensuring drafter tap events are always created on secondary cards.

## 6. C++20 `void* dact_` Cast and Cross-GPU Boundary `l0_attn_norm_`

- **Symptom:** Compile error `invalid conversion from 'void*' to 'uint16_t*'` in `PromptPath::forward_ampere`, plus missing layer-0 attention norm weights on secondary card boundaries.
- **Root Cause:** `dact_` is stored as `void*` in `PromptPath`, and the split card's first transformer layer expects `attn_norm` accessible locally during prefill.
- **Fix:** Use `static_cast<uint16_t*>(dact_)` and add `PromptPath::init_ampere_l0_norm(m, card, err)` copying the boundary norm tensor once via `cudaMemcpyPeer` inside `split_forward.cpp`.

## 7. Host CUDA 13 Loader Path, `/tmp` Sizing, and Docker UUID CSV Quoting

- **Host missing `libcublasLt.so.13`:** Running the compiled binary directly on a host without the CUDA 13 runtime fails with `cuBLAS 13 did not load`. Run `basalt` and `basalt-bench` inside the CUDA 13 container with `-e LD_LIBRARY_PATH=/usr/local/cuda/lib64`.
- **Container `/tmp` space:** Engine logs and benchmark scratch files live under `/tmp`; mount `--tmpfs /tmp:rw,size=8g` (or at least `2g` for smoke tests).
- **Multiple GPU UUIDs in Docker:** Passing two UUIDs requires inner quotes around the `device=...` value:
  `--gpus "\"device=$GPU_BLACKWELL,$GPU_AMPERE\""` plus `-e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES="$GPU_BLACKWELL,$GPU_AMPERE"`.
