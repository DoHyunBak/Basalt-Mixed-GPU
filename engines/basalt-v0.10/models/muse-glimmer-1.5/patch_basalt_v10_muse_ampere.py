#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
# Contains short verbatim patch anchors from jesdga95/basalt (MIT, Copyright (c) 2026 Jesús Gulfo). See NOTICE.md.
"""Deterministic, idempotent patcher for Basalt v0.10.0 Muse Glimmer 1.5 mixed-arch split.

Enables Blackwell (sm_120, e.g. RTX 5070, card 0: native FP4, embedding, head, DFlash-2, dynamic vision)
+ Ampere (sm_80/86), Ada Lovelace (sm_89), or Hopper (sm_90) secondary card(s) (card 1+: spilled transformer layers
via streaming W4A16 decode kernels, NVFP4-to-BF16 tiled cuBLAS prefill, and non-TMA FlashAttention-2) in `--gpu-mode split`.

Usage:
    python3 patch_basalt_v10_muse_ampere.py --src ~/basalt-v0.10/src --check
    python3 patch_basalt_v10_muse_ampere.py --src ~/basalt-v0.10/src --apply
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import sys

MARKER = "basalt-mixed-gpu split_ampere"

AMPERE_SPLIT_HPP = r"""// src/models/museglimmer/kernels/ampere_split.hpp - Ampere (sm_80/86), Ada (sm_89), and Hopper (sm_90) secondary-card fallback kernels for Muse Glimmer split.
// basalt-mixed-gpu split_ampere
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
#pragma once

#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::museglimmer {

/// Cached check: true when device `dev` reports compute capability major in [1, 11] (e.g. Ampere sm_86).
bool amp_is_ampere_device(int dev);

/// Cached check on the current CUDA device.
bool amp_current_device_is_ampere();

/// Streaming NVFP4-planes x BF16-activation GEMV/GEMM for decode/batch windows (T <= 64) on sm_86.
/// Supports n=1 Epilogue::Store and n=2 Epilogue::SwiGLU (writing act_out BF16 and optionally m[0].y FP32).
void amp_w4a16_gemm(const kernels::wgemm::Call& c, const void* act_bf16, int T, void* stream);

/// Dequantize sub-matrix [row0, row0+n_rows) x [k0, k0+n_k) of an NVFP4-planes matrix [total_rows][total_k]
/// into row-major BF16 [n_rows][n_k] without the global FP32 tensor scale.
/// Requires row0 % 128 == 0 (or any row0), k0 % 2 == 0, n_k % 2 == 0.
void amp_nvfp4_to_bf16_slice(const uint8_t* planes, int64_t total_rows, int64_t total_k,
                             int64_t row0, int64_t n_rows, int64_t k0, int64_t n_k,
                             uint16_t* out_bf16, void* stream);

/// RMSNorm(x) * w -> row-major BF16 [rows][width].
void amp_rms_norm_bf16(const float* x, const float* w, float eps, int rows, int width,
                       uint16_t* out_bf16, void* stream);

/// Elementwise FP32 -> BF16 conversion.
void amp_f32_to_bf16(const float* in, int64_t n, uint16_t* out_bf16, void* stream);

/// Elementwise SwiGLU(gate, up) -> BF16.
void amp_swiglu_to_bf16(const float* gate, const float* up, int64_t n, uint16_t* out_bf16, void* stream);

/// Non-TMA FlashAttention-2 prompt kernel using mma.sync.aligned.m16n8k16.f32.f16.f16.f32 on sm_86.
/// Supports KvType::F16, F8, I8, N4 for both sliding-window and global layers.
void amp_attn_prompt(const AttnPrompt& p, int rows, void* stream);

}  // namespace basalt::models::museglimmer
"""

AMPERE_SPLIT_CU = r"""// src/models/museglimmer/kernels/ampere_split.cu - Ampere (sm_80/86), Ada (sm_89), and Hopper (sm_90) secondary-card kernels for Muse Glimmer split.
// basalt-mixed-gpu split_ampere
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
#include "ampere_split.hpp"
#include "kv_fp4.cuh"

#include "basalt/kernels/nvfp4_planes.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;

constexpr int kHd = kHeadDim;  // 128

bool check_cuda_error(const char* where) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(e));
    }
    return true;
}

__device__ __forceinline__ float amp_e2m1(uint32_t code) {
    // Exact bit mapping matching kv_fp4.cuh (0, 0.5, 1, 1.5, 2, 3, 4, 6 with bit 3 sign).
    return __half2float(__ushort_as_half((unsigned short) (((code & 8u) << 12) | ((code & 7u) << 9)))) * 16384.0f;
}

__device__ __forceinline__ float amp_ue4m3(uint8_t s) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) s, __NV_E4M3)));
}

__device__ __forceinline__ float amp_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ uint16_t amp_f32_to_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint32_t amp_h2u(__half2 h) {
    uint32_t u = 0;
    memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ float amp_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ void amp_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ __half2 amp_e2m1x2_raw(uint32_t byte) {
    const uint32_t u = ((byte & 0x08u) << 12) | ((byte & 0x07u) << 9)
                     | ((byte & 0x80u) << 24) | ((byte & 0x70u) << 21);
    __half2 h2;
    memcpy(&h2, &u, sizeof(h2));
    return h2;
}

__device__ __forceinline__ uint32_t amp_byte_to_bf16x2(uint32_t byte, float s_scaled) {
    const float2 f = __half22float2(amp_e2m1x2_raw(byte));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * s_scaled, f.y * s_scaled);
    uint32_t out = 0;
    memcpy(&out, &b, sizeof(out));
    return out;
}

__device__ __forceinline__ float2 amp_bf16x2_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xffffu) << 16), __uint_as_float(u & 0xffff0000u));
}

__device__ __forceinline__ void amp_mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float amp_dot16_raw(uint2 packed, const float2 af[8]) {
    const uint32_t w[2] = {packed.x, packed.y};
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t x = w[i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float2 wf = __half22float2(amp_e2m1x2_raw((x >> (8 * b)) & 0xffu));
            const float2 av = af[i * 4 + b];
            sum = fmaf(wf.x, av.x, sum);
            sum = fmaf(wf.y, av.y, sum);
        }
    }
    return sum;
}

// ---- T == 1 barrier-free coalesced NVFP4-planes x BF16 GEMV ----
template <int kWarps, bool kSwiGLU>
__global__ void __launch_bounds__(kWarps * 32) amp_w4a16_gemv_t1_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ sc0, const float* __restrict__ gs0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ sc1, const float* __restrict__ gs1,
    int64_t rows, int64_t K,
    const uint16_t* __restrict__ act, int t0,
    float* __restrict__ y0, int64_t ld_y0,
    uint16_t* __restrict__ act_out,
    bool aligned16) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * kWarps + warp;
    if (r >= rows) return;

    const int64_t half_k = K >> 1;
    const uint8_t* r0_codes = w0 + r * half_k;
    const uint8_t* r1_codes = kSwiGLU ? (w1 + r * half_k) : nullptr;
    const uint16_t* act_row = act + (int64_t) t0 * K;

    float acc0 = 0.f;
    float acc1 = 0.f;
    for (int64_t k = (int64_t) lane * 16; k < K; k += 512) {
        float2 af[8];
        if (aligned16) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(act_row + k);
            const uint4 a1 = *reinterpret_cast<const uint4*>(act_row + k + 8);
            af[0] = amp_bf16x2_to_f32x2(a0.x);
            af[1] = amp_bf16x2_to_f32x2(a0.y);
            af[2] = amp_bf16x2_to_f32x2(a0.z);
            af[3] = amp_bf16x2_to_f32x2(a0.w);
            af[4] = amp_bf16x2_to_f32x2(a1.x);
            af[5] = amp_bf16x2_to_f32x2(a1.y);
            af[6] = amp_bf16x2_to_f32x2(a1.z);
            af[7] = amp_bf16x2_to_f32x2(a1.w);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                af[j] = make_float2(amp_bf16_to_f32(act_row[k + 2 * j]),
                                    amp_bf16_to_f32(act_row[k + 2 * j + 1]));
            }
        }
        const int64_t g = k >> 4;
        const uint2 p0 = *reinterpret_cast<const uint2*>(r0_codes + (k >> 1));
        const float s0 = amp_ue4m3(sc0[bk::nvfp4p::scale_index(r, g, K)]) * 16384.0f;
        acc0 = fmaf(amp_dot16_raw(p0, af), s0, acc0);
        if constexpr (kSwiGLU) {
            const uint2 p1 = *reinterpret_cast<const uint2*>(r1_codes + (k >> 1));
            const float s1 = amp_ue4m3(sc1[bk::nvfp4p::scale_index(r, g, K)]) * 16384.0f;
            acc1 = fmaf(amp_dot16_raw(p1, af), s1, acc1);
        }
    }

    const float mult0 = gs0 ? *gs0 : 1.0f;
    const float v0 = amp_warp_sum(acc0) * mult0;
    float res = v0;
    if constexpr (kSwiGLU) {
        const float mult1 = gs1 ? *gs1 : 1.0f;
        const float v1 = amp_warp_sum(acc1) * mult1;
        res = (v0 / (1.0f + expf(-v0))) * v1;
    }
    if (lane == 0) {
        const int64_t gt = (int64_t) t0;
        if (y0) y0[gt * ld_y0 + r] = res;
        if constexpr (kSwiGLU) {
            if (act_out) act_out[gt * rows + r] = amp_f32_to_bf16(res);
        }
    }
}

// ---- T >= 2 Ampere BF16 Tensor Core (m16n8k16) NVFP4-planes x BF16 GEMM ----
// 4 warps (128 threads), 16 output rows/warp (64 rows/block), K step = 64, 8 or 16 tokens/block.
template <int kWarps, int kNTiles, bool kSwiGLU>
__global__ void __launch_bounds__(kWarps * 32) amp_w4a16_mma_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ sc0, const float* __restrict__ gs0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ sc1, const float* __restrict__ gs1,
    int64_t rows, int64_t K,
    const uint16_t* __restrict__ act, int t0, int t_cur,
    float* __restrict__ y0, int64_t ld_y0,
    uint16_t* __restrict__ act_out,
    bool aligned16) {
    constexpr int kStep = 64;
    constexpr int kTN = kNTiles * 8;
    constexpr int kLdAct = kStep + 8;  // 72 uint16_t = 144 B/row (16-byte aligned, bank-conflict-free)
    __shared__ __align__(16) uint16_t s_act[kTN][kLdAct];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    const int64_t row_base = (int64_t) blockIdx.x * (kWarps * 16) + (int64_t) warp * 16;
    const int64_t r0 = row_base + grp;
    const int64_t r1 = row_base + grp + 8;
    const bool ok0 = r0 < rows;
    const bool ok1 = r1 < rows;

    const int64_t half_k = K >> 1;
    const uint8_t* w0_r0 = ok0 ? (w0 + r0 * half_k) : nullptr;
    const uint8_t* w0_r1 = ok1 ? (w0 + r1 * half_k) : nullptr;
    const uint8_t* w1_r0 = (kSwiGLU && ok0) ? (w1 + r0 * half_k) : nullptr;
    const uint8_t* w1_r1 = (kSwiGLU && ok1) ? (w1 + r1 * half_k) : nullptr;

    float d0[kNTiles][4];
    float d1[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            d0[nt][i] = 0.f;
            d1[nt][i] = 0.f;
        }
    }

    const int at = tid >> 3;
    const int ac = tid & 7;

    for (int64_t k0 = 0; k0 < K; k0 += kStep) {
        if (at < kTN) {
            uint16_t* dst = &s_act[at][ac * 8];
            if (at < t_cur) {
                const uint16_t* src = act + (int64_t) (t0 + at) * K + k0 + ac * 8;
                if (aligned16) {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = src[i];
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int64_t g_lane = (k0 >> 4) + t4;
        const int64_t code_off = (k0 >> 1) + ((int64_t) t4 << 3);

        auto run_mat = [&](const uint8_t* wr0, const uint8_t* wr1, const uint8_t* sc, float (&acc)[kNTiles][4]) {
            const uint2 c0 = ok0 ? *reinterpret_cast<const uint2*>(wr0 + code_off) : make_uint2(0, 0);
            const uint2 c1 = ok1 ? *reinterpret_cast<const uint2*>(wr1 + code_off) : make_uint2(0, 0);
            const float s0 = ok0 ? (amp_ue4m3(sc[bk::nvfp4p::scale_index(r0, g_lane, K)]) * 16384.0f) : 0.f;
            const float s1 = ok1 ? (amp_ue4m3(sc[bk::nvfp4p::scale_index(r1, g_lane, K)]) * 16384.0f) : 0.f;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int src = (grp << 2) | s;
                const uint32_t c0x = __shfl_sync(0xffffffffu, c0.x, src);
                const uint32_t c0y = __shfl_sync(0xffffffffu, c0.y, src);
                const uint32_t c1x = __shfl_sync(0xffffffffu, c1.x, src);
                const uint32_t c1y = __shfl_sync(0xffffffffu, c1.y, src);
                const float sc0_s = __shfl_sync(0xffffffffu, s0, src);
                const float sc1_s = __shfl_sync(0xffffffffu, s1, src);
                const uint32_t shift = (uint32_t) t4 * 8u;
                const uint32_t a0 = amp_byte_to_bf16x2((c0x >> shift) & 0xffu, sc0_s);
                const uint32_t a1 = amp_byte_to_bf16x2((c1x >> shift) & 0xffu, sc1_s);
                const uint32_t a2 = amp_byte_to_bf16x2((c0y >> shift) & 0xffu, sc0_s);
                const uint32_t a3 = amp_byte_to_bf16x2((c1y >> shift) & 0xffu, sc1_s);
                const int ks = s * 16 + 2 * t4;
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const uint16_t* bp = &s_act[nt * 8 + grp][ks];
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(bp);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(bp + 8);
                    amp_mma_bf16_m16n8k16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                          a0, a1, a2, a3, b0, b1);
                }
            }
        };

        run_mat(w0_r0, w0_r1, sc0, d0);
        if constexpr (kSwiGLU) {
            run_mat(w1_r0, w1_r1, sc1, d1);
        }
        __syncthreads();
    }

    const float mult0 = gs0 ? *gs0 : 1.0f;
    const float mult1 = (kSwiGLU && gs1) ? *gs1 : 1.0f;
    auto write_elem = [&](bool rok, int64_t r, int t_local, float a0, float a1) {
        if (!rok || t_local >= t_cur) return;
        const float v0 = a0 * mult0;
        float res = v0;
        if constexpr (kSwiGLU) {
            const float v1 = a1 * mult1;
            res = (v0 / (1.0f + expf(-v0))) * v1;
        }
        const int64_t gt = (int64_t) (t0 + t_local);
        if (y0) y0[gt * ld_y0 + r] = res;
        if constexpr (kSwiGLU) {
            if (act_out) act_out[gt * rows + r] = amp_f32_to_bf16(res);
        }
    };

#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        const int ta = nt * 8 + 2 * t4;
        const int tb = ta + 1;
        write_elem(ok0, r0, ta, d0[nt][0], d1[nt][0]);
        write_elem(ok0, r0, tb, d0[nt][1], d1[nt][1]);
        write_elem(ok1, r1, ta, d0[nt][2], d1[nt][2]);
        write_elem(ok1, r1, tb, d0[nt][3], d1[nt][3]);
    }
}

template <bool kSwiGLU>
void dispatch_w4a16_tn(const wg::Call& c, const uint16_t* act, int T, cudaStream_t st) {
    constexpr int kWarps = 4;
    const int64_t rows = c.m[0].rows;
    const int64_t K = c.K;
    const uint8_t* w0 = c.m[0].w;
    const uint8_t* sc0 = c.m[0].scales ? c.m[0].scales : (w0 + bk::nvfp4p::scale_offset(rows, K));
    const float* gs0 = c.m[0].scale;
    const uint8_t* w1 = kSwiGLU ? c.m[1].w : nullptr;
    const uint8_t* sc1 = kSwiGLU ? (c.m[1].scales ? c.m[1].scales : (w1 + bk::nvfp4p::scale_offset(rows, K))) : nullptr;
    const float* gs1 = kSwiGLU ? c.m[1].scale : nullptr;
    float* y0 = c.m[0].y;
    const int64_t ld_y0 = c.m[0].ld_y;
    uint16_t* act_out = static_cast<uint16_t*>(c.act_out);
    const bool aligned16 = (reinterpret_cast<uintptr_t>(act) & 15u) == 0;

    const dim3 grid_t1((unsigned) ((rows + kWarps - 1) / kWarps));
    const dim3 grid_mma((unsigned) ((rows + kWarps * 16 - 1) / (kWarps * 16)));
    const dim3 block(kWarps * 32);
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int t_cur = std::min(16, T - t0);
        if (t_cur == 1) {
            amp_w4a16_gemv_t1_kernel<kWarps, kSwiGLU><<<grid_t1, block, 0, st>>>(
                w0, sc0, gs0, w1, sc1, gs1, rows, K, act, t0, y0, ld_y0, act_out, aligned16);
        } else if (t_cur <= 8) {
            amp_w4a16_mma_kernel<kWarps, 1, kSwiGLU><<<grid_mma, block, 0, st>>>(
                w0, sc0, gs0, w1, sc1, gs1, rows, K, act, t0, t_cur, y0, ld_y0, act_out, aligned16);
        } else {
            amp_w4a16_mma_kernel<kWarps, 2, kSwiGLU><<<grid_mma, block, 0, st>>>(
                w0, sc0, gs0, w1, sc1, gs1, rows, K, act, t0, t_cur, y0, ld_y0, act_out, aligned16);
        }
    }
}

// ---- Prefill helper kernels ----
__global__ void amp_nvfp4_to_bf16_slice_kernel(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ scales,
    int64_t total_k,
    int64_t row0, int64_t n_rows,
    int64_t k0, int64_t n_k,
    uint16_t* __restrict__ out) {
    const int64_t pairs = n_k >> 1;
    const int64_t total = n_rows * pairs;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t rr = idx / pairs;
    const int64_t cp = idx - rr * pairs;
    const int64_t r = row0 + rr;
    const int64_t k = k0 + (cp << 1);
    const uint8_t byte = codes[r * (total_k >> 1) + (k >> 1)];
    const float s = amp_ue4m3(scales[bk::nvfp4p::scale_index(r, k >> 4, total_k)]);
    const int64_t o = rr * n_k + (cp << 1);
    out[o] = amp_f32_to_bf16(amp_e2m1(byte & 0x0fu) * s);
    out[o + 1] = amp_f32_to_bf16(amp_e2m1(byte >> 4) * s);
}

__global__ void amp_rms_norm_bf16_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float eps, int width, uint16_t* __restrict__ out) {
    constexpr int kThreads = 256;
    __shared__ float part[kThreads / 32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const float* xr = x + (int64_t) r * width;
    uint16_t* orow = out + (int64_t) r * width;

    float ss = 0.f;
    for (int i = tid; i < width; i += kThreads) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }
    ss = amp_warp_sum(ss);
    if (lane == 0) part[warp] = ss;
    __syncthreads();
    float tot = 0.f;
    if (warp == 0) {
        tot = (lane < kThreads / 32) ? part[lane] : 0.f;
        tot = amp_warp_sum(tot);
        if (lane == 0) part[0] = rsqrtf(tot / (float) width + eps);
    }
    __syncthreads();
    const float inv = part[0];
    for (int i = tid; i < width; i += kThreads) {
        orow[i] = amp_f32_to_bf16(xr[i] * inv * w[i]);
    }
}

__global__ void amp_f32_to_bf16_kernel(const float* __restrict__ in, int64_t n, uint16_t* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = amp_f32_to_bf16(in[i]);
}

__global__ void amp_swiglu_to_bf16_kernel(
    const float* __restrict__ gate, const float* __restrict__ up, int64_t n, uint16_t* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gv = gate[i];
        out[i] = amp_f32_to_bf16((gv / (1.0f + expf(-gv))) * up[i]);
    }
}

// ---- Non-TMA Ampere FlashAttention-2 prompt kernel (m16n8k16 FP16 Tensor Cores) ----
template <int kKF>
__device__ __forceinline__ void amp_load_kv16(
    const uint8_t* base, int64_t cs, int64_t cell, int n_kv, int hkv, int g, __half* dst) {
    const uint8_t* cell_ptr = base + cell * cs;
    if constexpr (kKF == (int) KvType::F16) {
        const uint4* src = reinterpret_cast<const uint4*>(cell_ptr + (int64_t) hkv * (kHd * 2) + g * 32);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        d4[0] = src[0];
        d4[1] = src[1];
    } else if constexpr (kKF == (int) KvType::F8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(cell_ptr + (int64_t) hkv * kHd + g * 16);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        __half2 out[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[2 * i] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[i] & 0xffffu), __NV_E4M3));
            out[2 * i + 1] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[i] >> 16), __NV_E4M3));
        }
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* o4 = reinterpret_cast<const uint4*>(out);
        d4[0] = o4[0];
        d4[1] = o4[1];
    } else if constexpr (kKF == (int) KvType::I8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(cell_ptr + (int64_t) hkv * kHd + g * 16);
        const int64_t scale_off = (int64_t) n_kv * kHd + (int64_t) hkv * (kHd / kKvGroup) * 2 + (g >> 2) * 2;
        const float sc = __half2float(*reinterpret_cast<const __half*>(cell_ptr + scale_off));
        const int8_t* bytes = reinterpret_cast<const int8_t*>(&raw);
        __half2 out[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = __floats2half2_rn((float) bytes[2 * i] * sc, (float) bytes[2 * i + 1] * sc);
        }
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* o4 = reinterpret_cast<const uint4*>(out);
        d4[0] = o4[0];
        d4[1] = o4[1];
    } else {  // KvType::N4
        const uint2 codes = *reinterpret_cast<const uint2*>(cell_ptr + (int64_t) hkv * (kHd / 2) + g * 8);
        const uint8_t sb = cell_ptr[(int64_t) n_kv * (kHd / 2) + (int64_t) hkv * (kHd / kKvGroup4) + g];
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        d4[0] = kv4_decode8(codes.x, sb);
        d4[1] = kv4_decode8(codes.y, sb);
    }
}

template <int kKF>
__global__ void __launch_bounds__(128) amp_attn_prompt_kernel(
    const float* __restrict__ q,
    int64_t pos0,
    const float* __restrict__ gate, int64_t ld_gate,
    int n_head, int n_kv, int window,
    const uint8_t* __restrict__ k_base, const uint8_t* __restrict__ v_base,
    int64_t cap, int64_t cs, int64_t vcs,
    float* __restrict__ out,
    int rows, int rpw) {
    constexpr int kWarps = 4;
    constexpr int kTileK = 32;
    constexpr int kLd = kHd + 8;  // 136 halves (272 B, 16-byte aligned rows)

    __shared__ __align__(16) __half sK[kTileK][kLd];
    __shared__ __align__(16) __half sV[kTileK][kLd];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;  // 0..7
    const int t4 = lane & 3;    // 0..3

    const int G = n_head / n_kv;
    const int hkv = blockIdx.x % n_kv;
    const int tb = blockIdx.x / n_kv;
    const int rpb = kWarps * rpw;
    const int r_blk = tb * rpb;
    if (r_blk >= rows) return;

    const int r_warp = r_blk + warp * rpw;
    const int m0 = grp;
    const int m1 = grp + 8;
    const int r0_local = m0 / G;
    const int r1_local = m1 / G;
    const int h0_local = m0 - r0_local * G;
    const int h1_local = m1 - r1_local * G;
    const int q_tok0 = r_warp + r0_local;
    const int q_tok1 = r_warp + r1_local;
    const bool row_ok0 = (r0_local < rpw) && (q_tok0 < rows) && (h0_local < G);
    const bool row_ok1 = (r1_local < rpw) && (q_tok1 < rows) && (h1_local < G);
    const int hq0 = hkv * G + h0_local;
    const int hq1 = hkv * G + h1_local;
    const int64_t p0 = pos0 + q_tok0;
    const int64_t p1 = pos0 + q_tok1;
    const int64_t kmin0 = (window > 0 && p0 + 1 > window) ? (p0 - window + 1) : 0;
    const int64_t kmin1 = (window > 0 && p1 + 1 > window) ? (p1 - window + 1) : 0;

    // Load Q fragments into registers [8 k-steps][4 uint32_t], converted to FP16.
    uint32_t q_reg[8][4];
    const int64_t q_stride_tok = (int64_t) n_head * kHd;
#pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const int d0 = kd * 16 + 2 * t4;
        const int d1 = d0 + 8;
        if (row_ok0) {
            const float* qp0 = q + (int64_t) q_tok0 * q_stride_tok + (int64_t) hq0 * kHd;
            q_reg[kd][0] = amp_h2u(__floats2half2_rn(qp0[d0], qp0[d0 + 1]));
            q_reg[kd][2] = amp_h2u(__floats2half2_rn(qp0[d1], qp0[d1 + 1]));
        } else {
            q_reg[kd][0] = 0;
            q_reg[kd][2] = 0;
        }
        if (row_ok1) {
            const float* qp1 = q + (int64_t) q_tok1 * q_stride_tok + (int64_t) hq1 * kHd;
            q_reg[kd][1] = amp_h2u(__floats2half2_rn(qp1[d0], qp1[d0 + 1]));
            q_reg[kd][3] = amp_h2u(__floats2half2_rn(qp1[d1], qp1[d1 + 1]));
        } else {
            q_reg[kd][1] = 0;
            q_reg[kd][3] = 0;
        }
    }

    float o_reg[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_reg[nt][0] = 0.f;
        o_reg[nt][1] = 0.f;
        o_reg[nt][2] = 0.f;
        o_reg[nt][3] = 0.f;
    }
    float m_acc0 = -INFINITY, m_acc1 = -INFINITY;
    float l_acc0 = 0.f, l_acc1 = 0.f;

    const int64_t blk_first_pos = pos0 + r_blk;
    const int64_t blk_end_req = (int64_t) r_blk + rpb - 1;
    const int64_t blk_last_tok = ((int64_t) (rows - 1) < blk_end_req) ? (int64_t) (rows - 1) : blk_end_req;
    const int64_t blk_last_pos = pos0 + blk_last_tok;
    const int64_t blk_kmin = (window > 0 && blk_first_pos + 1 > window) ? (blk_first_pos - window + 1) : 0;
    const int64_t blk_kend = blk_last_pos + 1;
    const int64_t tile_start = (blk_kmin / kTileK) * kTileK;

    for (int64_t k_tile = tile_start; k_tile < blk_kend; k_tile += kTileK) {
        // Cooperatively decode 32 key/value rows into shared memory (8 threads/row x 16 rows x 2 passes).
        const int g = tid & 7;
        const int r_lo = tid >> 3;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int kr = r_lo + pass * 16;
            const int64_t kpos = k_tile + kr;
            __half* kd = &sK[kr][g * 16];
            __half* vd = &sV[kr][g * 16];
            if (kpos >= blk_kmin && kpos < blk_kend) {
                const int64_t cell = kpos % cap;
                amp_load_kv16<kKF>(k_base, cs, cell, n_kv, hkv, g, kd);
                amp_load_kv16<kKF>(v_base, vcs, cell, n_kv, hkv, g, vd);
            } else {
                const uint4 z{0, 0, 0, 0};
                uint4* k4 = reinterpret_cast<uint4*>(kd);
                uint4* v4 = reinterpret_cast<uint4*>(vd);
                k4[0] = z;
                k4[1] = z;
                v4[0] = z;
                v4[1] = z;
            }
        }
        __syncthreads();

        // Q @ K^T -> s[4][4] covering 32 keys (4 tiles of 8).
        float s[4][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            s[kt][0] = 0.f;
            s[kt][1] = 0.f;
            s[kt][2] = 0.f;
            s[kt][3] = 0.f;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kr = kt * 8 + grp;
            const __half* krow = &sK[kr][0];
#pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const int d0 = kd * 16 + 2 * t4;
                const uint32_t b0 = amp_h2u(*reinterpret_cast<const __half2*>(krow + d0));
                const uint32_t b1 = amp_h2u(*reinterpret_cast<const __half2*>(krow + d0 + 8));
                amp_mma_m16n8k16(s[kt][0], s[kt][1], s[kt][2], s[kt][3],
                                 q_reg[kd][0], q_reg[kd][1], q_reg[kd][2], q_reg[kd][3], b0, b1);
            }
        }

        // Masking + online softmax (4 lanes hold a row's 8 columns per kt -> xor 1, xor 2).
        float m_t0 = -INFINITY, m_t1 = -INFINITY;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int64_t kp0 = k_tile + kt * 8 + 2 * t4;
            const int64_t kp1 = kp0 + 1;
            const bool v00 = row_ok0 && kp0 >= kmin0 && kp0 <= p0;
            const bool v01 = row_ok0 && kp1 >= kmin0 && kp1 <= p0;
            const bool v10 = row_ok1 && kp0 >= kmin1 && kp0 <= p1;
            const bool v11 = row_ok1 && kp1 >= kmin1 && kp1 <= p1;
            if (!v00) s[kt][0] = -INFINITY;
            if (!v01) s[kt][1] = -INFINITY;
            if (!v10) s[kt][2] = -INFINITY;
            if (!v11) s[kt][3] = -INFINITY;
            m_t0 = fmaxf(m_t0, fmaxf(s[kt][0], s[kt][1]));
            m_t1 = fmaxf(m_t1, fmaxf(s[kt][2], s[kt][3]));
        }
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 1));
        m_t0 = fmaxf(m_t0, __shfl_xor_sync(0xffffffffu, m_t0, 2));
        m_t1 = fmaxf(m_t1, __shfl_xor_sync(0xffffffffu, m_t1, 1));
        m_t1 = fmaxf(m_t1, __shfl_xor_sync(0xffffffffu, m_t1, 2));

        const float m_new0 = fmaxf(m_acc0, m_t0);
        const float m_new1 = fmaxf(m_acc1, m_t1);
        const float alpha0 = (m_acc0 == -INFINITY) ? 0.f : expf(m_acc0 - m_new0);
        const float alpha1 = (m_acc1 == -INFINITY) ? 0.f : expf(m_acc1 - m_new1);
        l_acc0 *= alpha0;
        l_acc1 *= alpha1;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_reg[nt][0] *= alpha0;
            o_reg[nt][1] *= alpha0;
            o_reg[nt][2] *= alpha1;
            o_reg[nt][3] *= alpha1;
        }

        float p_val[4][4];
        float l_t0 = 0.f, l_t1 = 0.f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            p_val[kt][0] = (s[kt][0] == -INFINITY || m_new0 == -INFINITY) ? 0.f : expf(s[kt][0] - m_new0);
            p_val[kt][1] = (s[kt][1] == -INFINITY || m_new0 == -INFINITY) ? 0.f : expf(s[kt][1] - m_new0);
            p_val[kt][2] = (s[kt][2] == -INFINITY || m_new1 == -INFINITY) ? 0.f : expf(s[kt][2] - m_new1);
            p_val[kt][3] = (s[kt][3] == -INFINITY || m_new1 == -INFINITY) ? 0.f : expf(s[kt][3] - m_new1);
            l_t0 += p_val[kt][0] + p_val[kt][1];
            l_t1 += p_val[kt][2] + p_val[kt][3];
        }
        l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 1);
        l_t0 += __shfl_xor_sync(0xffffffffu, l_t0, 2);
        l_t1 += __shfl_xor_sync(0xffffffffu, l_t1, 1);
        l_t1 += __shfl_xor_sync(0xffffffffu, l_t1, 2);
        l_acc0 += l_t0;
        l_acc1 += l_t1;
        m_acc0 = m_new0;
        m_acc1 = m_new1;

        // P @ V (two k=16 steps matching m16n8k16 A-fragment layout directly with zero shuffle).
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int ka = step * 2;
            const int kb = ka + 1;
            const uint32_t pa0 = amp_h2u(__floats2half2_rn(p_val[ka][0], p_val[ka][1]));
            const uint32_t pa1 = amp_h2u(__floats2half2_rn(p_val[ka][2], p_val[ka][3]));
            const uint32_t pa2 = amp_h2u(__floats2half2_rn(p_val[kb][0], p_val[kb][1]));
            const uint32_t pa3 = amp_h2u(__floats2half2_rn(p_val[kb][2], p_val[kb][3]));
            const int vk0 = step * 16 + 2 * t4;
            const int vk1 = vk0 + 8;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int dm = nt * 8 + grp;
                const uint32_t vb0 = amp_h2u(__halves2half2(sV[vk0][dm], sV[vk0 + 1][dm]));
                const uint32_t vb1 = amp_h2u(__halves2half2(sV[vk1][dm], sV[vk1 + 1][dm]));
                amp_mma_m16n8k16(o_reg[nt][0], o_reg[nt][1], o_reg[nt][2], o_reg[nt][3],
                                 pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    const float inv0 = l_acc0 > 0.f ? (1.0f / l_acc0) : 0.f;
    const float inv1 = l_acc1 > 0.f ? (1.0f / l_acc1) : 0.f;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d0 = nt * 8 + 2 * t4;
        const int d1 = d0 + 1;
        if (row_ok0) {
            const float* gp0 = gate + (int64_t) q_tok0 * ld_gate + (int64_t) hq0 * kHd;
            float* op0 = out + (int64_t) q_tok0 * q_stride_tok + (int64_t) hq0 * kHd;
            const float g0 = gp0[d0];
            const float g1 = gp0[d1];
            op0[d0] = (o_reg[nt][0] * inv0) / (1.0f + expf(-g0));
            op0[d1] = (o_reg[nt][1] * inv0) / (1.0f + expf(-g1));
        }
        if (row_ok1) {
            const float* gp1 = gate + (int64_t) q_tok1 * ld_gate + (int64_t) hq1 * kHd;
            float* op1 = out + (int64_t) q_tok1 * q_stride_tok + (int64_t) hq1 * kHd;
            const float g0 = gp1[d0];
            const float g1 = gp1[d1];
            op1[d0] = (o_reg[nt][2] * inv1) / (1.0f + expf(-g0));
            op1[d1] = (o_reg[nt][3] * inv1) / (1.0f + expf(-g1));
        }
    }
}

}  // namespace

bool amp_is_ampere_device(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<int> cache[64]{};
    const int v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0) return v > 0;
    int major = 0;
    const cudaError_t e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    const int res = (major > 0 && major < 12) ? 1 : -1;
    cache[dev].store(res, std::memory_order_relaxed);
    return res > 0;
}

bool amp_current_device_is_ampere() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return amp_is_ampere_device(dev);
}

void amp_w4a16_gemm(const wg::Call& c, const void* act_bf16, int T, void* stream) {
    if (T <= 0) return;
    if (c.fmt != wg::Format::Nvfp4) {
        throw std::invalid_argument("museglimmer ampere_split: only NVFP4 planes are supported");
    }
    if (c.K <= 0 || c.K % 64 != 0) {
        throw std::invalid_argument("museglimmer ampere_split: K must be a positive multiple of 64");
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const uint16_t* act = static_cast<const uint16_t*>(act_bf16);
    if (c.n == 1 && c.epi == wg::Epilogue::Store) {
        dispatch_w4a16_tn<false>(c, act, T, st);
    } else if (c.n == 2 && c.epi == wg::Epilogue::SwiGLU) {
        dispatch_w4a16_tn<true>(c, act, T, st);
    } else {
        throw std::invalid_argument("museglimmer ampere_split: unsupported wgemm call shape");
    }
    check_cuda_error("museglimmer amp_w4a16_gemm");
}

void amp_nvfp4_to_bf16_slice(const uint8_t* planes, int64_t total_rows, int64_t total_k,
                             int64_t row0, int64_t n_rows, int64_t k0, int64_t n_k,
                             uint16_t* out_bf16, void* stream) {
    if (n_rows <= 0 || n_k <= 0) return;
    if ((total_k & 63) != 0 || (k0 & 1) != 0 || (n_k & 1) != 0) {
        throw std::invalid_argument("museglimmer amp_nvfp4_to_bf16_slice: invalid alignment");
    }
    const uint8_t* scales = planes + bk::nvfp4p::scale_offset(total_rows, total_k);
    const int64_t total_pairs = n_rows * (n_k >> 1);
    constexpr int kThreads = 256;
    const dim3 grid((unsigned) ((total_pairs + kThreads - 1) / kThreads));
    amp_nvfp4_to_bf16_slice_kernel<<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        planes, scales, total_k, row0, n_rows, k0, n_k, out_bf16);
    check_cuda_error("museglimmer amp_nvfp4_to_bf16_slice");
}

void amp_rms_norm_bf16(const float* x, const float* w, float eps, int rows, int width,
                       uint16_t* out_bf16, void* stream) {
    if (rows <= 0) return;
    amp_rms_norm_bf16_kernel<<<(unsigned) rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, w, eps, width, out_bf16);
    check_cuda_error("museglimmer amp_rms_norm_bf16");
}

void amp_f32_to_bf16(const float* in, int64_t n, uint16_t* out_bf16, void* stream) {
    if (n <= 0) return;
    constexpr int kThreads = 256;
    amp_f32_to_bf16_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0,
                             static_cast<cudaStream_t>(stream)>>>(in, n, out_bf16);
    check_cuda_error("museglimmer amp_f32_to_bf16");
}

void amp_swiglu_to_bf16(const float* gate, const float* up, int64_t n, uint16_t* out_bf16, void* stream) {
    if (n <= 0) return;
    constexpr int kThreads = 256;
    amp_swiglu_to_bf16_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0,
                                static_cast<cudaStream_t>(stream)>>>(gate, up, n, out_bf16);
    check_cuda_error("museglimmer amp_swiglu_to_bf16");
}

void amp_attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    if (p.sh.hd != kHd || G < 1 || p.sh.n_head % p.sh.n_kv != 0 || G > kMaxGroup) {
        throw std::invalid_argument("museglimmer amp_attn_prompt: unsupported attention shape");
    }
    const int rpw = (16 % G == 0) ? (16 / G) : 1;
    const int rpb = 4 * rpw;
    const int64_t cb = kv_cell_bytes(p.kv_type, p.sh.n_kv, kHd);
    const int64_t cs = p.kv.cs ? p.kv.cs : cb;
    const int64_t vcs = p.kv.vcs ? p.kv.vcs : cb;
    const uint8_t* kb = static_cast<const uint8_t*>(p.kv.k);
    const uint8_t* vb = static_cast<const uint8_t*>(p.kv.v);
    const int n_tok_blocks = (rows + rpb - 1) / rpb;
    const dim3 grid((unsigned) (n_tok_blocks * p.sh.n_kv));
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (p.kv_type == KvType::F16) {
        amp_attn_prompt_kernel<(int) KvType::F16><<<grid, 128, 0, st>>>(
            p.q, p.pos0, p.gate, p.ld_gate, p.sh.n_head, p.sh.n_kv, p.sh.window,
            kb, vb, p.kv.cap, cs, vcs, p.out, rows, rpw);
    } else if (p.kv_type == KvType::I8) {
        amp_attn_prompt_kernel<(int) KvType::I8><<<grid, 128, 0, st>>>(
            p.q, p.pos0, p.gate, p.ld_gate, p.sh.n_head, p.sh.n_kv, p.sh.window,
            kb, vb, p.kv.cap, cs, vcs, p.out, rows, rpw);
    } else if (p.kv_type == KvType::N4) {
        amp_attn_prompt_kernel<(int) KvType::N4><<<grid, 128, 0, st>>>(
            p.q, p.pos0, p.gate, p.ld_gate, p.sh.n_head, p.sh.n_kv, p.sh.window,
            kb, vb, p.kv.cap, cs, vcs, p.out, rows, rpw);
    } else {
        amp_attn_prompt_kernel<(int) KvType::F8><<<grid, 128, 0, st>>>(
            p.q, p.pos0, p.gate, p.ld_gate, p.sh.n_head, p.sh.n_kv, p.sh.window,
            kb, vb, p.kv.cap, cs, vcs, p.out, rows, rpw);
    }
    check_cuda_error("museglimmer amp_attn_prompt");
}

}  // namespace basalt::models::museglimmer
"""


@dataclass
class EditSpec:
    rel_path: str
    desc: str
    transform: object  # Callable[[str], str]


def _replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"{label}: expected 1 occurrence of anchor, found {count}:\n{old}")
    return text.replace(old, new, 1)


def _patch_cmake_lists(text: str) -> str:
    if "BASALT_SPLIT_ARCHS" in text:
        return text
    archs_line = (
        'set(BASALT_SPLIT_ARCHS "80;86;89" CACHE STRING '
        '"Semicolon-separated secondary CUDA architectures (>=80: 80, 86, 89, 90) compiled when SPLIT_AMPERE=ON")  # '
        + MARKER
    )
    if "option(SPLIT_AMPERE " in text:
        m = re.search(r"^(option\(SPLIT_AMPERE [^\n]*)$", text, re.MULTILINE)
        if not m:
            raise ValueError("CMakeLists.txt: could not locate option(SPLIT_AMPERE ...) to upgrade")
        return text[: m.end(1)] + "\n" + archs_line + text[m.end(1) :]
    old = 'option(PEER_AMPERE "Compile peer kernels for sm_86 and sm_80 (Ampere) in addition to sm_120" OFF)'
    new = (
        old
        + '\noption(SPLIT_AMPERE "Compile Muse Glimmer split kernels for Ampere/Ada/Hopper (sm_80/86/89/90) secondary cards in addition to sm_120" OFF)  # '
        + MARKER
        + "\n"
        + archs_line
    )
    return _replace_once(text, old, new, "CMakeLists.txt")


def _patch_core_libs_cmake(text: str) -> str:
    if "BASALT_SPLIT_SM_" in text:
        return text
    block = (
        f"# {MARKER}: secondary-card CC >= 8.0 (Ampere sm_80/86, Ada sm_89, Hopper sm_90) support for Muse Glimmer split.\n"
        'set(BASALT_SPLIT_ARCH_FLAGS "")\n'
        "if(SPLIT_AMPERE)\n"
        "  add_compile_definitions(BASALT_SPLIT_AMPERE=1)\n"
        '  set(_basalt_split_archs "${BASALT_SPLIT_ARCHS}")\n'
        "  if(NOT _basalt_split_archs)\n"
        '    set(_basalt_split_archs "80;86;89")\n'
        "  endif()\n"
        "  foreach(_basalt_arch IN LISTS _basalt_split_archs)\n"
        '    if(_basalt_arch MATCHES "^(80|86|89|90)$")\n'
        '      add_compile_definitions("BASALT_SPLIT_SM_${_basalt_arch}=1")\n'
        '      set(_basalt_gencode "--generate-code=arch=compute_${_basalt_arch},code=sm_${_basalt_arch}")\n'
        '      list(APPEND BASALT_SPLIT_ARCH_FLAGS "${_basalt_gencode}")\n'
        '      list(APPEND BASALT_PEER_ARCH_FLAGS "${_basalt_gencode}")\n'
        "    else()\n"
        '      message(FATAL_ERROR "BASALT_SPLIT_ARCHS entry \'${_basalt_arch}\' is unsupported (allowed: 80, 86, 89, 90; BF16 MMA requires CC >= 8.0)")\n'
        "    endif()\n"
        "  endforeach()\n"
        "  if(BASALT_SPLIT_ARCH_FLAGS)\n"
        "    list(REMOVE_DUPLICATES BASALT_SPLIT_ARCH_FLAGS)\n"
        "  endif()\n"
        "  if(BASALT_PEER_ARCH_FLAGS)\n"
        "    list(REMOVE_DUPLICATES BASALT_PEER_ARCH_FLAGS)\n"
        "  endif()\n"
        "endif()"
    )
    if "BASALT_SPLIT_ARCH_FLAGS" in text:
        m = re.search(
            r"# [^\n]*secondary-card Ampere sm_86 support[^\n]*\n"
            r'set\(BASALT_SPLIT_ARCH_FLAGS ""\)\n'
            r"if\(SPLIT_AMPERE\)\n.*?endif\(\)\nendif\(\)",
            text,
            re.DOTALL,
        )
        if not m:
            raise ValueError("cmake/core_libs.cmake: could not upgrade legacy BASALT_SPLIT_ARCH_FLAGS block")
        return text[: m.start()] + block + text[m.end() :]
    old = (
        "if(PEER_AMPERE)\n"
        "  add_compile_definitions(BASALT_PEER_AMPERE=1)\n"
        '  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")\n'
        '  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_80,code=sm_80")\n'
        "endif()"
    )
    return _replace_once(text, old, old + "\n" + block, "cmake/core_libs.cmake")


def _patch_cuda_cc_hpp(text: str) -> str:
    if "BASALT_SPLIT_SM_89" in text:
        return text
    new_fn = (
        f"/// Whether this build carries Muse Glimmer split cubins for major.minor ({MARKER}).\n"
        "inline constexpr bool cuda_cc_split_compiled(int major, int minor) {\n"
        "    if (cuda_cc_is_ours(major, minor)) return true;\n"
        "#if defined(BASALT_SPLIT_AMPERE)\n"
        "#  if defined(BASALT_SPLIT_SM_80)\n"
        "    if (major == 8 && minor == 0) return true;\n"
        "#  endif\n"
        "#  if defined(BASALT_SPLIT_SM_86)\n"
        "    if (major == 8 && minor == 6) return true;\n"
        "#  endif\n"
        "#  if defined(BASALT_SPLIT_SM_89)\n"
        "    if (major == 8 && minor == 9) return true;\n"
        "#  endif\n"
        "#  if defined(BASALT_SPLIT_SM_90)\n"
        "    if (major == 9 && minor == 0) return true;\n"
        "#  endif\n"
        "#  if !defined(BASALT_SPLIT_SM_80) && !defined(BASALT_SPLIT_SM_86) && !defined(BASALT_SPLIT_SM_89) && !defined(BASALT_SPLIT_SM_90)\n"
        "    if (major == 8 && minor == 6) return true;\n"
        "#  endif\n"
        "#endif\n"
        "    return false;\n"
        "}"
    )
    if "cuda_cc_split_compiled(" in text:
        m = re.search(
            r"/// Whether this build carries Muse Glimmer split cubins for major\.minor[^\n]*\n"
            r"inline constexpr bool cuda_cc_split_compiled\(int major, int minor\) \{.*?\n\}",
            text,
            re.DOTALL,
        )
        if not m:
            raise ValueError("include/basalt/core/cuda_cc.hpp: could not upgrade legacy cuda_cc_split_compiled")
        return text[: m.start()] + new_fn + text[m.end() :]
    old = (
        "    return false;\n"
        "}\n"
        "\n"
        '/// "sm_120" / "sm_121", for messages.'
    )
    new = (
        "    return false;\n"
        "}\n"
        "\n"
        + new_fn
        + "\n"
        + "\n"
        + '/// "sm_120" / "sm_121", for messages.'
    )
    return _replace_once(text, old, new, "include/basalt/core/cuda_cc.hpp")


def _patch_gpu_select_hpp(text: str) -> str:
    if "bool split_ampere" in text:
        return text
    m = re.search(r"(^[ \t]*bool\s+split_main_first\s*=\s*false\s*;[^\n]*$)", text, re.MULTILINE)
    if not m:
        raise ValueError("include/basalt/program/gpu_select.hpp: could not locate bool split_main_first = false;")
    insert = (
        m.group(1)
        + f"\n    bool split_ampere = false;      ///< split accepts CC >= 8.0 secondary cards (sm_80/86/89/90) in -DSPLIT_AMPERE=ON builds ({MARKER})"
    )
    return text[: m.start(1)] + insert + text[m.end(1) :]


def _patch_gpu_select_cpp(text: str) -> str:
    if "BASALT_SPLIT_ARCHS" in text:
        return text
    new_msg = (
        '                              (((g.cc_major == 8 && (g.cc_minor == 0 || g.cc_minor == 6 || g.cc_minor == 9)) || (g.cc_major == 9 && g.cc_minor == 0))\n'
        '                               ? " (" + arch_name(g) + " secondary split needs -DSPLIT_AMPERE=ON with -DBASALT_SPLIT_ARCHS including " + std::to_string(g.cc_major * 10 + g.cc_minor) + ")"\n'
        '                               : std::string()));'
    )
    if "gpu_split_supported(" in text:
        legacy_msg = (
            '                              (g.cc_major == 8 && g.cc_minor == 6 ? " (sm_86 secondary split needs -DSPLIT_AMPERE=ON)" : std::string()));'
        )
        return _replace_once(text, legacy_msg, new_msg, "src/program/gpu_select.cpp (upgrade refusal)")
    old_fn = (
        "bool gpu_peer_supported(const GpuCard& c) {\n"
        "    return c.cc_major == 0 || core::cuda_cc_peer_compiled(c.cc_major, c.cc_minor);\n"
        "}"
    )
    new_fn = (
        old_fn
        + f"\n// {MARKER}: secondary split cards may be sm_80/86/89/90 when built with -DSPLIT_AMPERE=ON.\n"
        + "bool gpu_split_supported(const GpuCard& c) {\n"
        + "    return c.cc_major == 0 || core::cuda_cc_split_compiled(c.cc_major, c.cc_minor);\n"
        + "}"
    )
    text = _replace_once(text, old_fn, new_fn, "src/program/gpu_select.cpp (helper)")

    old_guard = (
        "        } else if (!gpu_main_supported(g)) {\n"
        '            return refuse("gpu-mode " + mode_text + ": " + who + " is " + arch_name(g) + "; split and tensor run on " + core::cuda_cc_name() + " cards" +\n'
        '                          (!flag.empty() ? " (peer takes " + arch_name(g) + " in a " + flag + " build)" : std::string()));\n'
        "        }"
    )
    new_guard = (
        "        } else if (mode == GpuMode::Split) {\n"
        "            if (!gpu_split_supported(g))\n"
        '                return refuse("gpu-mode split: " + who + " is " + arch_name(g) + "; split runs on " + core::cuda_cc_name() + " cards" +\n'
        + new_msg
        + "\n"
        "        } else if (!gpu_main_supported(g)) {\n"
        '            return refuse("gpu-mode " + mode_text + ": " + who + " is " + arch_name(g) + "; split and tensor run on " + core::cuda_cc_name() + " cards" +\n'
        '                          (!flag.empty() ? " (peer takes " + arch_name(g) + " in a " + flag + " build)" : std::string()));\n'
        "        }"
    )
    text = _replace_once(text, old_guard, new_guard, "src/program/gpu_select.cpp (choose_gpus)")

    old_mode_end = (
        '            return "gpu-mode peer: " + gpu_label(visible, k) + " is " + arch_name(visible[(size_t) k]) + "; " + model + " runs peer on " + core::cuda_cc_name() + " cards";\n'
        "    }\n"
        "    return {};"
    )
    new_mode_end = (
        '            return "gpu-mode peer: " + gpu_label(visible, k) + " is " + arch_name(visible[(size_t) k]) + "; " + model + " runs peer on " + core::cuda_cc_name() + " cards";\n'
        "    }\n"
        f"    // {MARKER}: only models declaring split_ampere accept non-main-arch secondary split cards.\n"
        "    for (size_t i = 1; c.mode == GpuMode::Split && !m.split_ampere && i < c.cards.size(); ++i) {\n"
        "        const int k = c.cards[i];\n"
        "        if (k >= 0 && (size_t) k < visible.size() && visible[(size_t) k].cc_major != 0 &&\n"
        "            !core::cuda_cc_is_ours(visible[(size_t) k].cc_major, visible[(size_t) k].cc_minor))\n"
        '            return "gpu-mode split: " + gpu_label(visible, k) + " is " + arch_name(visible[(size_t) k]) + "; " + model + " runs split on " + core::cuda_cc_name() + " cards";\n'
        "    }\n"
        "    return {};"
    )
    return _replace_once(text, old_mode_end, new_mode_end, "src/program/gpu_select.cpp (check_gpu_modes)")


def _patch_adapter_cpp(text: str) -> str:
    if "BASALT_SPLIT_AMPERE" in text:
        return text
    old = "    program::GpuModes gpu_modes() const override { return {0, kSplitCards, 0, false, true}; }"
    new = (
        "    program::GpuModes gpu_modes() const override {\n"
        f"#if defined(BASALT_SPLIT_AMPERE)  // {MARKER}\n"
        "        return {0, kSplitCards, 0, false, true, true};\n"
        "#else\n"
        "        return {0, kSplitCards, 0, false, true};\n"
        "#endif\n"
        "    }"
    )
    return _replace_once(text, old, new, "src/models/museglimmer/adapter.cpp")


def _patch_museglimmer_cmake(text: str) -> str:
    if "_mg_split_flags" in text:
        return text
    new_props = (
        f"# {MARKER}: attn_prompt.cu stays sm_120-only (uses TMA); secondary CC >= 8.0 cards dispatch to ampere_split.cu.\n"
        "if(SPLIT_AMPERE)\n"
        '  set(_mg_split_archs "${BASALT_SPLIT_ARCHS}")\n'
        "  if(NOT _mg_split_archs)\n"
        '    set(_mg_split_archs "80;86;89")\n'
        "  endif()\n"
        '  set(_mg_split_flags "")\n'
        "  foreach(_mg_arch IN LISTS _mg_split_archs)\n"
        '    list(APPEND _mg_split_flags "--generate-code=arch=compute_${_mg_arch},code=sm_${_mg_arch}")\n'
        "  endforeach()\n"
        "  set_source_files_properties(\n"
        "    src/models/museglimmer/kernels/attn.cu\n"
        "    src/models/museglimmer/kernels/attn_mma.cu\n"
        "    src/models/museglimmer/kernels/glue.cu\n"
        "    src/models/museglimmer/kernels/ampere_split.cu\n"
        '    PROPERTIES COMPILE_OPTIONS "${_mg_split_flags}")\n'
        "endif()"
    )
    if "ampere_split.cu" in text:
        m = re.search(
            r"(?:# [^\n]*attn_prompt\.cu stays sm_120-only[^\n]*\n)?"
            r"if\((?:SPLIT_AMPERE|BASALT_SPLIT_ARCH_FLAGS)\)\n"
            r".*?PROPERTIES COMPILE_OPTIONS [^\n]+\n"
            r"endif\(\)",
            text,
            re.DOTALL,
        )
        if not m:
            raise ValueError("src/models/museglimmer/museglimmer.cmake: could not upgrade legacy SPLIT_AMPERE block")
        return text[: m.start()] + new_props + text[m.end() :]
    old = (
        "add_library(museglimmer_kernels STATIC src/models/museglimmer/kernels/attn.cu src/models/museglimmer/kernels/attn_mma.cu\n"
        "  src/models/museglimmer/kernels/attn_prompt.cu src/models/museglimmer/kernels/glue.cu)"
    )
    new = (
        new_props
        + "\n"
        "add_library(museglimmer_kernels STATIC src/models/museglimmer/kernels/attn.cu src/models/museglimmer/kernels/attn_mma.cu\n"
        "  src/models/museglimmer/kernels/attn_prompt.cu src/models/museglimmer/kernels/glue.cu\n"
        "  src/models/museglimmer/kernels/ampere_split.cu)"
    )
    return _replace_once(text, old, new, "src/models/museglimmer/museglimmer.cmake")


def _patch_attn_prompt_cu(text: str) -> str:
    if "amp_attn_prompt(" in text:
        return text
    text = _replace_once(
        text,
        '#include "kv_fp4.cuh"',
        f'#include "kv_fp4.cuh"\n#include "ampere_split.hpp"  // {MARKER}',
        "src/models/museglimmer/kernels/attn_prompt.cu (include)",
    )
    old = "void attn_prompt(const AttnPrompt& p, int rows, void* stream) {\n    if (rows <= 0) return;"
    new = (
        "void attn_prompt(const AttnPrompt& p, int rows, void* stream) {\n"
        "    if (rows <= 0) return;\n"
        f"    if (amp_current_device_is_ampere()) {{  // {MARKER}\n"
        "        amp_attn_prompt(p, rows, stream);\n"
        "        return;\n"
        "    }"
    )
    return _replace_once(text, old, new, "src/models/museglimmer/kernels/attn_prompt.cu (dispatch)")


def _patch_session_internal_hpp(text: str) -> str:
    if "bool ampere = false;" in text:
        return text
    old = "    wg::Workspace ws;                                                    // the products' split-K sums"
    new = old + f"\n    bool ampere = false;                                                 // {MARKER}"
    return _replace_once(text, old, new, "src/models/museglimmer/session_internal.hpp")


def _patch_split_forward_cpp(text: str) -> str:
    if "amp_is_ampere_device(" in text:
        return text
    text = _replace_once(
        text,
        '#include "basalt/prefill/fp4_dense.hpp"',
        f'#include "basalt/prefill/fp4_dense.hpp"\n#include "models/museglimmer/kernels/ampere_split.hpp"  // {MARKER}',
        "src/models/museglimmer/split_forward.cpp (include)",
    )
    old = (
        "        cd.sh = std::make_unique<Shared>();\n"
        "        if (!cd.sh->init(m, rows, false, err, false) || !cd.sh->prompt.init(m, err)) {\n"
        '            err = "CUDA" + std::to_string(cd.dev) + ": " + err;\n'
        "            return false;\n"
        "        }"
    )
    new = (
        old
        + f"\n        // {MARKER}: enable sm_86 streaming W4A16 + copy boundary attn_norm (lives on previous card).\n"
        + "        cd.sh->ampere = amp_is_ampere_device(cd.dev);\n"
        + "        if (cd.sh->ampere && !cd.sh->prompt.init_ampere_l0_norm(m, c, err)) {\n"
        + '            err = "CUDA" + std::to_string(cd.dev) + ": " + err;\n'
        + "            return false;\n"
        + "        }"
    )
    return _replace_once(text, old, new, "src/models/museglimmer/split_forward.cpp (init)")


def _patch_session_forward_cpp(text: str) -> str:
    if "amp_w4a16_gemm(" in text:
        return text
    text = _replace_once(
        text,
        '#include "basalt/kernels/elementwise.hpp"',
        f'#include "basalt/kernels/elementwise.hpp"\n#include "models/museglimmer/kernels/ampere_split.hpp"  // {MARKER}',
        "src/models/museglimmer/session_forward.cpp (include)",
    )
    text = _replace_once(
        text,
        "    wg::gemm(c, act, rows, x.ws, st);",
        f"    if (x.ampere) amp_w4a16_gemm(c, act, rows, st);  // {MARKER}\n    else wg::gemm(c, act, rows, x.ws, st);",
        "src/models/museglimmer/session_forward.cpp (product)",
    )
    return _replace_once(
        text,
        "            wg::gemm(c, x.act, rows, x.ws, st);",
        f"            if (x.ampere) amp_w4a16_gemm(c, x.act, rows, st);  // {MARKER}\n            else wg::gemm(c, x.act, rows, x.ws, st);",
        "src/models/museglimmer/session_forward.cpp (SwiGLU)",
    )


def _patch_prompt_hpp(text: str) -> str:
    if "init_ampere_l0_norm(" in text:
        return text
    text = _replace_once(
        text,
        "    bool init(const MuseGlimmerModel& m, std::string& err);",
        (
            "    bool init(const MuseGlimmerModel& m, std::string& err);\n"
            f"    bool init_ampere_l0_norm(const MuseGlimmerModel& m, int card, std::string& err);  // {MARKER}"
        ),
        "src/models/museglimmer/prompt.hpp (init)",
    )
    m_fwd = re.search(
        r"(^[ \t]*void\s+forward\s*\([^;]*\);[^\n]*$)",
        text,
        re.MULTILINE,
    )
    if not m_fwd:
        raise ValueError("src/models/museglimmer/prompt.hpp: could not locate void forward(...);")
    fwd_add = (
        m_fwd.group(1)
        + f"\n    void forward_ampere(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st, bool paced);  // {MARKER}"
    )
    text = text[: m_fwd.start(1)] + fwd_add + text[m_fwd.end(1) :]

    old_field = "    std::unique_ptr<MainCardBlas> main_bits_;"
    new_field = (
        old_field
        + f"\n    bool ampere_ = false;  // {MARKER}\n"
        + "    float* one_ = nullptr;\n"
        + "    float* l0_attn_norm_ = nullptr;\n"
        + "    uint16_t* wb_amp_ = nullptr;\n"
        + "    size_t wb_amp_elems_ = 0;\n"
        + "    uint16_t* dact_amp_ = nullptr;"
    )
    return _replace_once(text, old_field, new_field, "src/models/museglimmer/prompt.hpp (fields)")


PROMPT_AMPERE_METHODS = r"""
bool PromptPath::init_ampere_l0_norm(const MuseGlimmerModel& m, int card, std::string& err) {
    const int l0 = m.cut().begin(card);
    if (l0 <= 0) return true;
    const int prev_card = m.card_of(l0 - 1);
    const int prev_dev = m.device_of(prev_card);
    const int dev = m.device_of(card);
    if (prev_dev == dev) return true;
    const size_t bytes = (size_t) m.geo().n_embd * sizeof(float);
    const core::OnDevice on(dev);
    if (l0_attn_norm_) cudaFree(l0_attn_norm_);
    l0_attn_norm_ = nullptr;
    if (cudaMalloc(&l0_attn_norm_, bytes) != cudaSuccess ||
        cudaMemcpyPeer(l0_attn_norm_, dev, m.layer(l0).attn_norm, prev_dev, bytes) != cudaSuccess) {
        cudaGetLastError();
        if (l0_attn_norm_) {
            cudaFree(l0_attn_norm_);
            l0_attn_norm_ = nullptr;
        }
        err = "out of memory copying boundary attn_norm onto Ampere split card";
        return false;
    }
    return true;
}

void PromptPath::forward_ampere(int l0, int l1, int rows, int64_t pos0, const int32_t* pos,
                                const std::vector<SegKv>& caches, cudaStream_t st, bool) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const int64_t QG = 2 * qd + 2 * kd, F = g.n_ff;
    uint16_t* wb = wb_ ? wb_ : wb_amp_;
    const size_t wb_elems = wb_ ? ((size_t) E * (size_t) E) : wb_amp_elems_;
    uint16_t* act_bf16 = dact_ ? static_cast<uint16_t*>(dact_) : dact_amp_;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);

    auto run_gemm = [&](int64_t N, int64_t K, const float* alpha, const uint16_t* W,
                        const uint16_t* X, const float* beta, float* Y, int64_t ldy) {
        const cublasStatus_t e = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, rows, (int) K,
            alpha, W, CUDA_R_16BF, (int) K,
            X, CUDA_R_16BF, (int) K,
            beta, Y, CUDA_R_32F, (int) ldy,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (e != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("museglimmer ampere prompt: cuBLAS status " + std::to_string((int) e));
        }
    };

    auto gemm_row_tiled = [&](const Mat& w, const uint16_t* act, float* y, int64_t ldy) {
        const int64_t max_rows = ((int64_t) (wb_elems / (size_t) w.K) / 128) * 128;
        const int64_t n_tile = std::max<int64_t>(128, std::min<int64_t>(4096, max_rows));
        for (int64_t r0 = 0; r0 < w.rows; r0 += n_tile) {
            const int64_t nr = std::min<int64_t>(n_tile, w.rows - r0);
            amp_nvfp4_to_bf16_slice(w.w, w.rows, w.K, r0, nr, 0, w.K, wb, st);
            run_gemm(nr, w.K, w.scale, wb, act, zero_, y + r0, ldy);
        }
    };

    const int64_t f_max = ((int64_t) (wb_elems / (size_t) E) / 128) * 128;
    const int64_t f_tile = std::max<int64_t>(128, std::min<int64_t>(2048, f_max));
    uint16_t* h_bf16 = reinterpret_cast<uint16_t*>(att_);

    for (int l = l0; l < l1; ++l) {
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        const float* attn_norm = (l == l0 && l0_attn_norm_) ? l0_attn_norm_ : w.attn_norm;

        amp_rms_norm_bf16(x_, attn_norm, g.rms_eps, rows, E, act_bf16, st);
        gemm_row_tiled(w.qgkv, act_bf16, qg_, QG);

        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);

        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);

        amp_f32_to_bf16(att_, (int64_t) rows * qd, act_bf16, st);
        gemm_row_tiled(w.o, act_bf16, tmp_, E);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);

        // MLP tiled over F: reads gate, up, and down strictly once without extra activation VRAM.
        amp_rms_norm_bf16(x_, w.ffn_norm, g.rms_eps, rows, E, act_bf16, st);
        for (int64_t f0 = 0; f0 < F; f0 += f_tile) {
            const int64_t nf = std::min<int64_t>(f_tile, F - f0);
            amp_nvfp4_to_bf16_slice(w.gate.w, F, E, f0, nf, 0, E, wb, st);
            run_gemm(nf, E, w.gate.scale, wb, act_bf16, zero_, qg_, nf);
            amp_nvfp4_to_bf16_slice(w.up.w, F, E, f0, nf, 0, E, wb, st);
            run_gemm(nf, E, w.up.scale, wb, act_bf16, zero_, qp_, nf);
            amp_swiglu_to_bf16(qg_, qp_, (int64_t) rows * nf, h_bf16, st);
            amp_nvfp4_to_bf16_slice(w.down.w, E, F, 0, E, f0, nf, wb, st);
            run_gemm(E, nf, w.down.scale, wb, h_bf16, (f0 == 0) ? zero_ : one_, mlp_, E);
        }

        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
    }
}
"""


def _patch_prompt_cpp(text: str) -> str:
    if "forward_ampere(" in text:
        text = text.replace(
            "uint16_t* act_bf16 = dact_ ? dact_ : dact_amp_;",
            "uint16_t* act_bf16 = dact_ ? static_cast<uint16_t*>(dact_) : dact_amp_;",
        )
        old_skip = (
            "    if (m.cut().split() && dev != m.device() && !ampere_) {   // [split] a later card: its products take the main card's algorithms\n"
            "        main_bits_ = std::make_unique<MainCardBlas>();\n"
            "        if (!main_bits_->init(m.device(), err)) return false;"
        )
        new_skip = (
            "    if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms\n"
            f"        if (!ampere_) {{  // {MARKER}: skip MainCardBlas on sm_86, keep drafter tap events\n"
            "            main_bits_ = std::make_unique<MainCardBlas>();\n"
            "            if (!main_bits_->init(m.device(), err)) return false;\n"
            "        }"
        )
        return text.replace(old_skip, new_skip, 1)
    text = _replace_once(
        text,
        '#include "models/museglimmer/split_blas.hpp"',
        f'#include "models/museglimmer/split_blas.hpp"\n#include "models/museglimmer/kernels/ampere_split.hpp"  // {MARKER}',
        "src/models/museglimmer/prompt.cpp (include)",
    )
    text = _replace_once(
        text,
        "    if (base_) cudaFree(base_);",
        (
            f"    if (one_) cudaFree(one_);  // {MARKER}\n"
            "    if (l0_attn_norm_) cudaFree(l0_attn_norm_);\n"
            "    if (wb_amp_) cudaFree(wb_amp_);\n"
            "    if (dact_amp_) cudaFree(dact_amp_);\n"
            "    if (base_) cudaFree(base_);"
        ),
        "src/models/museglimmer/prompt.cpp (dtor)",
    )
    text = _replace_once(
        text,
        (
            "    int dev = 0;\n"
            "    cudaGetDevice(&dev);\n"
            "    if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms\n"
            "        main_bits_ = std::make_unique<MainCardBlas>();\n"
            "        if (!main_bits_->init(m.device(), err)) return false;"
        ),
        (
            "    int dev = 0;\n"
            "    cudaGetDevice(&dev);\n"
            f"    ampere_ = amp_is_ampere_device(dev);  // {MARKER}\n"
            "    if (ampere_) {\n"
            "        const float one_val = 1.0f;\n"
            "        if (cudaMalloc(&one_, sizeof(float)) != cudaSuccess ||\n"
            "            cudaMemcpy(one_, &one_val, sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {\n"
            "            cudaGetLastError();\n"
            '            err = "out of memory for Ampere prompt scalar";\n'
            "            return false;\n"
            "        }\n"
            "    }\n"
            "    if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms\n"
            f"        if (!ampere_) {{  // {MARKER}: skip MainCardBlas on sm_86, keep drafter tap events\n"
            "            main_bits_ = std::make_unique<MainCardBlas>();\n"
            "            if (!main_bits_->init(m.device(), err)) return false;\n"
            "        }"
        ),
        "src/models/museglimmer/prompt.cpp (init)",
    )
    text = _replace_once(
        text,
        "    if (!base_) return;\n    cudaDeviceSynchronize();",
        (
            f"    if (wb_amp_) {{ cudaFree(wb_amp_); wb_amp_ = nullptr; wb_amp_elems_ = 0; }}  // {MARKER}\n"
            "    if (dact_amp_) { cudaFree(dact_amp_); dact_amp_ = nullptr; }\n"
            "    if (!base_) return;\n"
            "    cudaDeviceSynchronize();"
        ),
        "src/models/museglimmer/prompt.cpp (park)",
    )
    text = _replace_once(
        text,
        "    cudaMemset(zero_, 0, sizeof(float));\n    return true;",
        (
            "    cudaMemset(zero_, 0, sizeof(float));\n"
            f"    if (ampere_) {{  // {MARKER}\n"
            "        const Geometry& g = m_->geo();\n"
            "        const size_t E = (size_t) g.n_embd;\n"
            "        const size_t qd = (size_t) g.n_head * (size_t) g.hd;\n"
            "        if (!wb_) {\n"
            "            wb_amp_elems_ = E * E;\n"
            "            if (cudaMalloc(&wb_amp_, wb_amp_elems_ * sizeof(uint16_t)) != cudaSuccess) {\n"
            "                cudaGetLastError();\n"
            "                wb_amp_ = nullptr;\n"
            "                wb_amp_elems_ = 0;\n"
            '                err = "out of memory for Ampere prompt weight buffer";\n'
            "                return false;\n"
            "            }\n"
            "        }\n"
            "        if (!dact_) {\n"
            "            const size_t elems = (size_t) kChunk * std::max(E, qd);\n"
            "            if (cudaMalloc(&dact_amp_, elems * sizeof(uint16_t)) != cudaSuccess) {\n"
            "                cudaGetLastError();\n"
            "                dact_amp_ = nullptr;\n"
            '                err = "out of memory for Ampere prompt activation buffer";\n'
            "                return false;\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    return true;"
        ),
        "src/models/museglimmer/prompt.cpp (unpark)",
    )
    text = _replace_once(
        text,
        (
            "void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,\n"
            "                         cudaStream_t st, bool paced) {\n"
            "    const MuseGlimmerModel& m = *m_;"
        ),
        (
            "void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,\n"
            "                         cudaStream_t st, bool paced) {\n"
            f"    if (ampere_) {{ forward_ampere(l0, l1, rows, pos0, pos, caches, st, paced); return; }}  // {MARKER}\n"
            "    const MuseGlimmerModel& m = *m_;"
        ),
        "src/models/museglimmer/prompt.cpp (forward dispatch)",
    )
    return _replace_once(
        text,
        "}  // namespace basalt::models::museglimmer",
        PROMPT_AMPERE_METHODS + "\n}  // namespace basalt::models::museglimmer",
        "src/models/museglimmer/prompt.cpp (append methods)",
    )


def _patch_window_gemm_cu(text: str) -> str:
    if "struct RestoreDev" in text:
        return text
    old = (
        "    int dev = 0;\n"
        "    cudaGetDevice(&dev);\n"
        "    int per_sm = 0;\n"
        "    {\n"
        "        std::lock_guard<std::mutex> lock(mu);\n"
        "        const auto it = known.find({dev, k.entry()});\n"
        "        if (it != known.end()) {\n"
        "            per_sm = it->second;\n"
        "        } else {\n"
        "            cudaFuncSetAttribute(k.entry(), cudaFuncAttributeMaxDynamicSharedMemorySize, k.smem);\n"
        "            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k.entry(), k.threads, k.smem);\n"
        '            check("window gemm: occupancy");\n'
        "            per_sm = known[{dev, k.entry()}] = std::max(1, per_sm);\n"
        "        }\n"
        "    }"
    )
    new = (
        f"    int prev_dev = 0;  // {MARKER}: query occupancy on plan_dev (main Blackwell card)\n"
        "    cudaGetDevice(&prev_dev);\n"
        "    const int pdev = plan_dev.load(std::memory_order_relaxed);\n"
        "    const int dev = pdev >= 0 ? pdev : prev_dev;\n"
        "    int per_sm = 0;\n"
        "    {\n"
        "        std::lock_guard<std::mutex> lock(mu);\n"
        "        const auto it = known.find({dev, k.entry()});\n"
        "        if (it != known.end()) {\n"
        "            per_sm = it->second;\n"
        "        } else {\n"
        "            struct RestoreDev {\n"
        "                int prev;\n"
        "                bool changed;\n"
        "                ~RestoreDev() { if (changed) cudaSetDevice(prev); }\n"
        "            } restore{prev_dev, dev != prev_dev};\n"
        "            if (dev != prev_dev) cudaSetDevice(dev);\n"
        "            cudaFuncSetAttribute(k.entry(), cudaFuncAttributeMaxDynamicSharedMemorySize, k.smem);\n"
        "            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k.entry(), k.threads, k.smem);\n"
        '            check("window gemm: occupancy");\n'
        "            per_sm = known[{dev, k.entry()}] = std::max(1, per_sm);\n"
        "        }\n"
        "    }"
    )
    return _replace_once(text, old, new, "src/kernels/cuda/window_gemm.cu (occupancy)")


def build_edits() -> list[EditSpec]:
    return [
        EditSpec("CMakeLists.txt", "Add SPLIT_AMPERE option", _patch_cmake_lists),
        EditSpec("cmake/core_libs.cmake", "Define BASALT_SPLIT_AMPERE & sm_86 flags", _patch_core_libs_cmake),
        EditSpec("include/basalt/core/cuda_cc.hpp", "Add cuda_cc_split_compiled", _patch_cuda_cc_hpp),
        EditSpec("include/basalt/program/gpu_select.hpp", "Add GpuModes::split_ampere", _patch_gpu_select_hpp),
        EditSpec("src/program/gpu_select.cpp", "Allow sm_86 secondary cards in split mode", _patch_gpu_select_cpp),
        EditSpec("src/models/museglimmer/adapter.cpp", "Declare split_ampere on museglimmer", _patch_adapter_cpp),
        EditSpec("src/models/museglimmer/museglimmer.cmake", "Compile Ampere split kernels (keep attn_prompt.cu sm_120)", _patch_museglimmer_cmake),
        EditSpec("src/models/museglimmer/kernels/attn_prompt.cu", "Dispatch sm_86 prefill attention to amp_attn_prompt", _patch_attn_prompt_cu),
        EditSpec("src/models/museglimmer/session_internal.hpp", "Add Shared::ampere flag", _patch_session_internal_hpp),
        EditSpec("src/models/museglimmer/split_forward.cpp", "Enable Ampere flag and copy boundary attn_norm", _patch_split_forward_cpp),
        EditSpec("src/models/museglimmer/session_forward.cpp", "Route secondary-card decode/SwiGLU to amp_w4a16_gemm", _patch_session_forward_cpp),
        EditSpec("src/models/museglimmer/prompt.hpp", "Declare Ampere prompt path hooks", _patch_prompt_hpp),
        EditSpec("src/models/museglimmer/prompt.cpp", "Implement tiled BF16 Ampere prompt path", _patch_prompt_cpp),
        EditSpec("src/kernels/cuda/window_gemm.cu", "Query window_gemm occupancy on plan_dev (main card)", _patch_window_gemm_cu),
    ]


def run_patch(src: Path, apply: bool) -> int:
    if not src.is_dir():
        print(f"[error] Basalt source directory not found: {src}", file=sys.stderr)
        return 2

    edits = build_edits()
    planned: list[tuple[Path, str, str, str]] = []
    errors: list[str] = []

    for spec in edits:
        p = src / spec.rel_path
        if not p.is_file():
            errors.append(f"missing file: {spec.rel_path}")
            continue
        before = p.read_text(encoding="utf-8")
        try:
            after = spec.transform(before)
        except Exception as exc:
            errors.append(f"{spec.rel_path} ({spec.desc}): {exc}")
            continue
        planned.append((p, spec.rel_path, before, after))

    if errors:
        print("[error] pre-flight check failed (no files were modified):", file=sys.stderr)
        for err in errors:
            print(f" - {err}", file=sys.stderr)
        return 1

    new_files = [
        ("src/models/museglimmer/kernels/ampere_split.hpp", AMPERE_SPLIT_HPP),
        ("src/models/museglimmer/kernels/ampere_split.cu", AMPERE_SPLIT_CU),
    ]

    changed = sum(1 for _, _, before, after in planned if before != after)
    new_changed = 0
    for rel, content in new_files:
        fp = src / rel
        if not fp.is_file() or fp.read_text(encoding="utf-8") != content:
            new_changed += 1

    if not apply:
        print(f"[check ok] edits planned: {changed}/{len(planned)}, kernels to write/update: {new_changed}/{len(new_files)}")
        for _, rel, before, after in planned:
            state = "modify" if before != after else "already-applied"
            print(f" - [{state}] {rel}")
        for rel, content in new_files:
            fp = src / rel
            state = "already-applied" if (fp.is_file() and fp.read_text(encoding="utf-8") == content) else "create/update"
            print(f" - [{state}] {rel}")
        return 0

    backup_root = src.parent / "patch_backup_split_ampere"
    for p, rel, before, after in planned:
        if before == after:
            continue
        bp = backup_root / rel
        if not bp.exists():
            bp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, bp)
        p.write_text(after, encoding="utf-8", newline="\n")

    for rel, content in new_files:
        fp = src / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        if not fp.is_file() or fp.read_text(encoding="utf-8") != content:
            fp.write_text(content, encoding="utf-8", newline="\n")

    print(f"[applied] modified {changed} file(s), wrote/updated {new_changed} kernel file(s) (backup: {backup_root.name}/)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Patch Basalt v0.10.0 Muse Glimmer 1.5 for Blackwell (sm_120) + Ampere/Ada/Hopper (sm_80/86/89/90) mixed-arch split")
    parser.add_argument("--src", required=True, help="Path to Basalt v0.10.0 src root")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Validate anchors without modifying files")
    group.add_argument("--apply", action="store_true", help="Apply patch idempotently with backups")
    args = parser.parse_args(argv)
    return run_patch(Path(args.src).expanduser(), apply=args.apply)


if __name__ == "__main__":
    raise SystemExit(main())
