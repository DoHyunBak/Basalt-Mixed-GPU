# 02. Ampere BF16 Tensor Core MMA Kernel (`ampere_split.cu`)

**Languages:** English | [한국어](ko/02-ampere-bf16-mma.md) | [日本語](ja/02-ampere-bf16-mma.md)

On the secondary Ampere card (`sm_86`), every transformer layer (layers 19-51 at 512K+ with DFlash-2) runs NVFP4 weights against BF16 activations. A naive scalar fallback works functionally, but becomes a severe bottleneck during DFlash-2 speculative verification windows (`T=16`).

## Why the Naive Scalar FMA Fallback Was Slow

The initial per-row scalar implementation dequantized each NVFP4 group to FP32 registers and accumulated `T` output tokens via scalar FMAs:

- High FP32 register pressure (>64 live registers for multi-token accumulators) caused local-memory spilling.
- Under DFlash-2 speculative decoding (`verify-window=16`), each verify pass took **984.42 ms / window**, negating speculative decoding benefits.
- Single-token decode (`T=1`, `--spec 0`) stalled at **13.6 tok/s**.

## New Dual-Path Design in `ampere_split.cu`

### Path A: `amp_w4a16_mma_kernel` (`T >= 2`, BF16 Tensor Cores)

- **CTA geometry:** 4 warps (128 threads), 16 output rows per warp (**64 rows/block**), `kStep = 64`, 8 or 16 tokens per tile.
- **Bank-conflict-free shared activation tile:** `__shared__ __align__(16) uint16_t s_act[kTN][kLdAct]` where `kLdAct = kStep + 8 = 72` `uint16_t` (**144 bytes/row**, 16-byte aligned to avoid shared-memory bank conflicts).
- **On-the-fly NVFP4 -> BF16x2 dequantization:** `amp_byte_to_bf16x2(byte, s_scaled)` converts packed E2M1 nibbles via the exact `kv_fp4.cuh` bit mapping (`(code & 8) << 12 | (code & 7) << 9`) and rounds with `__floats2bfloat162_rn` immediately before issuing MMA.
- **Tensor Core instruction:** `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (`amp_mma_bf16_m16n8k16`).
- **Fused SwiGLU register reuse:** For `n=2` MLP projections, gate and up tiles execute sequentially so accumulator registers are reused cleanly without spilling.

### Path B: `amp_w4a16_gemv_t1_kernel` (`T == 1`, Barrier-Free GEMV)

- Eliminates shared-memory staging and `__syncthreads()` completely for single-token decode.
- Uses coalesced `uint4` (16-byte) aligned BF16 activation loads (`a0`, `a1`) with `amp_bf16x2_to_f32x2`.
- Computes per-16-value raw dot products (`amp_dot16_raw`) followed by the E4M3 group scale and a single warp-shuffle reduction (`amp_warp_sum`).

## Numerical & Parity Verification

- **Centered RMSNorm check:** Verified against upstream `src/models/museglimmer/kernels/glue.cu` that stored RMSNorm weights are pre-centered (`1 + w`), matching `amp_rms_norm_bf16`.
- **Greedy parity:** `--spec 0` (pure `T=1` GEMV) vs `--spec 16` (DFlash-2 `T=16` BF16 MMA) matched **16 / 16 tokens exactly** on the `conv.ids` fixture (`spec0_vs_spec16_exact_match=True`).

## Measured Speedup (RTX 5070 12GB + RTX 3060 12GB, 512K, `--kv nvfp4`)

| Metric | Before (Scalar FMA) | After (BF16 MMA + T=1 GEMV) | Gain |
| --- | ---: | ---: | ---: |
| DFlash-2 verify (`T=16`) | 984.42 ms / window | 85.82 ms / window | **11.5x** |
| `T=1` decode (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | **2.0x** |
| `basalt-bench tg struct` | - | 158 tok/s (95.0% accept) | Verified |
