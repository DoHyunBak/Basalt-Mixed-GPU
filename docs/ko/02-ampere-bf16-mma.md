# 02. Ampere BF16 텐서 코어 MMA 커널 (`ampere_split.cu`)

보조 Ampere 카드(`sm_86`)는 512K 이상 DFlash-2 구성에서 레이어 19-51의 NVFP4 가중치와 BF16 활성값 연산을 모두 담당합니다. 단순 스칼라 대체 구현으로도 동작은 하지만, DFlash-2 투기적 검증 윈도(`T=16`)에서는 큰 병목이 됩니다.

**언어:** [English](../02-ampere-bf16-mma.md) | 한국어 | [일본어 (JA)](../ja/02-ampere-bf16-mma.md)

## 단순 스칼라 FMA 구현이 느렸던 이유

초기 행 단위 스칼라 구현은 NVFP4 그룹을 FP32 레지스터로 풀어 놓고 스칼라 FMA로 `T`개 토큰을 누적했습니다.

- 다중 토큰 누적기에 FP32 레지스터 64개 이상이 몰리면서 로컬 메모리 스필이 발생했습니다.
- DFlash-2 검증(`verify-window=16`)이 윈도당 **984.42 ms**까지 늘어져 투기적 디코딩 이점이 사라졌습니다.
- 단일 토큰 디코드(`T=1`, `--spec 0`)는 **13.6 tok/s**에 머물렀습니다.

## `ampere_split.cu`의 이중 경로 설계

### 경로 A: `amp_w4a16_mma_kernel` (`T >= 2`, BF16 텐서 코어)

- **블록 구성:** 4워프(128스레드), 워프당 출력 16행(**블록당 64행**), `kStep = 64`, 타일당 8 또는 16토큰.
- **뱅크 충돌 회피 공유 메모리 타일:** `__shared__ __align__(16) uint16_t s_act[kTN][kLdAct]`에서 `kLdAct = kStep + 8 = 72` `uint16_t`(**행당 144바이트**, 16바이트 정렬)로 배치해 공유 메모리 뱅크 충돌을 피합니다.
- **즉석 NVFP4 -> BF16x2 역양자화:** `amp_byte_to_bf16x2(byte, s_scaled)`가 `kv_fp4.cuh`와 동일한 비트 매핑(`(code & 8) << 12 | (code & 7) << 9`)으로 E2M1 니블을 복원하고 `__floats2bfloat162_rn`으로 반올림한 직후 MMA를 호출합니다.
- **텐서 코어 명령:** `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (`amp_mma_bf16_m16n8k16`).
- **융합 SwiGLU 레지스터 재사용:** `n=2` MLP 투영에서 gate와 up 타일을 순차 실행해 누적 레지스터를 스필 없이 재사용합니다.

### 경로 B: `amp_w4a16_gemv_t1_kernel` (`T == 1`, 배리어 없는 GEMV)

- 단일 토큰 디코드에서 공유 메모리 적재와 `__syncthreads()`를 완전히 제거합니다.
- 16바이트 정렬 병합 `uint4` 로드로 BF16 활성값(`a0`, `a1`)을 읽고 `amp_bf16x2_to_f32x2`로 변환합니다.
- 16개 단위 내적(`amp_dot16_raw`)에 E4M3 그룹 스케일을 곱한 뒤 워프 셔플 합산(`amp_warp_sum`) 한 번으로 끝냅니다.

## 수치 및 정합성 검증

- **중앙 정렬 RMSNorm 확인:** 원본 `src/models/museglimmer/kernels/glue.cu`의 RMSNorm 가중치가 사전 중앙 정렬(`1 + w`) 형태이며 `amp_rms_norm_bf16`과 일치함을 확인했습니다.
- **그리디 일치 검증:** `conv.ids` 픽스처에서 `--spec 0`(순수 `T=1` GEMV)과 `--spec 16`(DFlash-2 `T=16` BF16 MMA)이 **16 / 16 토큰 완전 일치**했습니다(`spec0_vs_spec16_exact_match=True`).

## 실측 성능 향상 (RTX 5070 12GB + RTX 3060 12GB, 512K, `--kv nvfp4`)

| 항목 | 적용 전 (스칼라 FMA) | 적용 후 (BF16 MMA + T=1 GEMV) | 향상 폭 |
| --- | ---: | ---: | ---: |
| DFlash-2 검증 (`T=16`) | 984.42 ms / 윈도 | 85.82 ms / 윈도 | **11.5배** |
| `T=1` 디코드 (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | **2.0배** |
| `basalt-bench tg struct` | - | 158 tok/s (수락률 95.0%) | 검증 완료 |
