# 01. `basalt v0.10.0`에서 RTX 50xx(`sm_120`)와 RTX 30xx(`sm_86`) 혼합 분할이 실패하는 이유

Muse Glimmer 1.5 30B NVFP4 모델을 Blackwell 메인 카드(`sm_120`, 예: RTX 5070)와 Ampere 보조 카드(`sm_86`, 예: RTX 3060)로 나눌 때 7가지 문제가 차례대로 발생합니다. 이 문서는 각 근본 원인과 `patch_basalt_v10_muse_ampere.py`가 적용하는 수정 내용을 정리합니다.

**언어:** [English](../01-why-50xx-30xx-fails.md) | 한국어 | [일본어 (JA)](../ja/01-why-50xx-30xx-fails.md)

## 1. `attn_prompt.cu`의 `sm_120` 전용 TMA 명령어

- **증상:** `sm_86` 대상으로 컴파일이 실패하거나 실행 시 `no kernel image is available for execution on the device` 오류가 납니다.
- **원인:** `src/models/museglimmer/kernels/attn_prompt.cu`는 Ampere에서 지원하지 않는 Blackwell TMA(`cp.async.bulk.tensor`) 명령어를 사용합니다.
- **해결:** `attn_prompt.cu`는 `sm_120` 전용으로 유지하고, 실행 시점이 `sm_86`이면(`amp_current_device_is_ampere()`) `KvType::F16`, `F8`, `I8`, `N4`를 모두 지원하는 비-TMA FlashAttention-2 커널 `amp_attn_prompt(...)`(`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)로 분기합니다.

## 2. `gpu_select.cpp`가 비-메인 아키텍처 분할 카드를 거부함

- **증상:** 기동 직후 `split and tensor run on sm_120 cards` 메시지와 함께 Ampere 보조 카드를 거부합니다.
- **원인:** `gpu_select.cpp`가 `GpuMode::Split`에서 `gpu_main_supported(g)`만 검사하고, Ampere 분할 대체 커널을 갖춘 모델을 구분하는 플래그가 없었습니다.
- **해결:** `CMakeLists.txt` 및 `cmake/core_libs.cmake`에 `-DSPLIT_AMPERE=ON`을 추가하고, `include/basalt/core/cuda_cc.hpp`에 `cuda_cc_split_compiled(major, minor)`, `include/basalt/program/gpu_select.hpp`에 `GpuModes::split_ampere`를 추가해 `split_ampere = true`를 선언한 모델(`adapter.cpp`)에서만 `sm_86` 보조 분할을 허용합니다.

## 3. CMake 포함 순서 때문에 `museglimmer_kernels`에서 `sm_86` 큐빈이 빠짐

- **증상:** 최종 바이너리(`cuobjdump --list-elf basalt`)에는 `sm_86`이 보이는데 첫 번째 레이어에서 `museglimmer amp_w4a16_gemm: no kernel image is available for execution on the device`로 중단됩니다.
- **원인:** `cmake/core_libs.cmake`의 `BASALT_PEER_ARCH_FLAGS`가 `museglimmer_kernels`에 적용되지 않아 `elementwise.cu.o`만 `sm_120 sm_80 sm_86`을 품고, `ampere_split.cu.o`, `attn.cu.o`, `attn_mma.cu.o`, `glue.cu.o`는 `sm_120`만 품었습니다.
- **해결:** `src/models/museglimmer/museglimmer.cmake`의 `add_library(museglimmer_kernels ...)`보다 앞에서 `ampere_split.cu`, `attn.cu`, `attn_mma.cu`, `glue.cu`에 `COMPILE_OPTIONS`(`--generate-code=arch=compute_86,code=sm_86` 및 `compute_80,code=sm_80`)를 직접 지정하고 `attn_prompt.cu`는 제외합니다.

## 4. `window_gemm.cu`가 잘못된 장치에서 occupancy를 조회함

- **증상:** 두 카드 가중치 적재는 끝났는데 곧바로 `window gemm: occupancy: no kernel image is available for execution on the device` 오류가 납니다.
- **원인:** `active_blocks()`가 계획 대상 장치인 `plan_dev`(`cuda0`, `sm_120`) 대신 현재 CUDA 장치(`cuda1`, `sm_86`)에서 `cudaOccupancyMaxActiveBlocksPerMultiprocessor`를 호출했습니다.
- **해결:** `window_gemm.cu`에 RAII `RestoreDev` 가드를 넣어 occupancy 조회 동안에만 `plan_dev`로 전환하고 스코프를 빠져나갈 때 원래 장치를 복원합니다.

## 5. `MainCardBlas` 비활성화 때 DFlash-2 탭 이벤트까지 건너뜀

- **증상:** 드래프터를 켜고 적재는 완료되지만 첫 번째 디코드 단계에서 `window gemm: pack: invalid resource handle`로 실패합니다.
- **원인:** `PromptPath::init`에서 보조 카드 블록 전체를 `!ampere_`로 막으면서 DFlash-2가 쓰는 `tap_sent_`, `tap_used_` CUDA 이벤트 생성까지 생략되었습니다.
- **해결:** 바깥 `if (m.cut().split() && dev != m.device())` 블록은 유지하고 `MainCardBlas` 초기화만 `if (!ampere_)`로 감싸 보조 카드에서도 탭 이벤트가 항상 생성되도록 수정합니다.

## 6. C++20 `void* dact_` 캐스팅 오류와 경계 레이어 `l0_attn_norm_` 복사

- **증상:** `PromptPath::forward_ampere`에서 `invalid conversion from 'void*' to 'uint16_t*'` 컴파일 오류가 나며, 분할 경계 첫 레이어의 어텐션 노름 가중치가 보조 카드에 없습니다.
- **원인:** `PromptPath` 안의 `dact_`가 `void*` 타입이고, 분할된 카드의 첫 트랜스포머 레이어는 프리필 중 로컬 메모리에서 `attn_norm`을 읽습니다.
- **해결:** `static_cast<uint16_t*>(dact_)`로 명시 변환하고 `PromptPath::init_ampere_l0_norm(m, card, err)`를 추가해 `split_forward.cpp`에서 `cudaMemcpyPeer`로 경계 노름 텐서를 한 번 복사합니다.

## 7. 호스트 CUDA 13 로더 경로, `/tmp` 용량, Docker UUID CSV 인용

- **호스트 `libcublasLt.so.13` 누락:** CUDA 13 런타임이 없는 호스트에서 바이너리를 직접 실행하면 `cuBLAS 13 did not load`로 실패합니다. CUDA 13 컨테이너 안에서 `-e LD_LIBRARY_PATH=/usr/local/cuda/lib64`를 지정해 `basalt`와 `basalt-bench`를 실행합니다.
- **컨테이너 `/tmp` 용량:** 엔진 로그와 벤치마크 임시 파일이 `/tmp`를 쓰므로 `--tmpfs /tmp:rw,size=8g`(스모크 테스트는 최소 `2g`)를 붙입니다.
- **Docker 다중 GPU UUID 인용:** UUID 두 개를 넘길 때는 `device=...` 값을 안쪽 따옴표로 한 번 더 감쌉니다:
  `--gpus "\"device=$GPU_BLACKWELL,$GPU_AMPERE\""` 및 `-e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES="$GPU_BLACKWELL,$GPU_AMPERE"`.
