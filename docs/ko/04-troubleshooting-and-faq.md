# 04. 문제 해결 및 자주 묻는 질문 (`sm_120 + sm_86` 혼합 GPU)

**언어:** [English](../04-troubleshooting-and-faq.md) | 한국어 | [일본어 (JA)](../ja/04-troubleshooting-and-faq.md)

## 1. `no kernel image is available for execution on the device`

- **원인:** 다른 오브젝트 파일에는 `sm_86` 큐빈이 들어가도 `museglimmer_kernels`가 `sm_86` 없이 컴파일된 경우입니다.
- **해결:** CMake 구성 전에 `patch_basalt_v10_muse_ampere.py --apply`를 먼저 적용하고 `-DSPLIT_AMPERE=ON -DPEER_AMPERE=ON`으로 다시 빌드한 뒤 `bash scripts/check_mixed_gpu_env.sh --basalt-bin "$BASALT_ROOT/src/bin/basalt"`로 확인하세요.

## 2. `cuBLAS 13 did not load` / `libcublasLt.so.13` 누락

- **원인:** CUDA 12.x 런타임만 설치된 호스트에서 빌드된 바이너리를 직접 실행한 경우입니다.
- **해결:** CUDA 13.0.3 컨테이너(`docker/Dockerfile.cuda13-builder`) 안에서 `-e LD_LIBRARY_PATH=/usr/local/cuda/lib64`와 함께 실행하세요.

## 3. `window gemm: occupancy` 또는 `window gemm: pack: invalid resource handle`

- **원인:** 패치 전 occupancy 조회가 `plan_dev`(`cuda0`, `sm_120`) 대신 `cuda1`(`sm_86`)에서 실행되었거나, 보조 카드에서 DFlash-2 탭 이벤트(`tap_sent_`, `tap_used_`) 생성이 건너뛰어진 경우입니다.
- **해결:** `engines/basalt-v0.10/UPSTREAM_PIN.json`에 고정된 커밋에서 `patch_basalt_v10_muse_ampere.py`를 다시 적용하세요.

## 4. `split and tensor run on sm_120 cards`

- **원인:** 빌드 시 `-DSPLIT_AMPERE=ON`이 빠졌거나 해당 모델의 `adapter.cpp`가 `split_ampere = true`를 선언하지 않은 경우입니다.
- **해결:** `bash scripts/setup_mixed_gpu.sh build-basalt`로 `-DSPLIT_AMPERE=ON -DPEER_AMPERE=ON` 빌드를 수행하세요.

## 5. 단일 12GB 카드에서 FP8 12B 밀집 모델 OOM (`Gemma-4-12B-it-F8`)

- **실측 결과:** 단일 `12,227 MiB` RTX 5070(`build a4cfc94f79`, Solo)에서 `Gemma-4-12B-it-F8.basalt`(`13.40 GiB`)는 `blk.47.ffn_gate` 적재 단계에서 OOM으로 종료됩니다.
- **해결:** FP8 12B 밀집 모델은 16 GB 이상 메인 카드나 FP4 양자화 팩을 사용하고, 12 GB 듀얼 환경에서는 `Muse Glimmer 1.5`(`split`) 또는 `Qwen4-35B-A3B`(`peer`/`solo`)를 선택하세요. 사전 확인은 `python3 scripts/mixed_gpu_planner.py`로 할 수 있습니다.

## 6. `btop`의 `Free` 부족 착시와 32 GB RAM `512K` KV 퇴거 절벽

- **`btop` `Free` 대 `Available`:** `resident-experts: true`와 `ulimits.memlock: -1`에서는 페이지 캐시 때문에 `Free`가 작아 보이지만 실제 여유는 **`Available`**(5슬롯 스윕 최소 `6,599 MiB`)입니다.
- **퇴거 절벽:** `30.6 GiB` RAM의 `512K` 풀에서는 동시 활성 KV 합계를 **`~400K` 이내**로 유지하세요(`200K x 5` 동시 웨이브는 `~12 t/s`로 급락).

## 7. 일반 메인보드 PCIe x4 보조 슬롯 운용 팁

- 대부분의 일반 소비자용 메인보드는 보조 슬롯이 칩셋 경유 **PCIe x4**(NVLink·P2P 없음)로 연결됩니다.
- 큰 모델(`Muse 768K`, `Qwen4 5슬롯`)을 두 카드에 올려 시험할 때는 **`split`/`peer`**를 사용하세요.
- x4 대역폭 경합 없이 안정적인 일상 운용을 원하면 메인 x16 카드를 **`solo`**로 두고 RTX 3060 12GB는 독립 서브 모델(임베딩, STT, TTS, 리랭커, SDXL) 전담으로 활용하세요(연관 저장소: [Support-3060-GPU](https://github.com/DoHyunBak/Support-3060-GPU)).

## 8. 단일 컨테이너에서 `Qwen4-35B-A3B`와 `Muse-Glimmer-1.5` 핫스위칭

`docker/compose.unified-router.yml`과 `engines/basalt-v0.10/unified-router.example.json`(`max-loaded-models: 1`)을 쓰면 컨테이너 재시작 없이 HTTP 요청 한 번으로 모델을 교체합니다.

```bash
curl -fsS -X POST http://127.0.0.1:18990/v1/load \
  -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5"}'
```

## 9. Docker 다중 GPU UUID 인용과 순서 고정

컨테이너 내부 `GPU 0`이 항상 Blackwell(`sm_120`)을 가리키도록 `CUDA_DEVICE_ORDER=PCI_BUS_ID`를 지정하고, `docker run`에서는 UUID 두 개를 안쪽 따옴표로 감쌉니다.

```bash
--gpus "\"device=$GPU_BLACKWELL,$GPU_AMPERE\"" \
-e CUDA_DEVICE_ORDER=PCI_BUS_ID \
-e CUDA_VISIBLE_DEVICES="$GPU_BLACKWELL,$GPU_AMPERE"
```
