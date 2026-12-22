# 05. 다른 혼합 GPU 조합 사용하기 (Ampere, Ada Lovelace, Hopper, 3-GPU 구성)

**언어:** [English](../05-custom-gpu-combinations.md) | 한국어 | [일본어 (JA)](../ja/05-custom-gpu-combinations.md)

패처, 빌더, 플래너 및 Docker 템플릿이 이제 `RTX 5070 12GB + RTX 3060 12GB`에만 고정되지 않습니다. 스트리밍 W4A16 디코드와 타일형 BF16 `mma.sync.aligned.m16n8k16` 텐서 코어 커널은 Ampere, Ada Lovelace, Hopper에서 동일한 이식형 PTX 명령을 공유하므로, **Blackwell(`sm_120`/`sm_121`)** 메인 카드에 **Compute Capability >= 8.0** 보조 카드를 자유롭게 조합할 수 있습니다.

> **출처 및 검증 기준 안내:** 이 저장소에서 **`[Measured]` 실측** 수치를 보유한 조합은 **`RTX 5070 12GB (sm_120) + RTX 3060 12GB (sm_86)`** 하나뿐입니다. 나머지 조합은 **`[Architecture-Compatible / Unbenchmarked]`** 상태이므로, 실제 처리량은 반드시 `benchmarks/stream_bench.py`로 직접 측정하세요.

## 1. 아키텍처 호환성 매트릭스

| 보조 GPU 아키텍처 | 대표 GPU 예시 | `BASALT_SPLIT_ARCHS` | `Muse Glimmer 1.5` 분할 | `Qwen4-35B-A3B` PEER | 상태 |
| --- | --- | :---: | :---: | :---: | --- |
| **Ampere (`sm_86`)** | RTX 3060 / 3070 / 3080 / 3090 | `86` | 지원 | `PEER_AMPERE=ON` | 5070+3060(`12+12 GB`) **`[Measured]`** |
| **Ampere DC (`sm_80`)** | A100 40GB / 80GB | `80` | 지원 | `PEER_AMPERE=ON` | `[Architecture-Compatible]` |
| **Ada Lovelace (`sm_89`)** | RTX 4060 Ti / 4070 Ti / 4080 / 4090 | `89` | 지원 | `PEER_ADA=ON` | `[Architecture-Compatible]` |
| **Hopper (`sm_90`)** | H100 | `90` | 지원 | 카드 0 Solo (`PEER_HOPPER` 없음) | `[Architecture-Compatible]` |
| **Blackwell (`sm_120`/`sm_121`)** | RTX 5060 Ti / 5070 / 5070 Ti / 5080 / 5090 | `none` | 네이티브 | 네이티브 | `[Native]` |
| **Turing (`sm_75`) 이하** | RTX 20xx / T4 | - | **미지원** | 카드 0 Solo | **하드웨어 BF16 MMA `m16n8k16` 없음** |

## 2. 내장 플래너 프리셋

내장된 13개 조합 프리셋과 권장 빌드 플래그, 검증 상태 라벨을 확인합니다.

```bash
python3 scripts/mixed_gpu_planner.py --list-presets
```

`5070+3060`(`Measured`), `5060ti-16g+3060`, `5070ti+3060`, `5070+3080-10g`, `5070+3090`, `5080+3090`, `5090+3090`, `5070+4060ti-16g`, `5080+4070ti-12g`, `5090+4090`, `5080+a100-40g`, `5090+5070`, 3-GPU 프리셋 `5080+3060+3060`이 포함됩니다.

## 3. 사용자 맞춤 GPU 조합 전체 절차

1. **호스트 GPU 감지 및 권장 `--secondary-archs` 확인** (UUID 미출력):
   ```bash
   bash scripts/check_mixed_gpu_env.sh
   ```
2. **VRAM/RAM 예산 계산 및 Basalt v2 JSON 설정 생성** (프리셋 또는 직접 입력):
   ```bash
   # 프리셋 예시 (RTX 5090 32GB + RTX 4090 24GB, Ada sm_89):
   python3 scripts/mixed_gpu_planner.py --preset 5090+4090
   python3 scripts/mixed_gpu_planner.py --preset 5090+4090 --emit-config > "$BASALT_ROOT/configs/unified_router.json"

   # 직접 입력 예시 (RTX 5070 Ti 16GB + RTX 3090 24GB, Ampere sm_86):
   python3 scripts/mixed_gpu_planner.py --main-vram-gb 16 --sec-arch sm_86 --sec-vram-gb 24 --host-ram-gb 64 --emit-config > "$BASALT_ROOT/configs/unified_router.json"
   ```
3. **필요한 보조 아키텍처만 골라 빌드** (또는 `auto` 자동 감지):
   ```bash
   bash scripts/setup_mixed_gpu.sh all --secondary-archs auto
   # 예: Ada 전용 빌드 (컴파일 시간 단축):
   bash scripts/setup_mixed_gpu.sh all --secondary-archs 89
   # 예: 단일 바이너리에 여러 보조 아키텍처 포함:
   bash scripts/setup_mixed_gpu.sh all --secondary-archs "80;86;89"
   ```
   빌드 후 큐빈 검증:
   ```bash
   bash scripts/check_mixed_gpu_env.sh --basalt-bin "$BASALT_ROOT/src/bin/basalt" --expect-archs auto
   ```
4. **`docker/.env` 설정** (중립 변수명 지원, 기존 `GPU_BLACKWELL` / `GPU_AMPERE`도 그대로 호환):
   ```bash
   GPU_PRIMARY=GPU-replace-with-your-primary-blackwell-uuid
   GPU_SECONDARY=GPU-replace-with-your-secondary-gpu-uuid
   # 3-GPU 구성 시 선택 항목:
   # GPU_TERTIARY=GPU-replace-with-your-tertiary-gpu-uuid
   BASALT_ROOT=/path/to/basalt-v0.10
   BASALT_CONFIG=/configs/unified_router.json
   ```
5. **카드 수에 맞는 Compose 파일로 기동:**
   ```bash
   # 2-GPU 구성:
   docker compose --env-file docker/.env -f docker/compose.unified-router.yml up -d
   # 3-GPU 구성:
   docker compose --env-file docker/.env -f docker/compose.multi-gpu-3card.yml up -d
   ```

## 4. 비대칭 VRAM: `split_main_first` 대 `--gpu-share`

기본적으로 Muse Glimmer 1.5는 `split_main_first = true`로 동작하여 빠른 Blackwell 메인 카드를 먼저 채운 뒤 남는 레이어만 보조 카드로 넘깁니다. 카드 0에 디스플레이·보조 여유 메모리를 따로 남겨 두고 싶을 때처럼 명시적 비율 조정이 필요한 경우에만 `--gpu-share`를 지정하세요.

```bash
python3 scripts/mixed_gpu_planner.py --preset 5080+3060+3060 --gpu-share 15,11,11 --emit-config > "$BASALT_ROOT/configs/unified_router_3gpu.json"
```

## 5. 관련 문서

- 문제 해결 및 PCIe x4 슬롯 안내: [04-troubleshooting-and-faq.md](04-troubleshooting-and-faq.md)
- 기준 실측 표 (`5070 + 3060`): [ALL_MODELS_RTX5070_RTX3060.ko.md](../../benchmarks/ALL_MODELS_RTX5070_RTX3060.ko.md)
