# 03. 듀얼 12GB GPU를 안전하게 약 11 GiB까지 활용하기

RTX 5070(`12,227 MiB`)과 RTX 3060(`12,288 MiB`)은 합계 약 `24.5 GiB` VRAM을 제공합니다. 이 문서는 `basalt v0.10.0`의 `--gpu-mode split` 메모리 예산 계산 방식과 OOM 없이 `kv-pool=full`로 **768K 컨텍스트(`786,432`)**를 올리는 방법을 설명합니다.

**언어:** [English](../03-vram-11g-tuning.md) | 한국어 | [일본어 (JA)](../ja/03-vram-11g-tuning.md)

## 시스템 RAM이 여유롭게 남는 이유 (대형 MoE 모델과 비교)

30B급 MoE 팩(약 32 GiB)은 전문가 가중치를 호스트 RAM(`resident-experts`)에 일부 올립니다. 반면 Muse Glimmer 1.5 30B NVFP4 + DFlash-2는 밀집 모델 **16.33 GiB**(본체 `14.59 GiB` + 드래프터 `1.74 GiB`)이므로 **가중치와 KV 캐시 100%가 듀얼 12GB VRAM 안에 들어가며 RAM 오프로드는 0바이트**입니다.

## `split.cpp`가 각 카드 VRAM을 계산하는 방식

`src/models/museglimmer/split.cpp`는 아래 항목을 기준으로 분할 위치를 정합니다.

- **`main_fixed_bytes` (카드 0):** 임베딩, 최종 노름, LM 헤드, DFlash-2 드래프터 가중치, 세션별 고정 버퍼, 그리고 **`vision_room`**(`"vision": "dynamic"`일 때 약 800 MiB).
- **`card_fixed_bytes` (모든 카드):** 프리필 작업 공간, 회전 위치 테이블, cuBLAS 버퍼, `kCardSlack`, 슬롯별 CUDA 그래프 메모리(`kSessionGraphs`).
- **`main_reserve`:** `engine.vram-reserve-mib` 값으로 제어합니다.
- **`kv-pool: "full"`:** 시작 시점에 KV 풀을 미리 확보해 긴 프리필 중에도 피크 VRAM이 거의 변하지 않게 만듭니다.

## `vision=dynamic` 상태에서 512K `fp8`/`int8`이 거부된 이유

`vram-reserve-mib=256`과 `vision=dynamic`을 켠 상태에서 카드 1(RTX 3060, 레이어 19-51)의 고정 할당 후 남은 여유 공간은 `11.0 GiB`였습니다.

| 설정 시도 | 결과 | 엔진 사유 |
| --- | --- | --- |
| `int8`, `512K`, `reserve=256`, `vision=dynamic` | 건너뜀 | GPU 1 필요 `11.6 GiB`, 여유 `11.0 GiB` |
| `fp8`, `512K`, `reserve=256`, `vision=dynamic` | 건너뜀 | GPU 1 필요 `11.5 GiB`, 여유 `11.0 GiB` |
| `nvfp4`, `512K`, `reserve=512`, `vision=dynamic` | 통과 | 유휴 `10,280 / 10,401 MiB`, 6K 프리필 정상 (`7.92 s`) |
| **`nvfp4`, `768K`, `reserve=256`, `vision=dynamic`** | **통과** | **유휴 `10,632 / 10,957 MiB`, 15.7K 프리필 정상 (`19.69 s`)** |

## 실측 프리필 여유 공간 (768K, `nvfp4`, `kv-pool=full`)

| 카드 | 유휴 사용량 | 피크 사용량 (15,773토큰 프리필) | 증가 폭 | 유휴 잔여 여유 |
| --- | ---: | ---: | ---: | ---: |
| RTX 5070 (`12,227 MiB`) | 10,632 MiB | 10,638 MiB | +6 MiB | 1,143 MiB |
| RTX 3060 (`12,288 MiB`) | 10,957 MiB | 10,973 MiB | +16 MiB | 955 MiB |

`kv-pool=full`로 풀을 미리 확보하고 타일 프리필 버퍼 크기가 고정되어 있어, 15.7K 토큰 프리필에서도 GPU 0은 **+6 MiB**, GPU 1은 **+16 MiB**만 늘었습니다.

## 선택 조정 항목

- **`fp8` 또는 `int8` KV 정밀도가 필요한 경우:** `"vision": "off"`로 카드 0의 `vision_room`을 회수하거나 `"max-context"`를 `512K` 미만으로 낮추고 `"gpu-share"`를 조정합니다.
- **데스크톱 화면을 함께 쓰는 경우:** `"vram-reserve-mib": 256` 이상을 유지하고, 헤드리스 환경에서 더 낮추기 전에 `benchmarks/stream_bench.py --nvidia-smi`로 `4K..256K` 피크 VRAM을 먼저 확인하세요.
