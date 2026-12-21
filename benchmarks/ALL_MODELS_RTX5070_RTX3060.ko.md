# 전체 시도 모델 및 벤치마크 속도 총정리 (RTX 5070 12GB + RTX 3060 12GB)

**언어:** [English](ALL_MODELS_RTX5070_RTX3060.md) | 한국어 | [일본어 (JA)](ALL_MODELS_RTX5070_RTX3060.ja.md)

**NVIDIA GeForce RTX 5070 (`12,227 MiB`, `sm_120`) + RTX 3060 (`12,288 MiB`, `sm_86`)** 듀얼 GPU(호스트 RAM `30.6 GiB`, CUDA 13.0 컨테이너)에서 실제로 시도·측정한 모든 모델, 엔진, OOM 경계, 성공 속도를 추정치 없이 원문 그대로 정리한 자료입니다.

## 1. 한눈에 보는 모델·엔진 선택표

| 모델 및 엔진 | 모드 | 검증 최대 컨텍스트 | 대표 실측 속도 | 호스트 RAM 오프로드 | 상태 / 가이드 |
| --- | --- | ---: | --- | --- | --- |
| **Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` 패치)** | `split` (`sm_120 + sm_86`) | **768K** (`786,432`) | `pp4096 828 t/s`, `tg struct 158 t/s`, `tg conv 32 t/s`, `T=1 26.8 t/s` | **0 B** (VRAM 100%) | 현행 주력 ([GUIDE](../engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ko.md)) |
| **Qwen4-35B-A3B NVFP4 (`basalt`, Expert-Tier)** | `peer` (5슬롯) | **512K** 풀 (슬롯당 `200K` 검증) | `4K 219 t/s`, `48K 228.5 t/s`, `120K 225.7 t/s`, 5슬롯 웜 합산 **`338.1 t/s`** | 전문가 약 14~18 GiB | 현행 병렬 ([GUIDE](../engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ko.md)) |
| **Qwen4-35B-A3B NVFP4 (`basalt`, 5070 단독)** | `solo` | **512K** | `4K 220.0 t/s`, `48K 203.7 t/s`, `120K 197.3 t/s`, `480K 141.1 t/s` | 전문가 약 14~18 GiB | 보조 AI 양보용 ([GUIDE](../engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ko.md)) |
| **Inkling-2-Mini NVFP4 (`basalt`, 5070 단독)** | `solo` | 약 60K 목표 | 검토 완료 (`int8` / `fp8`) | 없음 | 보류 ([GUIDE](../engines/basalt-v0.10/models/inkling-2-mini/GUIDE.ko.md)) |
| **Qwen4-35B-A3B UD-IQ4_XS (GGUF / Strata)** | 듀얼 GPU | **1M** (`1,048,576`) | `4K 109.6 t/s`, `120K 95.3 t/s`, `1M 17.9 t/s` | 있음 | 퇴역 (Basalt 대비 2배 느림) |
| **Muse Glimmer 1.5 30B INT4-Q4_K (`llama.cpp` CUDA)** | `split-mode layer 9,9` | `128K q8_0` (비전 ON) / `256K q4_0` (비전 OFF) | 적재 한계 검증 완료; `448K`는 `q8_0`/`q4_0` 모두 OOM | 없음 | 대체 ([GUIDE](../engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.ko.md)) |
| **InVRAM 12GB-1M (`.g8d`, 약 2.5 bpw)** | 단일 GPU | 1M (표기값) | 배포 전 제외 | - | 제외 (4비트 하한 미달) |

## 2. 검증 완료 모델 팩 및 SHA-256 목록

| 계열 | Hugging Face 저장소 | 파일명 | 크기 | SHA-256 |
| --- | --- | --- | ---: | --- |
| Muse Glimmer 1.5 (공식) | `jesdga/Muse-Glimmer-1.5-Basalt` | `Muse-Glimmer-1.5-30B-NVFP4.basalt` | 17.98 GiB | `81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e` |
| Muse Glimmer 1.5 (무검열) | `pfrdn/Muse-Glimmer-1.5-30B-NVFP4-Uncensored-Basalt` | `Muse-Glimmer-1.5-30B-NVFP4-Uncensored.basalt` | 17.982 GiB | `4cdbe76038ec152c90b0c27214aa3a79970500ea32f98437c18c88ef2c134efc` |
| Qwen4-35B-A3B (공식) | `jesdga/Qwen4-35B-A3B-Basalt` | `Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` |
| Qwen4-35B-A3B (Swift) | `ukisai/Swift-Qwen4-35B-A3B-Basalt` | `Swift-Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052` |
| Qwen4-35B-A3B (Unbound) | `nokeepai/Qwen4-35B-A3B-Unbound-Basalt` | `Qwen4-35B-A3B-Unbound-NVFP4.basalt` | 32.02 GiB | `bbb7b9e60006ad5665f79d268019fb1d3bb7ec97ab38c3025a12c9ebab294c82` |
| Inkling-2-Mini (공식) | `jesdga/Inkling-2-Mini-Basalt` | `Inkling-2-Mini-NVFP4-MX8.basalt` | 19.61 GB | `28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99` |
| Muse Glimmer 1.5 (GGUF) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15.69 GB | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| Muse Glimmer DFlash-2 (GGUF) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.88 GB | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| Muse Glimmer mmproj (GGUF) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1.66 GB | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |

참고: `Inkling-2-Mini`와 `Qwen4-35B-A3B-Cyber`는 다중 모델 팩 검증 과정에서 함께 검토했으며 이후 주력인 `Muse Glimmer 1.5`와 `Qwen4-35B-A3B` 중심으로 정리했습니다.

## 3. Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` `a4cfc94f79` 패치 분할)

| 항목 | 단순 스칼라 FMA | BF16 MMA + T=1 GEMV | 향상 폭 / 비고 |
| --- | ---: | ---: | --- |
| DFlash-2 검증 (`T=16`) | 984.42 ms / 윈도 | 85.82 ms / 윈도 | **11.5배 단축** |
| `T=1` 디코드 (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | **2.0배 향상** |
| 그리디 일치 (`--spec 0` 대 `--spec 16`) | - | 16 / 16 완전 일치 | 검증 완료 |
| `basalt-bench` `pp4096` / `pp16384` / `pp65536` | - | **828 / 827 / 686 t/s** | 준비 시간 6초 |
| `basalt-bench` `tg conv` / `struct` / `prose` | - | **32 / 158 / 23 t/s** | 수락률 12.9% / 95.0% / 7.9% |
| 실서버 `basalt serve` (한국어 + 파이썬) | - | 18.6 tok/s (219토큰 / 11.79초) | 추론 토큰 포함 |
| 극한 `768K` (`nvfp4`, `kv-pool=full`, `reserve=256`) | - | 유휴 `10,632 / 10,957 MiB` | 15,773토큰 피크 `10,638 / 10,973 MiB` (`19.69 s`) |

## 4. Qwen4-35B-A3B NVFP4 (`basalt` PEER 대 Solo 대 GGUF Strata, 4K~480K)

| 구간 | Strata GGUF (`UD-IQ4_XS`) TTFT / Prefill / Decode | Basalt 5070 Solo TTFT / Prefill / Decode | Basalt 5070+3060 PEER TTFT / Prefill / Decode | PEER 대 Strata |
| --- | --- | --- | --- | --- |
| `4K` | 1.91s / 2,224.8 / **109.6 t/s** | 0.63s / 6,877.4 / **220.0 t/s** | 0.67s / 6,354.5 / **219.0 t/s** | 프리필 2.86배 / **디코드 2.00배** |
| `48K` | 12.64s / 3,985.5 / **101.5 t/s** | 4.16s / 12,189.7 / **203.7 t/s** | 4.62s / 11,115.9 / **228.5 t/s** | 프리필 2.79배 / **디코드 2.25배** |
| `120K` | 32.63s / 3,763.2 / **95.3 t/s** | 10.76s / 11,574.0 / **197.3 t/s** | 11.25s / 11,062.3 / **225.7 t/s** | 프리필 2.94배 / **디코드 2.37배** |
| `256K` | - | 25.69s / 10,491.0 / **164.1 t/s** | 27.08s / 10,148.0 / **192.6 t/s** | NIAH 6/6 통과 |
| `384K` | - | 42.68s / 9,541.6 / **144.4 t/s** | 44.97s / 9,065.9 / **153.5 t/s** | NIAH 6/6 통과 |
| `480K` | - | 72.63s / 7,013.0 / **141.1 t/s** | 119.85s / 4,256.7 / **145.0 t/s** | NIAH 6/6 통과 |

Strata GGUF 컨텍스트 한계 탐색(`128K`~`1M` 전원 통과): `128K` `102.0 t/s`(`2.10s`), `192K` `92.7 t/s`, `256K` `90.8 t/s`, `384K` `44.5 t/s`, `512K` `42.9 t/s`, `768K` `29.7 t/s`, `1M` `17.9 t/s`(`7.30s` TTFT, RAM 여유 `6,678 MiB`).

## 5. Qwen4-35B-A3B 1~5슬롯 병렬 확장 (`basalt` PEER, 200K 웨이브)

| 구성 | 1스트림 기준 | 16K 웜 합산 (스트림당) | 48K 웜 합산 (스트림당) | 120K 웜 합산 (스트림당) | NIAH | 최대 VRAM (5070 / 3060) | 최소 RAM 여유 |
| --- | ---: | ---: | ---: | ---: | :---: | --- | ---: |
| PEER 1슬롯 | 223.8 t/s | 187.5 (187.5) | 186.1 (186.0) | 191.3 (191.3) | 11/11 | 11,280 / 9,944 MiB | 6,155 MiB |
| PEER 2슬롯 | 219.3 t/s | 256.8 (134.9) | 271.3 (139.3) | 249.8 (133.2) | 19/19 | 11,284 / 9,904 MiB | 6,404 MiB |
| PEER 3슬롯 | 171.5 t/s | 222.2 (98.3) | 317.4 (107.2) | 71.6 (61.1) | 27/27 | 11,282 / 9,908 MiB | 6,069 MiB |
| PEER 4슬롯 | 214.6 t/s | 336.2 (87.7) | 294.3 (79.5) | 191.4 (52.8) | 35/35 | 11,292 / 9,906 MiB | 6,108 MiB |
| **PEER 5슬롯** | **228.2 t/s** | **338.1 (75.2)** | **286.2 (64.0)** | **205.2 (42.4)** | **43/43** | 11,296 / 9,906 MiB | 6,599 MiB |

- 1~5슬롯 합계 NIAH: **`135 / 135` (100%)**, 보조 AI 오류 `0건`.
- `512K` KV 풀에서는 동시 활성 KV 합계를 **`~400K` 이내**로 유지해야 KV 퇴거 지연(`200K x 5` 웨이브 `8.6 / 12.0 t/s`)을 피할 수 있습니다.
- 3슬롯 A/B (`Solo` 대 `PEER`): 콜드 합산 디코드가 `147.1 t/s`에서 `232.9 t/s`로 향상되었습니다.
- 프리픽스 캐시 RAG 웜 턴: Solo `6.73s -> 0.518s` (**-92.3%** TTFT), PEER `6.925s -> 0.406s` (**-94.1%** TTFT).
- 장문 `440K` 비교: Solo `51.863s / 122.3 t/s`, PEER `71.154s / 157.7 t/s`.

## 6. Muse Glimmer 1.5 (`llama.cpp` CUDA `sm_86;120a` GGUF) 적재 한계 기록

| 시도 | 컨텍스트 / KV | 분할 비율 | 비전 | 3060 보조 AI | 결과 |
| --- | --- | --- | --- | --- | --- |
| 1 | `256K` | `11,7` | ON | 4종 실행 (`6,255 MiB`) | GPU 1 OOM (필요 `5,655.68 MiB`, 여유 `5,658 MiB`) |
| 2 | `256K` | `9,9` | ON | 3종 실행 (TTS 제외) | `dflash` GPU 1 OOM (`526.56 / 465.41 MiB`) |
| **3** | **`128K q8_0`** | **`9,9`** | **ON** | **0종 (중지)** | **통과 (`11,344 / 10,547 MiB`, 합계 `21,891 MiB`)** |
| 4 | `448K q8_0` | `9,9` | OFF | 0종 (중지) | GPU 0 OOM (`878.87 MiB`, `dflash` 적재 실패) |
| 5 | `448K q4_0` | `9,9` | OFF | 0종 (중지) | GPU 1 OOM (`526.56 / 465.41 MiB`) |
| 6 | `256K q4_0` | `9,9` | OFF | 0종 (중지 / CPU) | 목표 프로필 (`128K q8_0` 대비 KV `1.06배`) |

결론: 패치된 `basalt v0.10.0`(`768K`, `nvfp4`, `vision=dynamic`, `10.63 / 10.96 GiB`)이 `llama.cpp` GGUF 한계 대비 **3배 긴 컨텍스트**와 동적 비전을 동시에 확보했습니다.

### Basalt v0.10.0 (`build a4cfc94f79`, 175W) 통합 `basalt-bench` 실측 스냅샷

| 시나리오 | 크기 | 준비 / 소요 | `pp4096` (wall) | `pp16384` (wall) | `tg conv` (수락 / 길이) | `tg struct` (수락 / 길이) | `tg prose` (수락 / 길이) |
| --- | ---: | --- | ---: | ---: | --- | --- | --- |
| `Qwen4-35B-A3B` PEER (`5070+3060`) | 32.02 GiB | 18초 / 47초 | **7,718** (6,661) | **12,867** (11,239) | **263** (`60.0%` / `2.74`) | **594** (`93.4%` / `6.91`) | **227** (`51.9%` / `2.33`) |
| `Qwen4-35B-A3B` Solo (`5070`) | 32.02 GiB | 13초 / 39초 | **7,747** (7,074) | **12,887** (12,114) | **247** (`52.6%` / `2.46`) | **612** (`92.7%` / `6.92`) | **226** (`48.4%` / `2.06`) |
| `Muse Glimmer 1.5 30B` `SPLIT_AMPERE` | 17.98 GiB | 6초 / 150초 | **894** (885) | **891** (888) | **33** (`12.5%` / `14.87`) | **165** (`93.2%` / `14.89`) | **25** (`8.2%` / `14.93`) |
| `Gemma-4-12B-it-F8` Solo (`5070`) | 13.40 GiB | 3초 | - | - | - | - | `blk.47.ffn_gate` OOM (단일 12 GB FP8 한계) |

## 7. 보조 AI 공존 VRAM 실측 (GPU 대 CPU 전용 오버라이드)

| 서비스 | 모델 | RTX 3060 VRAM (GPU 모드) | Qwen4 PEER 동시 경합 지연 | CPU 전용 VRAM |
| --- | --- | ---: | --- | ---: |
| Embed | `embeddinggemma-2-Q8_0.gguf` | 760 MiB | 평균 6.5 ms (`0` 오류) | **0 MiB** |
| STT | `whisper-server` | 888 MiB | - | **0 MiB** |
| Rerank | `mmarco` | 350 MiB | 평균 4.9 ms (`0` 오류) | **0 MiB** |
| TTS (대형) | `Qwen3-TTS-12Hz-1.7B` (`bf16`) | 4,232 MiB | 온디맨드 | **0 MiB** (CPU TTS) |

대형 `Qwen3-TTS` 제외 3종 합계는 **`1,998 MiB`**로 Qwen4-35B-A3B PEER와 안정적으로 공존합니다. **Muse Glimmer 1.5 `768K`**를 상시 운용할 때는 보조 AI를 CPU 전용(`0 MiB` VRAM)으로 돌려 듀얼 12GB 전체(`24.5 GiB`)를 LLM에 몰아줍니다.
