# Basalt-Mixed-GPU

**언어:** [English](README.md) | 한국어 | [일본어 (JA)](README.ja.md)

`basalt`에서 **Blackwell(`sm_120`) + Ampere(`sm_86`)** 혼합 아키텍처 듀얼 GPU(검증 환경: **RTX 5070 12GB + RTX 3060 12GB**)로 최신 FP4/BF16 모델을 구동하기 위한 패치 생성기, CUDA/PTX 보조 커널, 11GB 극한 VRAM 튜닝 가이드 및 벤치마크 모음입니다.

> **하드웨어 참고 (일반 메인보드 PCIe x4 슬롯 및 RTX 3060의 본래 역할):** 이 세팅은 듀얼 x16 워크스테이션 보드가 아니라, 보조 카드(RTX 3060 12GB)가 칩셋 경유 **PCIe x4 슬롯**에 꽂히는 **일반 소비자용 메인보드**를 전제로 구성했습니다. x4 대역폭 제약이 있는 환경에서 RTX 3060에 메인 LLM 가중치를 올려 분할·피어 구동하는 작업은 **어디까지 가능한지 확인하는 실험적 시도**에 가깝습니다. 실제 일상 운용에서 RTX 3060 12GB의 가장 중요하고 병목 없는 핵심 역할은 **독립 서브 모델(임베딩, STT, TTS, 리랭커, 비전·OCR, 이미지 생성)**을 전담시켜 x16 메인 GPU를 주 LLM에 온전히 비워 두는 것입니다 (서브 모델 풀세팅은 연관 저장소 [Support-3060-GPU](https://github.com/DoHyunBak/Support-3060-GPU) 참고).

## 실물 테스트 시스템 (RTX 5070 12GB + RTX 3060 12GB)

**정면 구성 (상단: RTX 5070 12GB · 하단: RTX 3060 12GB)**

![RTX 5070 12GB + RTX 3060 12GB 정면 사진](assets/rig-5070-3060-front.jpg)

*공개 전 모든 사진의 EXIF·GPS·카메라 메타데이터를 완전히 제거하고 감사 스캐너로 검증했습니다.*

## 이 저장소가 해결하는 문제

원본 `basalt v0.10.0`은 Blackwell(`sm_120`) 전용 TMA(`cp.async.bulk.tensor`)와 FP4 텐서 코어를 전제로 동작합니다. 여기에 Ampere(`sm_86`, 예: RTX 3060 12GB) 카드를 `--gpu-mode split`으로 묶으면 아키텍처 거부, CMake 컴파일 플래그 누락, occupancy 조회 장치 불일치, DFlash-2 탭 이벤트 미생성, `sm_120` 전용 커널 크래시가 연쇄적으로 발생합니다.

이 저장소는 원본 소스나 모델 바이너리를 재배포하지 않고, 결정론적 패치 스크립트와 독립 Ampere 커널, 설정 예시, 문서 및 벤치마크 도구만 제공합니다.

## 분할 구조

```text
카드 0: Blackwell (sm_120, 예: RTX 5070 12GB)
  - 임베딩, 최종 정규화, LM 헤드
  - DFlash-2 투기적 드래프터 (5레이어, 블록 크기 16)
  - 동적 비전 예약 공간
  - 레이어 0-18: 네이티브 Blackwell FP4 + TMA 프리필 어텐션
        |
        |  PCIe 경계 활성값 및 l0_attn_norm_ 복사
        v
카드 1: Ampere (sm_86, 예: RTX 3060 12GB)
  - 레이어 19-51:
      * T == 1 디코드: 배리어 없는 병합 uint4 NVFP4-planes x BF16 GEMV
      * T >= 2 검증: BF16 텐서 코어 mma.sync.aligned.m16n8k16 (4워프, 블록당 64행)
      * 프리필: NVFP4 -> BF16 타일 cuBLAS + 비-TMA FP16 FlashAttention-2
```

## 검증된 측정 결과 (RTX 5070 12GB + RTX 3060 12GB)

고정 커밋 `basalt v0.10.0` (`a4cfc94f79`), `Muse-Glimmer-1.5-30B-NVFP4.basalt`, CUDA 13.0, `--gpu-mode split`, `--kv nvfp4` 기준 측정값입니다.

### 커널 최적화 전후 비교 (512K 컨텍스트)

| 항목 | 단순 스칼라 FMA | BF16 MMA + T=1 GEMV | 향상 폭 |
| --- | ---: | ---: | ---: |
| DFlash-2 검증 (`T=16`) | 984.42 ms / 윈도 | 85.82 ms / 윈도 | 11.5배 |
| `T=1` 디코드 (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | 2.0배 |
| 그리디 정합성 (`--spec 0` 대 `--spec 16`) | - | 16 / 16 완전 일치 | 검증 완료 |

### `basalt-bench` 결과 (512K, `--kv nvfp4`, 준비 시간 6초)

| 테스트 | 처리량 (t/s) | 드래프트 수락률 (%) | 평균 드래프트 길이 |
| --- | ---: | ---: | ---: |
| `pp4096` | 828 | - | - |
| `pp16384` | 827 | - | - |
| `pp65536` | 686 | - | - |
| `tg conv` | 32 | 12.9 | 14.84 |
| `tg struct` | 158 | 95.0 | 14.89 |
| `tg prose` | 23 | 7.9 | 14.90 |

### 듀얼 12GB 극한 튜닝 (768K, `kv-pool=full`, `vram-reserve-mib=256`, `vision=dynamic`)

| 카드 | 유휴 VRAM | 피크 VRAM (15,773토큰 프리필) | 유휴 여유 메모리 |
| --- | ---: | ---: | ---: |
| RTX 5070 (12,227 MiB) | 10,632 MiB | 10,638 MiB (+6 MiB) | 1,143 MiB |
| RTX 3060 (12,288 MiB) | 10,957 MiB | 10,973 MiB (+16 MiB) | 955 MiB |

상세 결과: [ALL_MODELS_RTX5070_RTX3060.ko.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.ko.md) 및 [rtx5070-12g_rtx3060-12g.md](engines/basalt-v0.10/models/muse-glimmer-1.5/benchmarks/rtx5070-12g_rtx3060-12g.md)

## RTX 5070 12GB + RTX 3060 12GB에서 시도한 전체 모델 요약

| 모델 및 엔진 | 모드 | 최대 컨텍스트 | 대표 실측 속도 | 호스트 RAM 오프로드 | 세팅 가이드 |
| --- | --- | ---: | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` 패치) | `split` | **768K** | `pp4096 828 t/s`, `tg struct 158 t/s`, `T=1 26.8 t/s` | **0 B** | [GUIDE.ko.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ko.md) |
| Qwen4-35B-A3B NVFP4 (`basalt`, 5슬롯) | `peer` | **512K** 풀 | `48K 228.5 t/s`, `120K 225.7 t/s`, 웜 합산 **`338.1 t/s`** | 약 14~18 GiB | [GUIDE.ko.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ko.md) |
| Qwen4-35B-A3B NVFP4 (`basalt`, 5070 단독) | `solo` | **512K** | `4K 220.0 t/s`, `120K 197.3 t/s`, `480K 141.1 t/s` | 약 14~18 GiB | [GUIDE.ko.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ko.md) |
| Inkling-2-Mini NVFP4 (`basalt`, 5070 단독) | `solo` | 약 60K 목표 | 검증 후 보류 | 없음 | [GUIDE.ko.md](engines/basalt-v0.10/models/inkling-2-mini/GUIDE.ko.md) |
| Muse Glimmer 1.5 30B INT4 (`llama.cpp` CUDA) | `split 9,9` | `128K q8_0` / `256K q4_0` | `448K`는 `q8_0`/`q4_0` 모두 OOM | 없음 | [GUIDE.ko.md](engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.ko.md) |
| Qwen4-35B-A3B UD-IQ4_XS (GGUF / Strata) | 듀얼 GPU | **1M** | `4K 109.6 t/s`, `120K 95.3 t/s`, `1M 17.9 t/s` | 있음 | 퇴역 (총정리 참고) |

전체 SHA-256 목록, 1~5슬롯 확장 표, OOM 로그, 보조 AI 공존 실측: [ALL_MODELS_RTX5070_RTX3060.ko.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.ko.md)

## 저장소 구성

- `docker/` - `Dockerfile.cuda13-builder`, `.env.example`, `compose.muse-glimmer-split.yml`, `compose.qwen4-peer.yml`, `compose.aux-cpu.example.yml`
- `scripts/setup_mixed_gpu.sh` - 이미지 빌드, 고정 커밋 클론, 패치, 오프라인 CUDA 13 컴파일, 큐빈 검증, venv·설정 자동 준비
- [docs/ko/01-why-50xx-30xx-fails.md](docs/ko/01-why-50xx-30xx-fails.md) - 혼합 아키텍처 분할 실패 원인 7가지와 해결책
- [docs/ko/02-ampere-bf16-mma.md](docs/ko/02-ampere-bf16-mma.md) - 레지스터 스필 분석과 Ampere BF16 `m16n8k16` MMA 설계
- [docs/ko/03-vram-11g-tuning.md](docs/ko/03-vram-11g-tuning.md) - 듀얼 12GB VRAM 산정식, `kv-pool=full`, 비전 예약, `768K` 튜닝
- `engines/basalt-v0.10/UPSTREAM_PIN.json` - 원본 저장소, 태그, 커밋, CUDA 버전 고정 정보
- `engines/basalt-v0.10/models/muse-glimmer-1.5/` - 패치 스크립트, 단위 테스트, 예시 설정, [GUIDE.ko.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ko.md), 벤치마크
- `engines/basalt-v0.10/models/qwen4-35b-a3b/` - 5슬롯 PEER 설정, 다중 별칭 라우터 설정, [GUIDE.ko.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ko.md)
- `engines/basalt-v0.10/models/inkling-2-mini/` - 단독 설정 프로필 및 [GUIDE.ko.md](engines/basalt-v0.10/models/inkling-2-mini/GUIDE.ko.md)
- `engines/llama-cpp/models/muse-glimmer-1.5/` - 라우터 프리셋, 하드닝 Compose, [GUIDE.ko.md](engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.ko.md)
- [benchmarks/ALL_MODELS_RTX5070_RTX3060.ko.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.ko.md) - 전체 모델·SHA-256·OOM·벤치마크 총정리
- `benchmarks/stream_bench.py` - OpenAI 호환 SSE 스트리밍 벤치마크 도구
- `scripts/audit_public_sanitization.py` - 공개 푸시 전 개인정보·시크릿 누출 차단 스캐너

## 빠른 시작 (원커맨드 5070 + 3060 세팅)

1. `docker/.env.example`을 `docker/.env`로 복사해 `GPU_BLACKWELL`, `GPU_AMPERE` UUID와 `BASALT_ROOT`를 입력합니다.
2. 한 줄로 CUDA 13 이미지 빌드, 고정 커밋 클론·패치, `museglimmer`+`qwen4exp` 동시 오프라인 컴파일, `sm_120`/`sm_86` 큐빈 확인, venv·설정 시딩을 끝냅니다.
   ```bash
   bash scripts/setup_mixed_gpu.sh all
   ```
3. 모델 팩(`.basalt`)을 `$BASALT_ROOT/models/`에 넣습니다 (SHA-256은 [ALL_MODELS_RTX5070_RTX3060.ko.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.ko.md) 참고).
4. 원하는 스택을 `127.0.0.1:18990`으로 기동합니다.
   ```bash
   docker compose --env-file docker/.env -f docker/compose.muse-glimmer-split.yml up -d
   # 또는 5슬롯 Qwen4-35B-A3B PEER:
   docker compose --env-file docker/.env -f docker/compose.qwen4-peer.yml up -d
   ```
5. `python3 benchmarks/stream_bench.py --base-url http://127.0.0.1:18990`으로 속도를 측정합니다. 수동 단계별 설명은 [GUIDE.ko.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ko.md)를 참고하세요.

## 라이선스 및 출처

이 저장소는 [MIT 라이선스](LICENSE)로 배포됩니다. 원본 `basalt`(MIT) 및 모델 출처 고지는 [NOTICE.md](NOTICE.md)를 참고하세요.

저작권, 라이선스, 출처 표기 누락이나 개인정보 노출, 보안 취약점을 발견하신 분은 알려 주시면 정말 감사하겠습니다. 저작권·라이선스·출처 관련 제보는 GitHub 이슈로, 보안·개인정보 관련 제보는 저장소의 Security 탭(비공개 취약점 제보)으로 알려 주시면 신속히 확인해 수정하겠습니다. 자세한 내용은 [SECURITY.md](SECURITY.md)를 참고해 주세요.
