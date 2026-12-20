# Basalt-Mixed-GPU

**언어:** [English](README.md) | 한국어 | [일본어 (JA)](README.ja.md)

`basalt`에서 **Blackwell(`sm_120`) + Ampere(`sm_86`)** 혼합 아키텍처 듀얼 GPU(검증 환경: **RTX 5070 12GB + RTX 3060 12GB**)로 최신 FP4/BF16 모델을 구동하기 위한 패치 생성기, CUDA/PTX 보조 커널, 11GB 극한 VRAM 튜닝 가이드 및 벤치마크 모음입니다.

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

상세 결과와 `basalt serve` 실추론 확인 기록: [rtx5070-12g_rtx3060-12g.md](engines/basalt-v0.10/models/muse-glimmer-1.5/benchmarks/rtx5070-12g_rtx3060-12g.md)

## 저장소 구성

- [docs/ko/01-why-50xx-30xx-fails.md](docs/ko/01-why-50xx-30xx-fails.md) - 혼합 아키텍처 분할 실패 원인 7가지와 해결책
- [docs/ko/02-ampere-bf16-mma.md](docs/ko/02-ampere-bf16-mma.md) - 레지스터 스필 분석과 Ampere BF16 `m16n8k16` MMA 설계
- [docs/ko/03-vram-11g-tuning.md](docs/ko/03-vram-11g-tuning.md) - 듀얼 12GB VRAM 산정식, `kv-pool=full`, 비전 예약, `768K` 튜닝
- `engines/basalt-v0.10/UPSTREAM_PIN.json` - 원본 저장소, 태그, 커밋, CUDA 버전 고정 정보
- `engines/basalt-v0.10/models/muse-glimmer-1.5/` - 패치 스크립트, 단위 테스트, 예시 설정, [GUIDE.ko.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ko.md), 벤치마크
- `benchmarks/stream_bench.py` - OpenAI 호환 SSE 스트리밍 벤치마크 도구
- `scripts/audit_public_sanitization.py` - 공개 푸시 전 민감정보 누출 차단 스캐너

## 빠른 시작 (5단계)

1. 셸에 GPU UUID 환경변수를 등록합니다 (숫자 인덱스 고정 금지).
   ```bash
   export GPU_BLACKWELL="GPU-your-blackwell-uuid"
   export GPU_AMPERE="GPU-your-ampere-uuid"
   ```
2. 고정 커밋으로 원본 `basalt`를 내려받습니다.
   ```bash
   git clone https://github.com/jesdga/basalt.git "$HOME/basalt-v0.10/src"
   git -C "$HOME/basalt-v0.10/src" checkout a4cfc94f798402d9895a55a68fdd3fafcc6ec429
   ```
3. 패치 앵커를 사전 점검한 뒤 멱등 적용합니다.
   ```bash
   PATCH="engines/basalt-v0.10/models/muse-glimmer-1.5/patch_basalt_v10_muse_ampere.py"
   python3 "$PATCH" --src "$HOME/basalt-v0.10/src" --check
   python3 "$PATCH" --src "$HOME/basalt-v0.10/src" --apply
   ```
4. CUDA 13 컨테이너에서 `-DSPLIT_AMPERE=ON -DPEER_AMPERE=ON` 옵션으로 오프라인 빌드합니다. 상세 명령은 [GUIDE.ko.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ko.md)를 참고하세요.
5. `basalt-bench`, `basalt serve`, 또는 `python3 benchmarks/stream_bench.py --base-url http://127.0.0.1:18990`으로 성능을 측정합니다.

## 라이선스 및 출처

이 저장소는 [MIT 라이선스](LICENSE)로 배포됩니다. 원본 `basalt`(MIT) 및 모델 출처 고지는 [NOTICE.md](NOTICE.md)를 참고하세요.
