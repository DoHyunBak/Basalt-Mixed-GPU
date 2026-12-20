# Qwen4-35B-A3B 세팅 가이드 (`basalt` Expert-Tier PEER 및 Solo, `sm_120 + sm_86`)

**언어:** [English](GUIDE.md) | 한국어 | [일본어 (JA)](GUIDE.ja.md)

**RTX 5070 12GB (`sm_120`) + RTX 3060 12GB (`sm_86`)** 환경에서 **Qwen4-35B-A3B NVFP4**(35B MoE, `32.02 GiB`)를 **512K KV 풀, 최대 5슬롯 병렬**(`16K` 웜 합산 **`338.1 t/s`**, NIAH **`135/135`**)로 실운용한 전체 설정입니다.

## 1. 검증된 모델 팩 및 SHA-256

| 별칭 | Hugging Face 저장소 | 파일명 | 크기 | SHA-256 |
| --- | --- | --- | ---: | --- |
| `Qwen4-official` | `jesdga/Qwen4-35B-A3B-Basalt` | `Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` |
| `Qwen4-swift` | `ukisai/Swift-Qwen4-35B-A3B-Basalt` | `Swift-Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052` |
| `Qwen4-uncensored` | `nokeepai/Qwen4-35B-A3B-Unbound-Basalt` | `Qwen4-35B-A3B-Unbound-NVFP4.basalt` | 32.02 GiB | `bbb7b9e60006ad5665f79d268019fb1d3bb7ec97ab38c3025a12c9ebab294c82` |
| `Qwen4-cybersecurity` (이력) | `johnlockejrr/Qwen4-35B-A3B-Cyber-Basalt` | `Qwen4-35B-A3B-Cyber.basalt` | 32.02 GiB | `e78d840e3e3775e1b1b0ba2b68ca42b0e8fb5a298fd383906d6fccce89b86479` |

## 2. 실제 적용한 세부 설정

단일 모델 5슬롯 설정: [config.example.json](config.example.json)
다중 별칭 라우터 설정(`max-loaded-models: 1`, 3종 전환): [config.multi-profile.example.json](config.multi-profile.example.json)

| 항목 | 설정값 | 이유 |
| --- | --- | --- |
| 빌드 옵션 | `-DBASALT_MODELS="museglimmer;qwen4exp" -DPEER_AMPERE=ON` | Ampere `sm_86` Expert-Tier PEER 커널 활성화 |
| `gpu` / `gpu-mode` | `"0,1"` / `"peer"` (Solo는 `"0"`) | `CUDA_DEVICE_ORDER=PCI_BUS_ID`로 5070을 GPU 0으로 고정 |
| `kv` / `max-context` | `"int8"` / `524288` | 동시 슬롯 공유 `512K` KV 풀 |
| `server.parallel` | `5` | `qwen4exp`는 `--max-running 1` 대신 고정 슬롯(`--batch` / `parallel`) 사용 |
| `engine.ple-io` | `"direct"` | N-gram/PLE 테이블 메모리 점유 억제 |
| `engine.resident-experts` | `true` (`ulimits.memlock: -1`) | 전문가 약 14~18 GiB를 RAM에 고정해 `228.5 t/s` 속도 확보 |
| `vram-reserve-mib` / `peer-reserve-mib` / `ram-reserve-mib` | `384` / `2048` / `6144` | 3060 보조 AI 약 2 GiB와 호스트 RAM 여유 공간 보존 |
| `vision` / `script-filter` | `"dynamic"` / `"auto"` | 비전 타워는 호스트 RAM 고정 상주 |
| `Qwen4-uncensored` 샘플링 | `temp 0.6`, `top-p 0.95`, `top-k 20`, `min-p 0.05`, `reasoning-budget-tokens 5000` | 검증된 Unbound 샘플링 값 |

## 3. 실전 튜닝 주의사항

- **동시 활성 KV 상한 (`~400K` 이내):** `30.6 GiB` RAM 기준 `512K` 풀에서 5슬롯 합산 활성 KV가 `~400K`를 넘으면 퇴거 지연이 급증합니다(`200K x 5` 웨이브에서 관측).
- **`btop`의 `Available`과 `Free`:** `resident-experts: true`에서는 페이지 캐시 때문에 `Free`가 작아 보여도 실제 여유는 `Available`(5슬롯 스윕 최소 `6,599 MiB`)로 확인합니다.
- **Solo 대 PEER 선택:** RTX 3060을 TTS·이미지 생성에 완전히 양보하려면 Solo(`gpu: "0"`, `197.3~220.0 t/s`)를, 동시 처리량을 극대화하려면 PEER(3슬롯 콜드 합산 `+58.3%`, 5슬롯 웜 합산 `338.1 t/s`)를 씁니다.

## 4. 기동 명령 (저장소 루트 기준)

```bash
cp engines/basalt-v0.10/models/qwen4-35b-a3b/config.example.json "$BASALT_ROOT/configs/qwen4_peer_5slot.json"
docker compose --env-file docker/.env -f docker/compose.qwen4-peer.yml up -d
```

전체 모델 비교표: [ALL_MODELS_RTX5070_RTX3060.ko.md](../../../../benchmarks/ALL_MODELS_RTX5070_RTX3060.ko.md).
