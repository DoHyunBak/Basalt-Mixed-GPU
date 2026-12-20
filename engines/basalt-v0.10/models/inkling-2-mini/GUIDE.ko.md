# Inkling-2-Mini 세팅 가이드 (`basalt`, RTX 5070 단독 `sm_120`)

**언어:** [English](GUIDE.md) | 한국어 | [일본어 (JA)](GUIDE.ja.md)

RTX 5070 12GB (`sm_120`, GPU 0)에서 검토했던 **Inkling-2-Mini** 설정 프로필입니다. 재현 참고용으로 기록해 두었으며, 최종 운용은 `Muse Glimmer 1.5`(`768K` 밀집 분할)와 `Qwen4-35B-A3B`(`512K` 5슬롯 PEER) 중심으로 확정했습니다.

## 1. 검증된 모델 팩 및 SHA-256

| 별칭 | Hugging Face 저장소 | 파일명 | 크기 | SHA-256 | KV |
| --- | --- | --- | ---: | --- | --- |
| `Inkling2-official` | `jesdga/Inkling-2-Mini-Basalt` | `Inkling-2-Mini-NVFP4-MX8.basalt` | 19.61 GB | `28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99` | `int8` |
| `Inkling2-uncensored` | `nokeepai/Inkling-2-Mini-Unbound-Basalt` | `Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt` | 19.73 GB | `4daef29325bae3dc8cb07d435204087855be0cfda78dc9ac7c7e317a10c7301c` | `fp8` |
| `Inkling2-cybersecurity` | `Saiko016/Inkling-2-Mini-Cyber-Basalt-v2` | `inkling-cyber-v2.basalt` | 17.70 GB | `4437752581b9594c3a20167492e53100ad496f76f4fd79a1bc6258d5ecb3cabd` | `fp8` |

## 2. 실제 프로필 값 ([config.example.json](config.example.json))

- **`gpu: "0"`:** `CUDA_DEVICE_ORDER=PCI_BUS_ID`로 컨테이너 GPU 0을 항상 RTX 5070(`sm_120`)에 고정합니다.
- **`kv`:** `Inkling2-official`은 `int8`, `Inkling2-uncensored`와 `Inkling2-cybersecurity`는 `fp8`.
- **샘플링 및 반복 가드:** `temperature: 0.6`, `top-p: 1.0`, `thinking-loop-tokens: 128`, `reasoning-budget-tokens: 8192`(공식) / `4096`(무검열·보안).
- **빌드 플래그:** 사용하려면 `scripts/setup_mixed_gpu.sh` 실행 시 `--models "museglimmer;qwen4exp;inkling2"`를 지정합니다.

## 3. 보류 사유

`Muse Glimmer 1.5`(30B 밀집, `768K`, RAM 오프로드 `0 B`) 및 `Qwen4-35B-A3B`(`512K` 5슬롯, `228.5 t/s`) 대비 컨텍스트 창(약 `60K` 목표)과 활용 폭이 좁아 검증 후 주력 목록에서 제외했습니다.

전체 모델 비교표: [ALL_MODELS_RTX5070_RTX3060.ko.md](../../../../benchmarks/ALL_MODELS_RTX5070_RTX3060.ko.md).
