# Muse Glimmer 1.5 세팅 가이드 (`llama.cpp` CUDA GGUF, `sm_86;120a`)

**언어:** [English](GUIDE.md) | 한국어 | [일본어 (JA)](GUIDE.ja.md)

패치된 `basalt v0.10.0`(`768K` NVFP4)으로 넘어가기 전에 **RTX 5070 12GB + RTX 3060 12GB**에서 검증했던 GGUF 듀얼 GPU 세팅입니다. 표준 `llama.cpp`나 Abliterated GGUF를 쓰고 싶을 때 그대로 재현할 수 있도록 전체 파일을 담았습니다.

## 1. 검증된 GGUF 5종 및 SHA-256

| 역할 | Hugging Face 저장소 | 파일명 | 크기 | SHA-256 |
| --- | --- | --- | ---: | --- |
| 본체 (4비트) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15.69 GB | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| DFlash-2 드래프터 | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.88 GB | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| 비전 (`mmproj`) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1.66 GB | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |
| 무검열 (IQ4_XS) | `satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF` | `Muse-Glimmer-1.5-30B-Abliterated-IQ4_XS.gguf` | 15.97 GB | `3ca341a672a66c42f8576a739cc4a65dbe977bf2a67e5ce709a3a0c10ab3ae01` |
| 무검열 DFlash-2 | `satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF` | `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` | 1.57 GB | `ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a` |

## 2. 오프라인 CUDA 13 빌드 (`llama.cpp` 커밋 `cd2112d`)

`basalt-mixed-gpu:cuda13-py312` 컨테이너(`--network none`)에서 사용한 핵심 옵션:

- `-DCMAKE_CUDA_ARCHITECTURES="86;120a"`
- `-DGGML_CUDA_FA_ALL_QUANTS=ON`
- `-DLLAMA_OPENSSL=OFF`
- 오프라인 `libllama-server-impl.so` 링크 우회: 드라이버 없는 빌더에서 `/tmp/cuda-stubs/libcuda.so.1` 스텁과 `-Wl,-rpath-link` 지정.

## 3. 라우터 프리셋 및 기동

동봉 파일:
- [presets.example.ini](presets.example.ini) (3종: `Muse-Glimmer-1.5`, `Muse-Glimmer-1.5-workers` 4슬롯 공유 KV, `Muse-Glimmer-1.5-uncensored`)
- [compose.llama-cpp-muse.yml](compose.llama-cpp-muse.yml) (읽기 전용 하드닝 + UUID 고정)
- 보조 AI CPU 전용 오버라이드(`0 MiB` VRAM): [compose.aux-cpu.example.yml](../../../../docker/compose.aux-cpu.example.yml)

```bash
docker compose --env-file docker/.env -f engines/llama-cpp/models/muse-glimmer-1.5/compose.llama-cpp-muse.yml up -d
```

## 4. 실측 메모리 적합 경계 (`RTX 5070 + RTX 3060`)

- **`128K q8_0`, `9,9`, DFlash-2, 비전 ON (보조 AI 중지):** 통과 (`11,344 / 10,547 MiB`, 합계 `21,891 MiB`).
- **`256K q4_0`, `9,9`, DFlash-2, 비전 OFF (보조 CPU):** 목표 프로필(`128K q8_0` 대비 KV `1.06배`).
- **`448K q8_0`:** GPU 0 OOM (`dflash` 적재 `878.87 MiB`).
- **`448K q4_0`:** GPU 1 OOM (`dflash` 연산 버퍼 `526.56 / 465.41 MiB`).
- **무해 경고:** `dflash requires ctx_other to be set (this warning is normal during memory fitting)`.

전체 모델 비교표: [ALL_MODELS_RTX5070_RTX3060.ko.md](../../../../benchmarks/ALL_MODELS_RTX5070_RTX3060.ko.md).
