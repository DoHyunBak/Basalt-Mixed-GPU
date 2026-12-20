# Muse Glimmer 1.5 가이드 (`basalt v0.10.0`, `sm_120 + sm_86`)

**언어:** [English](GUIDE.md) | 한국어 | [일본어 (JA)](GUIDE.ja.md)

Blackwell + Ampere 듀얼 GPU 환경(검증 환경: **RTX 5070 12GB + RTX 3060 12GB**, Ubuntu 26.04, CUDA 13.0)에서 `Muse-Glimmer-1.5-30B-NVFP4.basalt`를 빌드, 검증, 벤치마크, 서빙하는 재현 절차입니다.

## 1. GPU를 UUID로 고정하기

숫자 인덱스(`0`, `1`)에 의존하지 말고 세션 시작 시(또는 `/etc/environment`에) UUID를 환경변수로 지정합니다.

```bash
export GPU_BLACKWELL="GPU-your-blackwell-uuid"
export GPU_AMPERE="GPU-your-ampere-uuid"
```

## 2. 고정 커밋으로 원본 `basalt` 내려받기

```bash
SRC="$HOME/basalt-v0.10/src"
git clone https://github.com/jesdga95/basalt.git "$SRC"
git -C "$SRC" checkout a4cfc94f798402d9895a55a68fdd3fafcc6ec429
```

`https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt`에서 `Muse-Glimmer-1.5-30B-NVFP4.basalt`(DFlash-2 드래프터 포함 17.98 GiB)를 `$HOME/basalt-v0.10/models/`에 내려받습니다.

## 3. 패치 점검 및 적용

```bash
PATCH="$PWD/engines/basalt-v0.10/models/muse-glimmer-1.5/patch_basalt_v10_muse_ampere.py"
python3 "$PATCH" --src "$SRC" --check
python3 "$PATCH" --src "$SRC" --apply
```

수정되는 원본 파일은 `$HOME/basalt-v0.10/patch_backup_split_ampere/`에 자동 백업됩니다.

## 4. 오프라인 CUDA 13 빌드 (`--network none`)

저장소에 포함된 CUDA 13.0.3 Dockerfile로 재현 가능한 빌더 이미지를 만듭니다 (`bash scripts/setup_mixed_gpu.sh all`을 실행하면 2~4단계와 venv·설정 준비가 한 번에 끝납니다).

```bash
BUILDER="basalt-mixed-gpu:cuda13-py312"
docker build -t "$BUILDER" -f docker/Dockerfile.cuda13-builder docker

BUILD="$HOME/basalt-v0.10/build-muse-ampere"
mkdir -p "$BUILD" "$SRC/bin"

docker run --rm --network none \
  -u "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  --tmpfs /tmp:rw,size=2g \
  -v "$SRC:$SRC:rw" \
  -v "$BUILD:$BUILD:rw" \
  "$BUILDER" \
  bash -lc "set -euo pipefail; \
    cmake -S '$SRC' -B '$BUILD' \
      -DCMAKE_BUILD_TYPE=Release \
      -DBASALT_MODELS='museglimmer;qwen4exp' \
      -DBASALT_PYTHON_ENV=OFF \
      -DSPLIT_AMPERE=ON \
      -DPEER_AMPERE=ON \
      -DBUILD_TESTING=OFF; \
    cmake --build '$BUILD' -j \$(nproc)"
```

내장 큐빈에 `sm_120`과 `sm_86`이 모두 들어 있는지 확인합니다.

```bash
docker run --rm --network none -v "$SRC:$SRC:ro" "$BUILDER" \
  bash -lc "cuobjdump --list-elf '$SRC/bin/basalt' | grep -oE 'sm_[0-9a-z]+' | sort -u"
```

출력에 `sm_120`, `sm_120a`, `sm_80`, `sm_86`이 포함되면 정상입니다.

## 5. CUDA 13 컨테이너 안에서 `basalt-bench` 실행

호스트에 CUDA 13 런타임(`libcublasLt.so.13`)이 없다면 컨테이너 안에서 항상 `LD_LIBRARY_PATH=/usr/local/cuda/lib64`를 넘깁니다.

```bash
MODELS="$HOME/basalt-v0.10/models"
docker run --rm --network none \
  --gpus "\"device=$GPU_BLACKWELL,$GPU_AMPERE\"" \
  -u "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e CUDA_VISIBLE_DEVICES="$GPU_BLACKWELL,$GPU_AMPERE" \
  -e LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
  -e HF_HUB_OFFLINE=1 \
  --tmpfs /tmp:rw,size=8g \
  -v "$SRC:$SRC:ro" \
  -v "$MODELS:$MODELS:ro" \
  -w "$SRC" \
  "$BUILDER" \
  "$SRC/bin/basalt-bench" \
    --model "$MODELS/Muse-Glimmer-1.5-30B-NVFP4.basalt" \
    -t conv,struct,prose -p 4096,16384,65536 \
    -- --gpu 0,1 --gpu-mode split --max-context 524288 --kv nvfp4
```

## 6. 보안 하드닝 Docker Compose로 서빙하기

`docker/.env.example`을 `docker/.env`로 복사(`GPU_BLACKWELL`, `GPU_AMPERE`, `BASALT_ROOT` 입력)하고 [config.example.json](config.example.json)을 `$BASALT_ROOT/configs/muse_glimmer_split.json`에 둔 뒤 기동합니다.

```bash
docker compose --env-file docker/.env -f docker/compose.muse-glimmer-split.yml up -d
```

5슬롯 `Qwen4-35B-A3B` PEER 구성은 `configs/qwen4_peer_5slot.json`과 `docker/compose.qwen4-peer.yml`을 사용하세요.

## 7. SSE 스트리밍 엔드포인트 벤치마크

```bash
python3 benchmarks/stream_bench.py \
  --base-url http://127.0.0.1:18990 \
  --buckets short,code,4k,16k,64k,128k,256k,128k_warm \
  --nvidia-smi \
  --markdown
```
