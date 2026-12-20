# Muse Glimmer 1.5 Guide (`basalt v0.10.0`, `sm_120 + sm_86`)

**Languages:** English | [한국어](GUIDE.ko.md) | [日本語](GUIDE.ja.md)

Reproducible build, verification, benchmark, and serving steps for `Muse-Glimmer-1.5-30B-NVFP4.basalt` on a Blackwell + Ampere dual-GPU setup (tested on **RTX 5070 12GB + RTX 3060 12GB**, Ubuntu 26.04, CUDA 13.0).

## 1. Pin Your GPUs by UUID

Never hardcode numeric GPU indices (`0`, `1`). Export UUIDs once per session (or via `/etc/environment`):

```bash
export GPU_BLACKWELL="GPU-your-blackwell-uuid"
export GPU_AMPERE="GPU-your-ampere-uuid"
```

## 2. Clone Upstream `basalt` at the Pinned Commit

```bash
SRC="$HOME/basalt-v0.10/src"
git clone https://github.com/jesdga/basalt.git "$SRC"
git -C "$SRC" checkout a4cfc94f798402d9895a55a68fdd3fafcc6ec429
```

Download `Muse-Glimmer-1.5-30B-NVFP4.basalt` (17.98 GiB with DFlash-2 drafter) from `https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt` into `$HOME/basalt-v0.10/models/`.

## 3. Check & Apply the Patch

```bash
PATCH="$PWD/engines/basalt-v0.10/models/muse-glimmer-1.5/patch_basalt_v10_muse_ampere.py"
python3 "$PATCH" --src "$SRC" --check
python3 "$PATCH" --src "$SRC" --apply
```

Original modified files are backed up automatically to `$HOME/basalt-v0.10/patch_backup_split_ampere/`.

## 4. Offline CUDA 13 Build (`--network none`)

Use a CUDA 13.0 developer container image with CMake and Ninja/Make installed (replace `your-cuda13-builder:latest` with your local builder image tag):

```bash
BUILD="$HOME/basalt-v0.10/build-muse-ampere"
BUILDER="your-cuda13-builder:latest"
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
      -DBASALT_MODELS=museglimmer \
      -DBASALT_PYTHON_ENV=OFF \
      -DSPLIT_AMPERE=ON \
      -DPEER_AMPERE=ON \
      -DBUILD_TESTING=OFF; \
    cmake --build '$BUILD' -j \$(nproc)"
```

Verify embedded cubin targets include both `sm_120` and `sm_86`:

```bash
docker run --rm --network none -v "$SRC:$SRC:ro" "$BUILDER" \
  bash -lc "cuobjdump --list-elf '$SRC/bin/basalt' | grep -oE 'sm_[0-9a-z]+' | sort -u"
```

Expected output includes `sm_120`, `sm_120a`, `sm_80`, and `sm_86`.

## 5. Run `basalt-bench` Inside the CUDA 13 Container

If your host does not install the CUDA 13 runtime (`libcublasLt.so.13`), always pass `LD_LIBRARY_PATH=/usr/local/cuda/lib64` inside the container:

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

## 6. Serve With the Example v2 Config

Copy [config.example.json](config.example.json), update `model` and `conversation-cache-dir` paths to match your container mounts, and launch:

```yaml
services:
  basalt-llm:
    image: your-cuda13-builder:latest
    command:
      - /opt/basalt/bin/basalt
      - serve
      - --config
      - /configs/basalt_muse_v10.json
    environment:
      CUDA_DEVICE_ORDER: PCI_BUS_ID
      CUDA_VISIBLE_DEVICES: "${GPU_BLACKWELL},${GPU_AMPERE}"
      LD_LIBRARY_PATH: /usr/local/cuda/lib64
      HF_HUB_OFFLINE: "1"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["${GPU_BLACKWELL}", "${GPU_AMPERE}"]
              capabilities: [gpu]
    tmpfs:
      - /tmp:rw,size=8g
    ports:
      - "127.0.0.1:18990:18990"
```

## 7. Run the Streaming Endpoint Benchmark

```bash
python3 benchmarks/stream_bench.py \
  --base-url http://127.0.0.1:18990 \
  --buckets short,code,4k,16k,64k,128k,256k,128k_warm \
  --nvidia-smi \
  --markdown
```
