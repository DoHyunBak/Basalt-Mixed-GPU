# Muse Glimmer 1.5 ガイド (`basalt v0.10.0`、`sm_120 + sm_86`)

**言語:** [English](GUIDE.md) | [한국어](GUIDE.ko.md) | 日本語

Blackwell + Ampere デュアル GPU 環境（検証構成: **RTX 5070 12GB + RTX 3060 12GB**、Ubuntu 26.04、CUDA 13.0）で `Muse-Glimmer-1.5-30B-NVFP4.basalt` をビルド、検証、ベンチマーク、サービングする再現手順です。

## 1. GPU を UUID で固定する

数値インデックス (`0`、`1`) に依存せず、セッション開始時（または `/etc/environment`）に UUID を環境変数として登録します。

```bash
export GPU_BLACKWELL="GPU-your-blackwell-uuid"
export GPU_AMPERE="GPU-your-ampere-uuid"
```

## 2. 固定コミットで上流 `basalt` をクローンする

```bash
SRC="$HOME/basalt-v0.10/src"
git clone https://github.com/jesdga/basalt.git "$SRC"
git -C "$SRC" checkout a4cfc94f798402d9895a55a68fdd3fafcc6ec429
```

`https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt` から `Muse-Glimmer-1.5-30B-NVFP4.basalt` (DFlash-2 ドラフター込み 17.98 GiB) を `$HOME/basalt-v0.10/models/` に配置します。

## 3. パッチ検証と適用

```bash
PATCH="$PWD/engines/basalt-v0.10/models/muse-glimmer-1.5/patch_basalt_v10_muse_ampere.py"
python3 "$PATCH" --src "$SRC" --check
python3 "$PATCH" --src "$SRC" --apply
```

変更対象の上流ファイルは `$HOME/basalt-v0.10/patch_backup_split_ampere/` に自動バックアップされます。

## 4. オフライン CUDA 13 ビルド (`--network none`)

CMake と Ninja/Make が入った CUDA 13.0 開発コンテナイメージを使用します（`your-cuda13-builder:latest` をローカルのイメージタグに置き換えてください）。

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

埋め込み cubin に `sm_120` と `sm_86` が含まれていることを確認します。

```bash
docker run --rm --network none -v "$SRC:$SRC:ro" "$BUILDER" \
  bash -lc "cuobjdump --list-elf '$SRC/bin/basalt' | grep -oE 'sm_[0-9a-z]+' | sort -u"
```

出力に `sm_120`、`sm_120a`、`sm_80`、`sm_86` が含まれていれば正常です。

## 5. CUDA 13 コンテナ内で `basalt-bench` を実行する

ホストに CUDA 13 ランタイム (`libcublasLt.so.13`) がない場合は、コンテナ内で常に `LD_LIBRARY_PATH=/usr/local/cuda/lib64` を指定してください。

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

## 6. サンプル v2 設定でサービングする

[config.example.json](config.example.json) をコピーし、コンテナマウントに合わせて `model` と `conversation-cache-dir` を書き換えて起動します。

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

## 7. SSE ストリーミングエンドポイントのベンチマーク

```bash
python3 benchmarks/stream_bench.py \
  --base-url http://127.0.0.1:18990 \
  --buckets short,code,4k,16k,64k,128k,256k,128k_warm \
  --nvidia-smi \
  --markdown
```
