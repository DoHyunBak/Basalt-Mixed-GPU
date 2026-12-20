# Muse Glimmer 1.5 セットアップガイド (`llama.cpp` CUDA GGUF、`sm_86;120a`)

**言語:** [English](GUIDE.md) | [한국어](GUIDE.ko.md) | 日本語

パッチ済み `basalt v0.10.0` (`768K` NVFP4) へ移行する前に **RTX 5070 12GB + RTX 3060 12GB** で検証した GGUF デュアル GPU 構成です。標準 `llama.cpp` や Abliterated GGUF を利用したい場合にそのまま再現できます。

## 1. 検証済み GGUF 5ファイルと SHA-256

| 用途 | Hugging Face リポジトリ | ファイル名 | サイズ | SHA-256 |
| --- | --- | --- | ---: | --- |
| 本体 (4ビット) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15.69 GB | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| DFlash-2 ドラフター | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.88 GB | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| ビジョン (`mmproj`) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1.66 GB | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |
| 無検閲 (IQ4_XS) | `satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF` | `Muse-Glimmer-1.5-30B-Abliterated-IQ4_XS.gguf` | 15.97 GB | `3ca341a672a66c42f8576a739cc4a65dbe977bf2a67e5ce709a3a0c10ab3ae01` |
| 無検閲 DFlash-2 | `satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF` | `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` | 1.57 GB | `ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a` |

## 2. オフライン CUDA 13 ビルド (`llama.cpp` コミット `cd2112d`)

`basalt-mixed-gpu:cuda13-py312` コンテナ (`--network none`) で使用した主なフラグ:

- `-DCMAKE_CUDA_ARCHITECTURES="86;120a"`
- `-DGGML_CUDA_FA_ALL_QUANTS=ON`
- `-DLLAMA_OPENSSL=OFF`
- オフライン時の `libllama-server-impl.so` リンク対策: GPU ドライバなしのビルダーでは `/tmp/cuda-stubs/libcuda.so.1` スタブと `-Wl,-rpath-link` を指定します。

## 3. ルータープリセットと起動

同梱ファイル:
- [presets.example.ini](presets.example.ini)（3種: `Muse-Glimmer-1.5`、`Muse-Glimmer-1.5-workers` 4スロット統合 KV、`Muse-Glimmer-1.5-uncensored`）
- [compose.llama-cpp-muse.yml](compose.llama-cpp-muse.yml)（読み取り専用ハードニング + UUID 固定）
- 補助 AI CPU 実行オーバーライド (`0 MiB` VRAM): [compose.aux-cpu.example.yml](../../../../docker/compose.aux-cpu.example.yml)

```bash
docker compose --env-file docker/.env -f engines/llama-cpp/models/muse-glimmer-1.5/compose.llama-cpp-muse.yml up -d
```

## 4. 実測メモリ適合境界 (`RTX 5070 + RTX 3060`)

- **`128K q8_0`、`9,9`、DFlash-2、Vision ON（補助停止）:** 合格 (`11,344 / 10,547 MiB`、合計 `21,891 MiB`)。
- **`256K q4_0`、`9,9`、DFlash-2、Vision OFF（補助 CPU）:** 目標設定（`128K q8_0` 比 KV `1.06倍`）。
- **`448K q8_0`:** GPU 0 OOM（`dflash` ロード `878.87 MiB`）。
- **`448K q4_0`:** GPU 1 OOM（`dflash` 計算バッファ `526.56 / 465.41 MiB`）。
- **無害な警告ログ:** `dflash requires ctx_other to be set (this warning is normal during memory fitting)`。

全モデル比較表: [ALL_MODELS_RTX5070_RTX3060.ja.md](../../../../benchmarks/ALL_MODELS_RTX5070_RTX3060.ja.md)。
