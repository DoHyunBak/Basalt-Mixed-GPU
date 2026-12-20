# Inkling-2-Mini セットアップガイド (`basalt`、RTX 5070 単独 `sm_120`)

**言語:** [English](GUIDE.md) | [한국어](GUIDE.ko.md) | 日本語

RTX 5070 12GB (`sm_120`、GPU 0) で検証した **Inkling-2-Mini** のプロファイル記録です。現在は `Muse Glimmer 1.5`（`768K` デンス分割）および `Qwen4-35B-A3B`（`512K` 5スロット PEER）を主力に採用しています。

## 1. 検証済みパックと SHA-256

| エイリアス | Hugging Face リポジトリ | ファイル名 | サイズ | SHA-256 | KV |
| --- | --- | --- | ---: | --- | --- |
| `Inkling2-official` | `jesdga/Inkling-2-Mini-Basalt` | `Inkling-2-Mini-NVFP4-MX8.basalt` | 19.61 GB | `28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99` | `int8` |
| `Inkling2-uncensored` | `nokeepai/Inkling-2-Mini-Unbound-Basalt` | `Inkling-2-Mini-Unbound-v3.1-NVFP4-q8.basalt` | 19.73 GB | `4daef29325bae3dc8cb07d435204087855be0cfda78dc9ac7c7e317a10c7301c` | `fp8` |
| `Inkling2-cybersecurity` | `Saiko016/Inkling-2-Mini-Cyber-Basalt-v2` | `inkling-cyber-v2.basalt` | 17.70 GB | `4437752581b9594c3a20167492e53100ad496f76f4fd79a1bc6258d5ecb3cabd` | `fp8` |

## 2. 適用パラメータ ([config.example.json](config.example.json))

- **`gpu: "0"`:** `CUDA_DEVICE_ORDER=PCI_BUS_ID` によりコンテナ GPU 0 を RTX 5070 (`sm_120`) へ固定します。
- **`kv`:** `Inkling2-official` は `int8`、`Inkling2-uncensored` と `Inkling2-cybersecurity` は `fp8`。
- **サンプリングとループ防止:** `temperature: 0.6`、`top-p: 1.0`、`thinking-loop-tokens: 128`、`reasoning-budget-tokens: 8192`（公式）/ `4096`（無検閲・セキュリティ）。
- **ビルドフラグ:** 利用する場合は `scripts/setup_mixed_gpu.sh` 実行時に `--models "museglimmer;qwen4exp;inkling2"` を指定してください。

## 3. 保留理由

`Muse Glimmer 1.5`（30B デンス、`768K`、RAM オフロード `0 B`）や `Qwen4-35B-A3B`（`512K` 5スロット、`228.5 t/s`）と比較してコンテキスト長（約 `60K` 想定）と実用範囲が狭いため、検証後に主力から外しました。

全モデル比較表: [ALL_MODELS_RTX5070_RTX3060.ja.md](../../../../benchmarks/ALL_MODELS_RTX5070_RTX3060.ja.md)。
