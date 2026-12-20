# Qwen4-35B-A3B セットアップガイド (`basalt` Expert-Tier PEER / Solo、`sm_120 + sm_86`)

**言語:** [English](GUIDE.md) | [한국어](GUIDE.ko.md) | 日本語

**RTX 5070 12GB (`sm_120`) + RTX 3060 12GB (`sm_86`)** 環境で **Qwen4-35B-A3B NVFP4**（35B MoE、`32.02 GiB`）を **512K KV プール・最大 5スロット並列**（`16K` warm 合計 **`338.1 t/s`**、NIAH **`135/135`**）で稼働させた全設定です。

## 1. 検証済みパックと SHA-256

| エイリアス | Hugging Face リポジトリ | ファイル名 | サイズ | SHA-256 |
| --- | --- | --- | ---: | --- |
| `Qwen4-official` | `jesdga/Qwen4-35B-A3B-Basalt` | `Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` |
| `Qwen4-swift` | `ukisai/Swift-Qwen4-35B-A3B-Basalt` | `Swift-Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052` |
| `Qwen4-uncensored` | `nokeepai/Qwen4-35B-A3B-Unbound-Basalt` | `Qwen4-35B-A3B-Unbound-NVFP4.basalt` | 32.02 GiB | `bbb7b9e60006ad5665f79d268019fb1d3bb7ec97ab38c3025a12c9ebab294c82` |
| `Qwen4-cybersecurity` (履歴) | `johnlockejrr/Qwen4-35B-A3B-Cyber-Basalt` | `Qwen4-35B-A3B-Cyber.basalt` | 32.02 GiB | `e78d840e3e3775e1b1b0ba2b68ca42b0e8fb5a298fd383906d6fccce89b86479` |

## 2. 実際に適用した設定値

単一モデル 5スロット設定: [config.example.json](config.example.json)
マルチエイリアスルーター設定（`max-loaded-models: 1`、3種切替）: [config.multi-profile.example.json](config.multi-profile.example.json)

| キー | 値 | 理由 |
| --- | --- | --- |
| ビルドフラグ | `-DBASALT_MODELS="museglimmer;qwen4exp" -DPEER_AMPERE=ON` | Ampere `sm_86` Expert-Tier PEER カーネルを有効化 |
| `gpu` / `gpu-mode` | `"0,1"` / `"peer"`（Solo は `"0"`） | `CUDA_DEVICE_ORDER=PCI_BUS_ID` で 5070 を GPU 0 に固定 |
| `kv` / `max-context` | `"int8"` / `524288` | 並列スロット共有 `512K` KV プール |
| `server.parallel` | `5` | `qwen4exp` は `--max-running 1` ではなく固定スロット（`--batch` / `parallel`）を使用 |
| `engine.ple-io` | `"direct"` | N-gram/PLE テーブルのメモリ消費を抑制 |
| `engine.resident-experts` | `true`（`ulimits.memlock: -1`） | エキスパート約 14-18 GiB を RAM 固定し `228.5 t/s` を実現 |
| `vram-reserve-mib` / `peer-reserve-mib` / `ram-reserve-mib` | `384` / `2048` / `6144` | 3060 補助 AI 約 2 GiB とホスト RAM 空き容量を確保 |
| `vision` / `script-filter` | `"dynamic"` / `"auto"` | ビジョンタワーをホスト RAM に固定 |
| `Qwen4-uncensored` サンプリング | `temp 0.6`, `top-p 0.95`, `top-k 20`, `min-p 0.05`, `reasoning-budget-tokens 5000` | 検証済み Unbound 設定 |

## 3. チューニング上の重要ポイント

- **同時アクティブ KV 上限（`~400K` 以内）:** `30.6 GiB` RAM 上の `512K` プールでは、全スロット合計 KV を `~400K` 以下に保つことで退避による急低下（`200K x 5` で観測）を防げます。
- **`btop` の `Available` と `Free`:** `resident-experts: true` 時は `Free` が小さく見えても実際の余裕は `Available`（5スロット最小 `6,599 MiB`）で判断します。
- **Solo 対 PEER:** RTX 3060 を TTS や画像生成へ空ける場合は Solo（`gpu: "0"`、`197.3-220.0 t/s`）、並列スループットを優先する場合は PEER（3スロット cold 合計 `+58.3%`、5スロット warm 合計 `338.1 t/s`）を選びます。

## 4. 起動コマンド（リポジトリルートから実行）

```bash
cp engines/basalt-v0.10/models/qwen4-35b-a3b/config.example.json "$BASALT_ROOT/configs/qwen4_peer_5slot.json"
docker compose --env-file docker/.env -f docker/compose.qwen4-peer.yml up -d
```

全モデル比較表: [ALL_MODELS_RTX5070_RTX3060.ja.md](../../../../benchmarks/ALL_MODELS_RTX5070_RTX3060.ja.md)。
