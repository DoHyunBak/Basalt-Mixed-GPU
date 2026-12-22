# 05. その他の混在 GPU 組み合わせを使う (Ampere / Ada Lovelace / Hopper / 3-GPU 構成)

**言語:** [English](../05-custom-gpu-combinations.md) | [한국어](../ko/05-custom-gpu-combinations.md) | 日本語

パッチャー、ビルダー、プランナー、Docker テンプレートは `RTX 5070 12GB + RTX 3060 12GB` 固定ではなくなりました。ストリーミング W4A16 デコードおよびタイル化 BF16 `mma.sync.aligned.m16n8k16` Tensor Core カーネルは Ampere・Ada Lovelace・Hopper で共通の PTX 命令を使うため、**Blackwell (`sm_120`/`sm_121`)** メインカードに **Compute Capability >= 8.0** のサブカードを自由に組み合わせできます。

> **実測注記:** 本リポジトリで **`[Measured]` 実測値**を持つのは **`RTX 5070 12GB (sm_120) + RTX 3060 12GB (sm_86)`** のみです。その他の組み合わせは **`[Architecture-Compatible / Unbenchmarked]`** ですので、実機では `benchmarks/stream_bench.py` で速度を計測してください。

## 1. アーキテクチャ互換性マトリクス

| サブ GPU アーキテクチャ | 代表 GPU 例 | `BASALT_SPLIT_ARCHS` | `Muse Glimmer 1.5` 分割 | `Qwen4-35B-A3B` PEER | 状態 |
| --- | --- | :---: | :---: | :---: | --- |
| **Ampere (`sm_86`)** | RTX 3060 / 3070 / 3080 / 3090 | `86` | 対応 | `PEER_AMPERE=ON` | 5070+3060 (`12+12 GB`) **`[Measured]`** |
| **Ampere DC (`sm_80`)** | A100 40GB / 80GB | `80` | 対応 | `PEER_AMPERE=ON` | `[Architecture-Compatible]` |
| **Ada Lovelace (`sm_89`)** | RTX 4060 Ti / 4070 Ti / 4080 / 4090 | `89` | 対応 | `PEER_ADA=ON` | `[Architecture-Compatible]` |
| **Hopper (`sm_90`)** | H100 | `90` | 対応 | カード 0 Solo (`PEER_HOPPER` なし) | `[Architecture-Compatible]` |
| **Blackwell (`sm_120`/`sm_121`)** | RTX 5060 Ti / 5070 / 5070 Ti / 5080 / 5090 | `none` | ネイティブ | ネイティブ | `[Native]` |
| **Turing (`sm_75`) 以前** | RTX 20xx / T4 | - | **非対応** | カード 0 Solo | **BF16 MMA `m16n8k16` 非搭載** |

## 2. 内蔵プランナープリセット

13 種類のプリセットとビルドフラグ・検証ステータスを一覧表示します。

```bash
python3 scripts/mixed_gpu_planner.py --list-presets
```

`5070+3060` (`[Measured]`)、`5060ti-16g+3060`、`5070ti+3060`、`5070+3080-10g`、`5070+3090`、`5080+3090`、`5090+3090`、`5070+4060ti-16g`、`5080+4070ti-12g`、`5090+4090`、`5080+a100-40g`、`5090+5070`、および 3-GPU の `5080+3060+3060` を収録しています。

## 3. カスタム GPU 構成のセットアップ手順

1. **ホスト GPU 検出と推奨 `--secondary-archs` の確認** (UUID 非出力):
   ```bash
   bash scripts/check_mixed_gpu_env.sh
   ```
2. **VRAM/RAM 予算計算と Basalt v2 JSON 生成** (プリセットまたは手動指定):
   ```bash
   # プリセット例 (RTX 5090 32GB + RTX 4090 24GB, Ada sm_89):
   python3 scripts/mixed_gpu_planner.py --preset 5090+4090
   python3 scripts/mixed_gpu_planner.py --preset 5090+4090 --emit-config > "$BASALT_ROOT/configs/unified_router.json"

   # 手動指定例 (RTX 5070 Ti 16GB + RTX 3090 24GB, Ampere sm_86):
   python3 scripts/mixed_gpu_planner.py --main-vram-gb 16 --sec-arch sm_86 --sec-vram-gb 24 --host-ram-gb 64 --emit-config > "$BASALT_ROOT/configs/unified_router.json"
   ```
3. **必要なサブアーキテクチャを指定してビルド** (`auto` で自動検出):
   ```bash
   bash scripts/setup_mixed_gpu.sh all --secondary-archs auto
   # Ada のみで高速ビルドする例:
   bash scripts/setup_mixed_gpu.sh all --secondary-archs 89
   # 複数ファミリーを単一バイナリに含める例:
   bash scripts/setup_mixed_gpu.sh all --secondary-archs "80;86;89"
   ```
   ビルド後の cubin 検証:
   ```bash
   bash scripts/check_mixed_gpu_env.sh --basalt-bin "$BASALT_ROOT/src/bin/basalt" --expect-archs auto
   ```
4. **`docker/.env` を設定** (中立変数名を使用。従来の `GPU_BLACKWELL` / `GPU_AMPERE` も引き続き有効):
   ```bash
   GPU_PRIMARY=GPU-replace-with-your-primary-blackwell-uuid
   GPU_SECONDARY=GPU-replace-with-your-secondary-gpu-uuid
   # 3-GPU 構成時のオプション:
   # GPU_TERTIARY=GPU-replace-with-your-tertiary-gpu-uuid
   BASALT_ROOT=/path/to/basalt-v0.10
   BASALT_CONFIG=/configs/unified_router.json
   ```
5. **GPU 枚数に応じた Compose で起動:**
   ```bash
   # 2-GPU 構成:
   docker compose --env-file docker/.env -f docker/compose.unified-router.yml up -d
   # 3-GPU 構成:
   docker compose --env-file docker/.env -f docker/compose.multi-gpu-3card.yml up -d
   ```

## 4. 非対称 VRAM: `split_main_first` と `--gpu-share`

デフォルトでは Muse Glimmer 1.5 は `split_main_first = true` で動作し、高速な Blackwell メインカードを優先的に埋めて残りだけをサブカードに割り当てます。カード 0 に画面出力などの余白を手動で確保したい場合のみ `--gpu-share` を明示してください。

```bash
python3 scripts/mixed_gpu_planner.py --preset 5080+3060+3060 --gpu-share 15,11,11 --emit-config > "$BASALT_ROOT/configs/unified_router_3gpu.json"
```

## 5. 関連ドキュメント

- トラブルシューティング・PCIe x4 ガイド: [04-troubleshooting-and-faq.md](04-troubleshooting-and-faq.md)
- 基準実測データ (`5070 + 3060`): [ALL_MODELS_RTX5070_RTX3060.ja.md](../../benchmarks/ALL_MODELS_RTX5070_RTX3060.ja.md)
