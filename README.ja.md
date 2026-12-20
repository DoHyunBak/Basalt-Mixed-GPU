# Basalt-Mixed-GPU

**言語:** [English](README.md) | [한국어](README.ko.md) | 日本語

`basalt` で **Blackwell (`sm_120`) + Ampere (`sm_86`)** の混在デュアル GPU 環境（検証構成: **RTX 5070 12GB + RTX 3060 12GB**）を用いて FP4/BF16 モデルを実行するためのパッチ生成スクリプト、CUDA/PTX フォールバックカーネル、11GB 限界 VRAM チューニングガイド、および再現可能なベンチマーク集です。

> **ハードウェア注記 (一般マザーボードの PCIe x4 スロットと RTX 3060 本来の役割):** 本構成はデュアル x16 ワークステーション向けではなく、サブカード (RTX 3060 12GB) がチップセット経由の **PCIe x4 スロット**に収まる**一般向けマザーボード**を前提としています。x4 帯域幅の制約下で RTX 3060 にメイン LLM の重みを分割・ピア配置する取り組みは、**限界を探る実験的な試み**に近いものです。日常運用における RTX 3060 12GB の最も重要でボトルネックの少ない役割は、**独立したサブモデル (Embedding、STT、TTS、Reranker、Vision/OCR、画像生成)** を専任させて x16 メイン GPU を主 LLM に丸ごと空けることです（サブモデル構成は関連リポジトリ [Support-3060-GPU](https://github.com/DoHyunBak/Support-3060-GPU) を参照）。

## 実機テスト構成 (RTX 5070 12GB + RTX 3060 12GB)

**正面構成 (上段: RTX 5070 12GB / 下段: RTX 3060 12GB)**

![RTX 5070 12GB + RTX 3060 12GB 正面写真](assets/rig-5070-3060-front.jpg)

*公開前にすべての写真の EXIF・GPS・カメラメタデータを完全削除し、監査スキャナで検証済みです。*

## このリポジトリが解決する課題

元の `basalt v0.10.0` は Blackwell (`sm_120`) 専用の TMA (`cp.async.bulk.tensor`) と FP4 Tensor Core を前提としています。ここに Ampere (`sm_86`、例: RTX 3060 12GB) を `--gpu-mode split` で組み合わせると、アーキテクチャ拒否、CMake コンパイルフラグ漏れ、occupancy 取得デバイスの不一致、DFlash-2 タップイベント未作成、`sm_120` 専用カーネルのクラッシュが連鎖して発生します。

本リポジトリは上流ソースコードやモデルバイナリを再配布せず、決定論的かつ冪等なパッチスクリプト、独立した Ampere カーネル、設定テンプレート、ドキュメント、ベンチマークツールのみを提供します。

## 分割アーキテクチャ

```text
カード 0: Blackwell (sm_120、例: RTX 5070 12GB)
  - 埋め込み層、最終正規化、LM ヘッド
  - DFlash-2 投機的ドラフター (5層、ブロックサイズ 16)
  - 動的ビジョン予約領域
  - レイヤー 0-18: ネイティブ Blackwell FP4 + TMA プリフィルアテンション
        |
        |  PCIe 境界アクティベーションおよび l0_attn_norm_ コピー
        v
カード 1: Ampere (sm_86、例: RTX 3060 12GB)
  - レイヤー 19-51:
      * T == 1 デコード: バリアフリー結合 uint4 NVFP4-planes x BF16 GEMV
      * T >= 2 検証: BF16 Tensor Core mma.sync.aligned.m16n8k16 (4ワープ、64行/ブロック)
      * プリフィル: NVFP4 -> BF16 タイル cuBLAS + 非TMA FP16 FlashAttention-2
```

## 検証済み測定結果 (RTX 5070 12GB + RTX 3060 12GB)

固定コミット `basalt v0.10.0` (`a4cfc94f79`)、`Muse-Glimmer-1.5-30B-NVFP4.basalt`、CUDA 13.0、`--gpu-mode split`、`--kv nvfp4` での実測値です。

### カーネル最適化の比較 (512K コンテキスト)

| 項目 | 単純スカラー FMA | BF16 MMA + T=1 GEMV | 改善倍率 |
| --- | ---: | ---: | ---: |
| DFlash-2 検証 (`T=16`) | 984.42 ms / ウィンドウ | 85.82 ms / ウィンドウ | 11.5倍 |
| `T=1` デコード (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | 2.0倍 |
| グリーディ一致 (`--spec 0` 対 `--spec 16`) | - | 16 / 16 完全一致 | 検証済み |

### `basalt-bench` 結果 (512K、`--kv nvfp4`、起動完了 6秒)

| テスト | スループット (t/s) | ドラフト採択率 (%) | 平均ドラフト長 |
| --- | ---: | ---: | ---: |
| `pp4096` | 828 | - | - |
| `pp16384` | 827 | - | - |
| `pp65536` | 686 | - | - |
| `tg conv` | 32 | 12.9 | 14.84 |
| `tg struct` | 158 | 95.0 | 14.89 |
| `tg prose` | 23 | 7.9 | 14.90 |

### デュアル 12GB 限界チューニング (768K、`kv-pool=full`、`vram-reserve-mib=256`、`vision=dynamic`)

| カード | アイドル VRAM | ピーク VRAM (15,773トークン プリフィル) | アイドル空き容量 |
| --- | ---: | ---: | ---: |
| RTX 5070 (12,227 MiB) | 10,632 MiB | 10,638 MiB (+6 MiB) | 1,143 MiB |
| RTX 3060 (12,288 MiB) | 10,957 MiB | 10,973 MiB (+16 MiB) | 955 MiB |

詳細データ: [ALL_MODELS_RTX5070_RTX3060.ja.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.ja.md) および [rtx5070-12g_rtx3060-12g.md](engines/basalt-v0.10/models/muse-glimmer-1.5/benchmarks/rtx5070-12g_rtx3060-12g.md)

## RTX 5070 12GB + RTX 3060 12GB 検証モデル一覧

| モデルとエンジン | モード | 最大コンテキスト | 代表速度 | ホスト RAM オフロード | 手順ガイド |
| --- | --- | ---: | --- | --- | --- |
| Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` パッチ) | `split` | **768K** | `pp4096 828 t/s`, `tg struct 158 t/s`, `T=1 26.8 t/s` | **0 B** | [GUIDE.ja.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ja.md) |
| Qwen4-35B-A3B NVFP4 (`basalt`, 5スロット) | `peer` | **512K** プール | `48K 228.5 t/s`, `120K 225.7 t/s`, warm 合計 **`338.1 t/s`** | 約 14-18 GiB | [GUIDE.ja.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ja.md) |
| Qwen4-35B-A3B NVFP4 (`basalt`, 5070 単独) | `solo` | **512K** | `4K 220.0 t/s`, `120K 197.3 t/s`, `480K 141.1 t/s` | 約 14-18 GiB | [GUIDE.ja.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ja.md) |
| Inkling-2-Mini NVFP4 (`basalt`, 5070 単独) | `solo` | 約 60K 想定 | 検証後に保留 | なし | [GUIDE.ja.md](engines/basalt-v0.10/models/inkling-2-mini/GUIDE.ja.md) |
| Muse Glimmer 1.5 30B INT4 (`llama.cpp` CUDA) | `split 9,9` | `128K q8_0` / `256K q4_0` | `448K` は `q8_0`/`q4_0` とも OOM | なし | [GUIDE.ja.md](engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.ja.md) |
| Qwen4-35B-A3B UD-IQ4_XS (GGUF / Strata) | デュアル GPU | **1M** | `4K 109.6 t/s`, `120K 95.3 t/s`, `1M 17.9 t/s` | あり | 退役 (総覧参照) |

全 SHA-256、1-5スロット拡張表、OOM ログ、補助 AI 共存実測: [ALL_MODELS_RTX5070_RTX3060.ja.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.ja.md)

## リポジトリ構成

- `docker/` - `Dockerfile.cuda13-builder`、`.env.example`、`compose.muse-glimmer-split.yml`、`compose.qwen4-peer.yml`、`compose.aux-cpu.example.yml`
- `scripts/setup_mixed_gpu.sh` - イメージビルド、固定クローン、パッチ、オフライン CUDA 13 ビルド、cubin 検証、venv・設定自動構築
- [docs/ja/01-why-50xx-30xx-fails.md](docs/ja/01-why-50xx-30xx-fails.md) - 混在構成で分割が失敗する 7つの原因と修正内容
- [docs/ja/02-ampere-bf16-mma.md](docs/ja/02-ampere-bf16-mma.md) - レジスタスピル解析と Ampere BF16 `m16n8k16` MMA 設計
- [docs/ja/03-vram-11g-tuning.md](docs/ja/03-vram-11g-tuning.md) - デュアル 12GB VRAM 配分、`kv-pool=full`、ビジョン予約、`768K` チューニング
- `engines/basalt-v0.10/UPSTREAM_PIN.json` - 上流リポジトリ、タグ、コミット、CUDA バージョン固定情報
- `engines/basalt-v0.10/models/muse-glimmer-1.5/` - パッチスクリプト、単体テスト、設定例、[GUIDE.ja.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ja.md)、ベンチマーク結果
- `engines/basalt-v0.10/models/qwen4-35b-a3b/` - 5スロット PEER 設定、マルチプロファイル設定、[GUIDE.ja.md](engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ja.md)
- `engines/basalt-v0.10/models/inkling-2-mini/` - 単独設定プロファイル、[GUIDE.ja.md](engines/basalt-v0.10/models/inkling-2-mini/GUIDE.ja.md)
- `engines/llama-cpp/models/muse-glimmer-1.5/` - ルータープリセット、Compose、[GUIDE.ja.md](engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.ja.md)
- [benchmarks/ALL_MODELS_RTX5070_RTX3060.ja.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.ja.md) - 全モデル・SHA-256・OOM・ベンチマーク総覧
- `benchmarks/stream_bench.py` - OpenAI 互換 SSE ストリーミングベンチマークツール
- `scripts/audit_public_sanitization.py` - 公開プッシュ前の個人情報・シークレット漏えい検査スキャナ

## クイックスタート (ワンコマンド 5070 + 3060 構築)

1. `docker/.env.example` を `docker/.env` にコピーし、`GPU_BLACKWELL`・`GPU_AMPERE` UUID と `BASALT_ROOT` を設定します。
2. 1コマンドで CUDA 13 イメージ作成、クローン・パッチ、`museglimmer`+`qwen4exp` 同時オフラインビルド、`sm_120`/`sm_86` cubin 検証、venv・設定準備を完了します。
   ```bash
   bash scripts/setup_mixed_gpu.sh all
   ```
3. モデルパック (`.basalt`) を `$BASALT_ROOT/models/` に配置します（SHA-256 は [ALL_MODELS_RTX5070_RTX3060.ja.md](benchmarks/ALL_MODELS_RTX5070_RTX3060.ja.md) を参照）。
4. `127.0.0.1:18990` で起動します。
   ```bash
   docker compose --env-file docker/.env -f docker/compose.muse-glimmer-split.yml up -d
   # または 5スロット Qwen4-35B-A3B PEER:
   docker compose --env-file docker/.env -f docker/compose.qwen4-peer.yml up -d
   ```
5. `python3 benchmarks/stream_bench.py --base-url http://127.0.0.1:18990` で速度を測定します。手動手順は [GUIDE.ja.md](engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ja.md) を参照してください。

## ライセンスと著作権表記

本リポジトリは [MIT ライセンス](LICENSE) で公開されています。上流 `basalt` (MIT) およびモデル配布元の表記は [NOTICE.md](NOTICE.md) を確認してください。

著作権・ライセンス・クレジット表記の誤りや漏れ、個人情報・認証情報の露出、セキュリティ上の脆弱性を見つけた方は、ぜひお知らせください。ご協力に心から感謝いたします。著作権・ライセンス・出典に関するご指摘は GitHub Issue で、セキュリティ・プライバシーに関するご報告はリポジトリの **Security** タブ（**Report a vulnerability**、非公開報告）からお送りください。詳細は [SECURITY.md](SECURITY.md) を参照してください。
