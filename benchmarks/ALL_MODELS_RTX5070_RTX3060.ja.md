# 検証済みモデルおよびベンチマーク速度総覧 (RTX 5070 12GB + RTX 3060 12GB)

**言語:** [English](ALL_MODELS_RTX5070_RTX3060.md) | [한국어](ALL_MODELS_RTX5070_RTX3060.ko.md) | 日本語

**NVIDIA GeForce RTX 5070 (`12,227 MiB`, `sm_120`) + RTX 3060 (`12,288 MiB`, `sm_86`)** デュアル GPU 環境（ホスト RAM `30.6 GiB`、CUDA 13.0 コンテナ）で実際に試行・計測した全モデル、エンジン、OOM 境界、実測速度を推定値なしでまとめた記録です。

## 1. モデル・エンジン選定マトリクス

| モデルとエンジン | モード | 検証最大コンテキスト | 代表速度 | ホスト RAM オフロード | 状態 / 手順 |
| --- | --- | ---: | --- | --- | --- |
| **Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` パッチ)** | `split` (`sm_120 + sm_86`) | **768K** (`786,432`) | `pp4096 828 t/s`, `tg struct 158 t/s`, `tg conv 32 t/s`, `T=1 26.8 t/s` | **0 B** (VRAM 100%) | 主力 ([GUIDE](../engines/basalt-v0.10/models/muse-glimmer-1.5/GUIDE.ja.md)) |
| **Qwen4-35B-A3B NVFP4 (`basalt`, Expert-Tier)** | `peer` (5スロット) | **512K** プール (スロット `200K` 検証) | `4K 219 t/s`, `48K 228.5 t/s`, `120K 225.7 t/s`, 5スロット warm 合計 **`338.1 t/s`** | エキスパート約 14-18 GiB | 主力並列 ([GUIDE](../engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ja.md)) |
| **Qwen4-35B-A3B NVFP4 (`basalt`, 5070 単独)** | `solo` | **512K** | `4K 220.0 t/s`, `48K 203.7 t/s`, `120K 197.3 t/s`, `480K 141.1 t/s` | エキスパート約 14-18 GiB | 3060 解放用 ([GUIDE](../engines/basalt-v0.10/models/qwen4-35b-a3b/GUIDE.ja.md)) |
| **Inkling-2-Mini NVFP4 (`basalt`, 5070 単独)** | `solo` | 約 60K 想定 | 検証済み (`int8` / `fp8`) | なし | 保留 ([GUIDE](../engines/basalt-v0.10/models/inkling-2-mini/GUIDE.ja.md)) |
| **Qwen4-35B-A3B UD-IQ4_XS (GGUF / Strata)** | デュアル GPU | **1M** (`1,048,576`) | `4K 109.6 t/s`, `120K 95.3 t/s`, `1M 17.9 t/s` | あり | 退役 (Basalt 比で約 2倍遅い) |
| **Muse Glimmer 1.5 30B INT4-Q4_K (`llama.cpp` CUDA)** | `split-mode layer 9,9` | `128K q8_0` (Vision ON) / `256K q4_0` (Vision OFF) | ロード限界検証済み; `448K` は `q8_0`/`q4_0` とも OOM | なし | 移行済み ([GUIDE](../engines/llama-cpp/models/muse-glimmer-1.5/GUIDE.ja.md)) |
| **InVRAM 12GB-1M (`.g8d`, 約 2.5 bpw)** | 単一 GPU | 1M (公称) | 配備前除外 | - | 除外 (4ビット下限未満) |

## 2. 検証済みモデルパックと SHA-256 一覧

| 系列 | Hugging Face リポジトリ | ファイル名 | サイズ | SHA-256 |
| --- | --- | --- | ---: | --- |
| Muse Glimmer 1.5 (公式) | `jesdga/Muse-Glimmer-1.5-Basalt` | `Muse-Glimmer-1.5-30B-NVFP4.basalt` | 17.98 GiB | `81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e` |
| Muse Glimmer 1.5 (無検閲) | `pfrdn/Muse-Glimmer-1.5-30B-NVFP4-Uncensored-Basalt` | `Muse-Glimmer-1.5-30B-NVFP4-Uncensored.basalt` | 17.982 GiB | `4cdbe76038ec152c90b0c27214aa3a79970500ea32f98437c18c88ef2c134efc` |
| Qwen4-35B-A3B (公式) | `jesdga/Qwen4-35B-A3B-Basalt` | `Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0` |
| Qwen4-35B-A3B (Swift) | `ukisai/Swift-Qwen4-35B-A3B-Basalt` | `Swift-Qwen4-35B-A3B-NVFP4.basalt` | 32.02 GiB | `e8b3afdd3494e4b6230fe15e627bda6fdac972787de7110701f55f3fce307052` |
| Qwen4-35B-A3B (Unbound) | `nokeepai/Qwen4-35B-A3B-Unbound-Basalt` | `Qwen4-35B-A3B-Unbound-NVFP4.basalt` | 32.02 GiB | `bbb7b9e60006ad5665f79d268019fb1d3bb7ec97ab38c3025a12c9ebab294c82` |
| Inkling-2-Mini (公式) | `jesdga/Inkling-2-Mini-Basalt` | `Inkling-2-Mini-NVFP4-MX8.basalt` | 19.61 GB | `28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99` |
| Muse Glimmer 1.5 (GGUF) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15.69 GB | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| Muse Glimmer DFlash-2 (GGUF) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.88 GB | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| Muse Glimmer mmproj (GGUF) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1.66 GB | `7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827` |

備考: `Inkling-2-Mini` と `Qwen4-35B-A3B-Cyber` は複数モデル検証時に確認しましたが、現在は `Muse Glimmer 1.5` と `Qwen4-35B-A3B` を主力に採用しています。

## 3. Muse Glimmer 1.5 30B NVFP4 (`basalt v0.10.0` `a4cfc94f79` パッチ分割)

| 項目 | 単純スカラー FMA | BF16 MMA + T=1 GEMV | 改善幅 / 備考 |
| --- | ---: | ---: | --- |
| DFlash-2 検証 (`T=16`) | 984.42 ms / ウィンドウ | 85.82 ms / ウィンドウ | **11.5倍高速** |
| `T=1` デコード (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | **2.0倍高速** |
| グリーディ一致 (`--spec 0` 対 `--spec 16`) | - | 16 / 16 完全一致 | 検証済み |
| `basalt-bench` `pp4096` / `pp16384` / `pp65536` | - | **828 / 827 / 686 t/s** | 起動完了 6秒 |
| `basalt-bench` `tg conv` / `struct` / `prose` | - | **32 / 158 / 23 t/s** | 採択率 12.9% / 95.0% / 7.9% |
| 実稼働 `basalt serve` (韓国語 + Python) | - | 18.6 tok/s (219 tok / 11.79 s) | 推論トークン込み |
| 限界 `768K` (`nvfp4`, `kv-pool=full`, `reserve=256`) | - | アイドル `10,632 / 10,957 MiB` | 15,773 tok ピーク `10,638 / 10,973 MiB` (`19.69 s`) |

## 4. Qwen4-35B-A3B NVFP4 (`basalt` PEER 対 Solo 対 GGUF Strata, 4K-480K)

| コンテキスト | Strata GGUF (`UD-IQ4_XS`) TTFT / Prefill / Decode | Basalt 5070 Solo TTFT / Prefill / Decode | Basalt 5070+3060 PEER TTFT / Prefill / Decode | PEER 対 Strata |
| --- | --- | --- | --- | --- |
| `4K` | 1.91s / 2,224.8 / **109.6 t/s** | 0.63s / 6,877.4 / **220.0 t/s** | 0.67s / 6,354.5 / **219.0 t/s** | Prefill 2.86倍 / **Decode 2.00倍** |
| `48K` | 12.64s / 3,985.5 / **101.5 t/s** | 4.16s / 12,189.7 / **203.7 t/s** | 4.62s / 11,115.9 / **228.5 t/s** | Prefill 2.79倍 / **Decode 2.25倍** |
| `120K` | 32.63s / 3,763.2 / **95.3 t/s** | 10.76s / 11,574.0 / **197.3 t/s** | 11.25s / 11,062.3 / **225.7 t/s** | Prefill 2.94倍 / **Decode 2.37倍** |
| `256K` | - | 25.69s / 10,491.0 / **164.1 t/s** | 27.08s / 10,148.0 / **192.6 t/s** | NIAH 6/6 合格 |
| `384K` | - | 42.68s / 9,541.6 / **144.4 t/s** | 44.97s / 9,065.9 / **153.5 t/s** | NIAH 6/6 合格 |
| `480K` | - | 72.63s / 7,013.0 / **141.1 t/s** | 119.85s / 4,256.7 / **145.0 t/s** | NIAH 6/6 合格 |

Strata GGUF 限界探索 (`128K`-`1M` 全通過): `128K` `102.0 t/s` (`2.10s`)、`192K` `92.7 t/s`、`256K` `90.8 t/s`、`384K` `44.5 t/s`、`512K` `42.9 t/s`、`768K` `29.7 t/s`、`1M` `17.9 t/s` (`7.30s` TTFT、RAM 空き `6,678 MiB`)。

## 5. Qwen4-35B-A3B 1-5スロット並列拡張 (`basalt` PEER, 200K ウェーブ)

| 構成 | 1ストリーム基準 | 16K warm 合計 (単体) | 48K warm 合計 (単体) | 120K warm 合計 (単体) | NIAH | 最大 VRAM (5070 / 3060) | 最小 RAM 空き |
| --- | ---: | ---: | ---: | ---: | :---: | --- | ---: |
| PEER 1スロット | 223.8 t/s | 187.5 (187.5) | 186.1 (186.0) | 191.3 (191.3) | 11/11 | 11,280 / 9,944 MiB | 6,155 MiB |
| PEER 2スロット | 219.3 t/s | 256.8 (134.9) | 271.3 (139.3) | 249.8 (133.2) | 19/19 | 11,284 / 9,904 MiB | 6,404 MiB |
| PEER 3スロット | 171.5 t/s | 222.2 (98.3) | 317.4 (107.2) | 71.6 (61.1) | 27/27 | 11,282 / 9,908 MiB | 6,069 MiB |
| PEER 4スロット | 214.6 t/s | 336.2 (87.7) | 294.3 (79.5) | 191.4 (52.8) | 35/35 | 11,292 / 9,906 MiB | 6,108 MiB |
| **PEER 5スロット** | **228.2 t/s** | **338.1 (75.2)** | **286.2 (64.0)** | **205.2 (42.4)** | **43/43** | 11,296 / 9,906 MiB | 6,599 MiB |

- 1-5スロット合計 NIAH: **`135 / 135` (100%)**、補助 AI エラー `0件`。
- `512K` KV プールでは同時アクティブ KV 合計を **`~400K` 以内**に保つと退避による急低下 (`200K x 5` の `8.6 / 12.0 t/s`) を防げます。
- 3スロット A/B (`Solo` 対 `PEER`): cold 合計デコードが `147.1 t/s` から `232.9 t/s` に向上しました。
- プレフィックスキャッシュ RAG warm ターン: Solo `6.73s -> 0.518s` (**-92.3%** TTFT)、PEER `6.925s -> 0.406s` (**-94.1%** TTFT)。
- 長文 `440K` 検証: Solo `51.863s / 122.3 t/s`、PEER `71.154s / 157.7 t/s`。

## 6. Muse Glimmer 1.5 (`llama.cpp` CUDA `sm_86;120a` GGUF) メモリ適合ログ

| 試行 | コンテキスト / KV | 分割比 | Vision | 3060 補助 AI | 結果 |
| --- | --- | --- | --- | --- | --- |
| 1 | `256K` | `11,7` | ON | 4種稼働 (`6,255 MiB`) | GPU 1 OOM (必要 `5,655.68 MiB` / 空き `5,658 MiB`) |
| 2 | `256K` | `9,9` | ON | 3種稼働 (TTS 除く) | `dflash` GPU 1 OOM (`526.56 / 465.41 MiB`) |
| **3** | **`128K q8_0`** | **`9,9`** | **ON** | **0種 (停止)** | **合格 (`11,344 / 10,547 MiB`、合計 `21,891 MiB`)** |
| 4 | `448K q8_0` | `9,9` | OFF | 0種 (停止) | GPU 0 OOM (`878.87 MiB`、`dflash` ロード失敗) |
| 5 | `448K q4_0` | `9,9` | OFF | 0種 (停止) | GPU 1 OOM (`526.56 / 465.41 MiB`) |
| 6 | `256K q4_0` | `9,9` | OFF | 0種 (停止 / CPU) | 目標設定 (`128K q8_0` 比 KV `1.06倍`) |

結果: パッチ済み `basalt v0.10.0` (`768K`、`nvfp4`、`vision=dynamic`、`10.63 / 10.96 GiB`) が `llama.cpp` GGUF の上限を **3倍のコンテキスト長** で上回り、動的ビジョンも維持できました。

### Basalt v0.10.0 (`build a4cfc94f79`, 175W) 統合 `basalt-bench` 実測スナップショット

| シナリオ | サイズ | 準備 / 所要 | `pp4096` (wall) | `pp16384` (wall) | `tg conv` (採択 / 長さ) | `tg struct` (採択 / 長さ) | `tg prose` (採択 / 長さ) |
| --- | ---: | --- | ---: | ---: | --- | --- | --- |
| `Qwen4-35B-A3B` PEER (`5070+3060`) | 32.02 GiB | 18 s / 47 s | **7,718** (6,661) | **12,867** (11,239) | **263** (`60.0%` / `2.74`) | **594** (`93.4%` / `6.91`) | **227** (`51.9%` / `2.33`) |
| `Qwen4-35B-A3B` Solo (`5070`) | 32.02 GiB | 13 s / 39 s | **7,747** (7,074) | **12,887** (12,114) | **247** (`52.6%` / `2.46`) | **612** (`92.7%` / `6.92`) | **226** (`48.4%` / `2.06`) |
| `Muse Glimmer 1.5 30B` `SPLIT_AMPERE` | 17.98 GiB | 6 s / 150 s | **894** (885) | **891** (888) | **33** (`12.5%` / `14.87`) | **165** (`93.2%` / `14.89`) | **25** (`8.2%` / `14.93`) |
| `Gemma-4-12B-it-F8` Solo (`5070`) | 13.40 GiB | 3 s | - | - | - | - | `blk.47.ffn_gate` OOM (単一 12 GB FP8 上限) |

## 7. 補助 AI 共存 VRAM 実測 (GPU 対 CPU オーバーライド)

| サービス | モデル | RTX 3060 VRAM (GPU モード) | Qwen4 PEER 競合時遅延 | CPU オーバーライド VRAM |
| --- | --- | ---: | --- | ---: |
| Embed | `embeddinggemma-2-Q8_0.gguf` | 760 MiB | 平均 6.5 ms (`0` エラー) | **0 MiB** |
| STT | `whisper-server` | 888 MiB | - | **0 MiB** |
| Rerank | `mmarco` | 350 MiB | 平均 4.9 ms (`0` エラー) | **0 MiB** |
| TTS (重量級) | `Qwen3-TTS-12Hz-1.7B` (`bf16`) | 4,232 MiB | オンデマンド | **0 MiB** (CPU TTS) |

重量級 `Qwen3-TTS` を除く 3種合計は **`1,998 MiB`** で Qwen4-35B-A3B PEER と安定共存します。**Muse Glimmer 1.5 `768K`** を常用する場合は補助 AI を CPU 実行 (`0 MiB` VRAM) にして、デュアル 12GB の全容量 (`24.5 GiB`) を LLM に割り当てます。
