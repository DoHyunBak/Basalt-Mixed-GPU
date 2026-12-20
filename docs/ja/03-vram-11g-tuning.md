# 03. デュアル 12GB GPU を安全に約 11 GiB まで使い切る

RTX 5070 (`12,227 MiB`) と RTX 3060 (`12,288 MiB`) は合計約 `24.5 GiB` の VRAM を持ちます。この文書では `basalt v0.10.0` の `--gpu-mode split` における VRAM 配分の仕組みと、OOM なしで `kv-pool=full` のまま **768K コンテキスト (`786,432`)** を動かす方法を解説します。

**言語:** [English](../03-vram-11g-tuning.md) | [한국어](../ko/03-vram-11g-tuning.md) | 日本語

## システム RAM が空く理由 (大型 MoE モデルとの違い)

30B 級の MoE パック (約 32 GiB) はエキスパート重みの一部をホスト RAM (`resident-experts`) に退避させます。Muse Glimmer 1.5 30B NVFP4 + DFlash-2 は **16.33 GiB** のデンス重み (本体 `14.59 GiB` + ドラフター `1.74 GiB`) のため、**重みと KV キャッシュの 100% がデュアル 12GB VRAM 内に収まり、RAM オフロードは 0 バイト**です。

## `split.cpp` による各カードの予算計算

`src/models/museglimmer/split.cpp` は以下の項目から分割位置を決定します。

- **`main_fixed_bytes` (カード 0):** 埋め込み、最終 norm、LM ヘッド、DFlash-2 ドラフター、セッション固定ワークスペース、および **`vision_room`** (`"vision": "dynamic"` 時は約 800 MiB)。
- **`card_fixed_bytes` (全カード):** プリフィル作業領域、回転テーブル、cuBLAS バッファ、`kCardSlack`、スロット別 CUDA グラフメモリ (`kSessionGraphs`)。
- **`main_reserve`:** `engine.vram-reserve-mib` で制御します。
- **`kv-pool: "full"`:** 起動時に KV プールを事前確保し、長文プリフィル時のピーク VRAM 上昇を抑えます。

## `vision=dynamic` で 512K `fp8` / `int8` が拒否された理由

`vram-reserve-mib=256` と `vision=dynamic` を有効にした状態では、カード 1 (RTX 3060、レイヤー 19-51) の固定割り当て後の空き容量は `11.0 GiB` でした。

| 試行設定 | 結果 | エンジン理由 |
| --- | --- | --- |
| `int8`、`512K`、`reserve=256`、`vision=dynamic` | スキップ | GPU 1 必要 `11.6 GiB`、空き `11.0 GiB` |
| `fp8`、`512K`、`reserve=256`、`vision=dynamic` | スキップ | GPU 1 必要 `11.5 GiB`、空き `11.0 GiB` |
| `nvfp4`、`512K`、`reserve=512`、`vision=dynamic` | 採用 | アイドル `10,280 / 10,401 MiB`、6K プリフィル OK (`7.92 s`) |
| **`nvfp4`、`768K`、`reserve=256`、`vision=dynamic`** | **採用** | **アイドル `10,632 / 10,957 MiB`、15.7K プリフィル OK (`19.69 s`)** |

## 実測プリフィル余裕量 (768K、`nvfp4`、`kv-pool=full`)

| カード | アイドル使用量 | ピーク使用量 (15,773トークン プリフィル) | 増加分 | アイドル残り空き |
| --- | ---: | ---: | ---: | ---: |
| RTX 5070 (`12,227 MiB`) | 10,632 MiB | 10,638 MiB | +6 MiB | 1,143 MiB |
| RTX 3060 (`12,288 MiB`) | 10,957 MiB | 10,973 MiB | +16 MiB | 955 MiB |

`kv-pool=full` でプールを事前確保し、タイル化されたプリフィルバッファサイズが固定されているため、15.7K トークンのプリフィルでも GPU 0 は **+6 MiB**、GPU 1 は **+16 MiB** の増加に留まりました。

## トレードオフ調整項目

- **`fp8` や `int8` KV 精度が必要な場合:** `"vision": "off"` でカード 0 の `vision_room` を解放するか、`"max-context"` を `512K` 未満に下げ、必要に応じて `"gpu-share"` を調整してください。
- **デスクトップ画面出力と併用する場合:** `"vram-reserve-mib": 256` 以上を維持し、ヘッドレス環境でさらに下げる前に `benchmarks/stream_bench.py --nvidia-smi` で `4K..256K` ピーク VRAM を実測してください。
