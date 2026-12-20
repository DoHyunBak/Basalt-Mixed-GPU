# 02. Ampere BF16 Tensor Core MMA カーネル (`ampere_split.cu`)

512K 以上の DFlash-2 構成では、セカンダリ側の Ampere カード (`sm_86`) がレイヤー 19-51 の NVFP4 重み x BF16 アクティベーション演算を担当します。単純なスカラー実装でも動作はしますが、DFlash-2 投機的検証ウィンドウ (`T=16`) で深刻なボトルネックになります。

**言語:** [English](../02-ampere-bf16-mma.md) | [한국어](../ko/02-ampere-bf16-mma.md) | 日本語

## 単純スカラー FMA 実装が遅かった理由

初期の行単位スカラー実装は NVFP4 グループを FP32 レジスタへ展開し、スカラー FMA で `T` トークンを累積していました。

- 複数トークン累積器が 64 個超の FP32 レジスタを占有し、ローカルメモリへのスピルが発生しました。
- DFlash-2 検証 (`verify-window=16`) が **984.42 ms / ウィンドウ** に達し、投機的デコードの利点が失われました。
- 単一トークンデコード (`T=1`、`--spec 0`) も **13.6 tok/s** に留まっていました。

## `ampere_split.cu` のデュアルパス設計

### パス A: `amp_w4a16_mma_kernel` (`T >= 2`、BF16 Tensor Core)

- **ブロック構成:** 4ワープ (128スレッド)、1ワープあたり出力16行 (**64行/ブロック**)、`kStep = 64`、タイルあたり 8 または 16 トークン。
- **バンクコンフリクト回避共有メモリタイル:** `__shared__ __align__(16) uint16_t s_act[kTN][kLdAct]` で `kLdAct = kStep + 8 = 72` `uint16_t` (**144バイト/行**、16バイトアライン) とし、共有メモリバンク衝突を防ぎます。
- **オンザフライ NVFP4 -> BF16x2 逆量子化:** `amp_byte_to_bf16x2(byte, s_scaled)` が `kv_fp4.cuh` と同一のビット配置 (`(code & 8) << 12 | (code & 7) << 9`) で E2M1 ニブルを変換し、`__floats2bfloat162_rn` で丸めた直後に MMA を実行します。
- **Tensor Core 命令:** `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (`amp_mma_bf16_m16n8k16`)。
- **融合 SwiGLU レジスタ再利用:** `n=2` MLP 投影で gate と up タイルを順次実行し、スピルなしで累積レジスタを再利用します。

### パス B: `amp_w4a16_gemv_t1_kernel` (`T == 1`、バリアフリー GEMV)

- 単一トークンデコードでは共有メモリステージングと `__syncthreads()` を完全に排除します。
- 16バイトアライン結合 `uint4` ロードで BF16 アクティベーション (`a0`、`a1`) を読み込み、`amp_bf16x2_to_f32x2` へ変換します。
- 16要素ごとの内積 (`amp_dot16_raw`) に E4M3 グループスケールを掛け、単一のワープシャッフル合算 (`amp_warp_sum`) で出力します。

## 数値およびパリティ検証

- **中心化 RMSNorm 確認:** 上流 `src/models/museglimmer/kernels/glue.cu` の RMSNorm 重みが事前中心化 (`1 + w`) 済みであり、`amp_rms_norm_bf16` と一致することを確認しました。
- **グリーディ一致:** `conv.ids` フィクスチャ上で `--spec 0` (純粋 `T=1` GEMV) と `--spec 16` (DFlash-2 `T=16` BF16 MMA) が **16 / 16 トークン完全一致**しました (`spec0_vs_spec16_exact_match=True`)。

## 実測高速化 (RTX 5070 12GB + RTX 3060 12GB、512K、`--kv nvfp4`)

| 指標 | 改善前 (スカラー FMA) | 改善後 (BF16 MMA + T=1 GEMV) | 倍率 |
| --- | ---: | ---: | ---: |
| DFlash-2 検証 (`T=16`) | 984.42 ms / ウィンドウ | 85.82 ms / ウィンドウ | **11.5倍** |
| `T=1` デコード (`--spec 0`) | 13.6 tok/s | 26.8 tok/s | **2.0倍** |
| `basalt-bench tg struct` | - | 158 tok/s (採択率 95.0%) | 検証済み |
