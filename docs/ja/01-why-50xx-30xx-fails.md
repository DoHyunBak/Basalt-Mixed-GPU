# 01. `basalt v0.10.0` で RTX 50xx (`sm_120`) と RTX 30xx (`sm_86`) の混在分割が失敗する理由

Muse Glimmer 1.5 30B NVFP4 を Blackwell メインカード (`sm_120`、例: RTX 5070) と Ampere セカンダリカード (`sm_86`、例: RTX 3060) に分割すると、7つのエラーが順番に発生します。この文書では各根本原因と `patch_basalt_v10_muse_ampere.py` による修正をまとめます。

**言語:** [English](../01-why-50xx-30xx-fails.md) | [한국어](../ko/01-why-50xx-30xx-fails.md) | 日本語

## 1. `attn_prompt.cu` の `sm_120` 専用 TMA 命令

- **症状:** `sm_86` 向けコンパイルが失敗するか、実行時に `no kernel image is available for execution on the device` が発生します。
- **原因:** `src/models/museglimmer/kernels/attn_prompt.cu` は Ampere 非対応の Blackwell TMA (`cp.async.bulk.tensor`) 命令を使用しています。
- **修正:** `attn_prompt.cu` は `sm_120` 専用に保ち、実行デバイスが `sm_86` の場合 (`amp_current_device_is_ampere()`) は `KvType::F16`、`F8`、`I8`、`N4` 対応の非TMA FlashAttention-2 カーネル `amp_attn_prompt(...)` (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`) へディスパッチします。

## 2. `gpu_select.cpp` が非メインアーキテクチャの分割カードを拒否する

- **症状:** 起動時に `split and tensor run on sm_120 cards` と出力され Ampere カードが拒否されます。
- **原因:** `gpu_select.cpp` は `GpuMode::Split` で `gpu_main_supported(g)` のみを検証し、Ampere フォールバックを持つモデルを識別できませんでした。
- **修正:** `CMakeLists.txt` と `cmake/core_libs.cmake` に `-DSPLIT_AMPERE=ON` を追加し、`cuda_cc_split_compiled(major, minor)` と `GpuModes::split_ampere` を導入して、`split_ampere = true` を宣言するモデル (`adapter.cpp`) でのみ `sm_86` セカンダリ分割を許可します。

## 3. CMake の読み込み順により `museglimmer_kernels` から `sm_86` cubin が抜ける

- **症状:** 最終バイナリ (`cuobjdump --list-elf basalt`) には `sm_86` が含まれるのに、最初のレイヤーで `museglimmer amp_w4a16_gemm: no kernel image is available for execution on the device` で停止します。
- **原因:** `cmake/core_libs.cmake` の `BASALT_PEER_ARCH_FLAGS` が `museglimmer_kernels` に適用されず、`elementwise.cu.o` だけが `sm_120 sm_80 sm_86` を持ち、`ampere_split.cu.o`、`attn.cu.o`、`attn_mma.cu.o`、`glue.cu.o` は `sm_120` のみになっていました。
- **修正:** `src/models/museglimmer/museglimmer.cmake` で `add_library(museglimmer_kernels ...)` より前に `ampere_split.cu`、`attn.cu`、`attn_mma.cu`、`glue.cu` へ `COMPILE_OPTIONS` (`--generate-code=arch=compute_86,code=sm_86` および `compute_80,code=sm_80`) を直接設定し、`attn_prompt.cu` は除外します。

## 4. `window_gemm.cu` が誤ったデバイスで occupancy を問い合わせる

- **症状:** 重みのロード完了直後に `window gemm: occupancy: no kernel image is available for execution on the device` が発生します。
- **原因:** `active_blocks()` がプランニング対象の `plan_dev` (`cuda0` = `sm_120`) ではなくカレントデバイス (`cuda1` = `sm_86`) 上で `cudaOccupancyMaxActiveBlocksPerMultiprocessor` を呼んでいました。
- **修正:** `window_gemm.cu` に RAII `RestoreDev` ガードを追加し、occupancy 取得中のみ `plan_dev` へ切り替えてスコープ終了時に元デバイスへ戻します。

## 5. `MainCardBlas` の無効化とともに DFlash-2 タップイベント作成が抜ける

- **症状:** ドラフター有効でロード完了後、最初のデコードステップで `window gemm: pack: invalid resource handle` が発生します。
- **原因:** `PromptPath::init` のセカンダリカード処理全体を `!ampere_` で囲ったため、DFlash-2 に必要な `tap_sent_`、`tap_used_` CUDA イベントが作成されていませんでした。
- **修正:** 外側の `if (m.cut().split() && dev != m.device())` ブロックは残し、`MainCardBlas` 初期化のみを `if (!ampere_)` で囲むことで、セカンダリカードでも常にタップイベントが作成されるようにしました。

## 6. C++20 の `void* dact_` キャストエラーと境界 `l0_attn_norm_` コピー

- **症状:** `PromptPath::forward_ampere` で `invalid conversion from 'void*' to 'uint16_t*'` コンパイルエラーが発生し、さらに分割先カード先頭レイヤーの norm 重みがローカルに存在しません。
- **原因:** `dact_` が `void*` 型で保持されており、分割先カードの先頭レイヤーはプリフィル時にローカルメモリ上の `attn_norm` を参照します。
- **修正:** `static_cast<uint16_t*>(dact_)` に明示キャストし、`PromptPath::init_ampere_l0_norm(m, card, err)` を追加して `split_forward.cpp` で `cudaMemcpyPeer` により一度だけ境界 norm テンソルをコピーします。

## 7. ホスト側 CUDA 13 ローダーパス、`/tmp` 容量、Docker UUID CSV クォート

- **ホスト側の `libcublasLt.so.13` 不足:** CUDA 13 ランタイムのないホスト上で直接実行すると `cuBLAS 13 did not load` で停止します。CUDA 13 コンテナ内で `-e LD_LIBRARY_PATH=/usr/local/cuda/lib64` を指定して実行してください。
- **コンテナの `/tmp` 容量:** エンジンログや一時ファイル用に `--tmpfs /tmp:rw,size=8g`（スモークテストは最低 `2g`）をマウントします。
- **Docker 複数 GPU UUID 指定:** 2枚の UUID を渡す場合は `device=...` の外側をさらにクォートします:
  `--gpus "\"device=$GPU_BLACKWELL,$GPU_AMPERE\""` と `-e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES="$GPU_BLACKWELL,$GPU_AMPERE"`。
