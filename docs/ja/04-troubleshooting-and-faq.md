# 04. トラブルシューティング・FAQ (`sm_120 + sm_86` 混在 GPU)

**言語:** [English](../04-troubleshooting-and-faq.md) | [한국어](../ko/04-troubleshooting-and-faq.md) | 日本語

## 1. `no kernel image is available for execution on the device`

- **原因:** 他ファイルに `sm_86` が含まれていても `museglimmer_kernels` が `sm_86` なしでビルドされた状態です。
- **対策:** CMake 設定前に `patch_basalt_v10_muse_ampere.py --apply` を適用し、`-DSPLIT_AMPERE=ON -DPEER_AMPERE=ON` で再ビルド後、`bash scripts/check_mixed_gpu_env.sh --basalt-bin "$BASALT_ROOT/src/bin/basalt"` で検証してください。

## 2. `cuBLAS 13 did not load` / `libcublasLt.so.13` 不足

- **原因:** CUDA 12.x ランタイムのみのホストでバイナリを直接実行しています。
- **対策:** CUDA 13.0.3 コンテナ (`docker/Dockerfile.cuda13-builder`) 内で `-e LD_LIBRARY_PATH=/usr/local/cuda/lib64` を指定して実行してください。

## 3. `window gemm: occupancy` / `window gemm: pack: invalid resource handle`

- **原因:** 未パッチ状態では occupancy 取得が `plan_dev` (`cuda0`, `sm_120`) ではなく `cuda1` (`sm_86`) で呼ばれるか、DFlash-2 タップイベント (`tap_sent_`, `tap_used_`) の生成が省略されます。
- **対策:** `engines/basalt-v0.10/UPSTREAM_PIN.json` に固定されたコミットで `patch_basalt_v10_muse_ampere.py` を再適用してください。

## 4. `split and tensor run on sm_120 cards`

- **原因:** `-DSPLIT_AMPERE=ON` が未指定、またはモデルの `adapter.cpp` が `split_ampere = true` を宣言していません。
- **対策:** `bash scripts/setup_mixed_gpu.sh build-basalt` で `-DSPLIT_AMPERE=ON -DPEER_AMPERE=ON` を有効化してビルドしてください。

## 5. 単一 12GB カードでの FP8 12B デンスモデル OOM (`Gemma-4-12B-it-F8`)

- **実測:** 単一 `12,227 MiB` RTX 5070 (`build a4cfc94f79`, Solo) では `Gemma-4-12B-it-F8.basalt` (`13.40 GiB`) が `blk.47.ffn_gate` で OOM になります。
- **対策:** 16 GB 以上のメイン GPU または FP4 量子化パックを使い、12 GB デュアル環境では `Muse Glimmer 1.5` (`split`) または `Qwen4-35B-A3B` (`peer`/`solo`) を選んでください。事前確認は `python3 scripts/mixed_gpu_planner.py` を使用できます。

## 6. `btop` の `Free` 不足表示と 32 GB RAM `512K` KV 退避の急低下

- **`Free` と `Available`:** `resident-experts: true` 時はページキャッシュで `Free` が小さく見えますが、実際の余裕は **`Available`** (5スロット最小 `6,599 MiB`) です。
- **退避低下:** `30.6 GiB` RAM 上の `512K` プールでは、同時アクティブ KV 合計を **`~400K` 以内**に保ってください (`200K x 5` 同時実行は約 `12 t/s` へ低下)。

## 7. 一般マザーボードの PCIe x4 サブスロット運用

- 一般向けマザーボードのサブスロットはチップセット経由 **PCIe x4** (NVLink/P2P なし) です。
- 大型モデル (`Muse 768K`, `Qwen4 5スロット`) を 2 枚で動かす場合は **`split`/`peer`** を使います。
- x4 帯域競合を避ける日常運用ではメイン x16 カードを **`solo`** にし、RTX 3060 12GB をサブモデル専任 (Embedding, STT, TTS, Reranker, SDXL — [Support-3060-GPU](https://github.com/DoHyunBak/Support-3060-GPU)) にしてください。

## 8. 単一コンテナでの `Qwen4-35B-A3B` / `Muse-Glimmer-1.5` ホット切替

`docker/compose.unified-router.yml` と `engines/basalt-v0.10/unified-router.example.json` (`max-loaded-models: 1`) を使えばコンテナ再起動なしで切り替え可能です。

```bash
curl -fsS -X POST http://127.0.0.1:18990/v1/load \
  -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5"}'
```

## 9. Docker マルチ GPU UUID の引用と順序固定

コンテナ内の `GPU 0` が常に Blackwell (`sm_120`) を指すよう `CUDA_DEVICE_ORDER=PCI_BUS_ID` を指定し、`docker run` では UUID を二重引用します。

```bash
--gpus "\"device=$GPU_BLACKWELL,$GPU_AMPERE\"" \
-e CUDA_DEVICE_ORDER=PCI_BUS_ID \
-e CUDA_VISIBLE_DEVICES="$GPU_BLACKWELL,$GPU_AMPERE"
```
