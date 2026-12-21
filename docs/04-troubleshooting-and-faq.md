# 04. Troubleshooting & FAQ (`sm_120 + sm_86` Mixed GPUs)

**Languages:** English | [한국어](ko/04-troubleshooting-and-faq.md) | [日本語](ja/04-troubleshooting-and-faq.md)

## 1. `no kernel image is available for execution on the device`

- **Cause:** `museglimmer_kernels` compiled without `sm_86` cubins even when other translation units included them.
- **Fix:** Confirm `patch_basalt_v10_muse_ampere.py --apply` ran cleanly before CMake configure, rebuild with `-DSPLIT_AMPERE=ON -DPEER_AMPERE=ON`, and run `bash scripts/check_mixed_gpu_env.sh --basalt-bin "$BASALT_ROOT/src/bin/basalt"`.

## 2. `cuBLAS 13 did not load` / missing `libcublasLt.so.13`

- **Cause:** Running the compiled binary directly on a Linux host that only carries CUDA 12.x runtime libraries.
- **Fix:** Run inside the CUDA 13.0.3 container (`docker/Dockerfile.cuda13-builder`) with `-e LD_LIBRARY_PATH=/usr/local/cuda/lib64`.

## 3. `window gemm: occupancy` or `window gemm: pack: invalid resource handle`

- **Cause:** Unpatched occupancy check queried `cuda1` (`sm_86`) instead of `plan_dev` (`cuda0`, `sm_120`), or DFlash-2 tap event creation (`tap_sent_`, `tap_used_`) was accidentally guarded out on secondary cards.
- **Fix:** Re-apply `patch_basalt_v10_muse_ampere.py` at the pinned commit listed in `engines/basalt-v0.10/UPSTREAM_PIN.json`.

## 4. `split and tensor run on sm_120 cards`

- **Cause:** Either `-DSPLIT_AMPERE=ON` was omitted at configure time, or the selected model's `adapter.cpp` does not declare `split_ampere = true`.
- **Fix:** Rebuild via `bash scripts/setup_mixed_gpu.sh build-basalt` (`-DSPLIT_AMPERE=ON -DPEER_AMPERE=ON`).

## 5. Single-12GB OOM on Dense FP8 12B Models (`Gemma-4-12B-it-F8`)

- **Measured behavior:** On a single `12,227 MiB` RTX 5070 (`build a4cfc94f79`, Solo), `Gemma-4-12B-it-F8.basalt` (`13.40 GiB`) fails at `blk.47.ffn_gate` (`out of device memory`).
- **Fix:** Run dense 12B FP8 packs on a 16 GB+ main card, switch to FP4 quantization, or use `Muse Glimmer 1.5` (`split`) / `Qwen4-35B-A3B` (`peer`/`solo`). Check fit ahead of time with `python3 scripts/mixed_gpu_planner.py`.

## 6. `btop` `Free` Looks Tiny & `512K` KV Eviction Cliff on 32 GB RAM

- **`btop` `Free` vs `Available`:** With `resident-experts: true` and `ulimits.memlock: -1`, Linux page cache consumes `Free`; real headroom is **`Available`** (minimum `6,599 MiB` observed across 5-slot sweeps).
- **Eviction cliff:** In a `512K` KV pool on `30.6 GiB` host RAM, keep total active KV across all concurrent slots at or below **`~400K`** (simultaneous `200K x 5` waves dropped to `~12 t/s`).

## 7. Consumer PCIe x4 Secondary Slot Reality

- Most consumer motherboards wire the secondary GPU slot through the chipset at **PCIe x4** (no NVLink/P2P).
- Use **`split`/`peer`** when you want to push larger models (`Muse 768K`, `Qwen4 5-slot`) across both cards.
- Use **`solo`** on the x16 card and dedicate the RTX 3060 12GB to independent low-traffic sub-models (Embedding, STT, TTS, Reranker, SDXL) via companion repo [Support-3060-GPU](https://github.com/DoHyunBak/Support-3060-GPU) when you want zero x4 bandwidth contention.

## 8. Hot-Switching `Qwen4-35B-A3B` and `Muse-Glimmer-1.5` in One Container

With `docker/compose.unified-router.yml` and `engines/basalt-v0.10/unified-router.example.json` (`max-loaded-models: 1`), switch models cleanly via HTTP without restarting Docker:

```bash
curl -fsS -X POST http://127.0.0.1:18990/v1/load \
  -H "Content-Type: application/json" \
  -d '{"model":"Muse-Glimmer-1.5"}'
```

## 9. Docker Multi-GPU UUID Quoting & Ordering

Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so container `GPU 0` stays mapped to Blackwell (`sm_120`), and wrap comma-separated UUIDs inside inner quotes for `docker run`:

```bash
--gpus "\"device=$GPU_BLACKWELL,$GPU_AMPERE\"" \
-e CUDA_DEVICE_ORDER=PCI_BUS_ID \
-e CUDA_VISIBLE_DEVICES="$GPU_BLACKWELL,$GPU_AMPERE"
```
