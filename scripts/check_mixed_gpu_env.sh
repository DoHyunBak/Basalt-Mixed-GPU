#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
# Read-only host readiness check for Blackwell + Ampere/Ada/Hopper/Blackwell rigs without printing GPU UUIDs.
set -euo pipefail

BASALT_BIN=""
IMAGE="${BASALT_BUILDER_IMAGE:-basalt-mixed-gpu:cuda13-py312}"
EXPECT_ARCHS="auto"

usage() {
  cat <<'EOF'
Usage: bash scripts/check_mixed_gpu_env.sh [--basalt-bin PATH] [--image TAG] [--expect-archs LIST]

Checks docker, git, python3, nvidia-smi (without printing UUIDs), compute capabilities
(Blackwell 12.x, Ampere 8.0/8.6, Ada 8.9, Hopper 9.0), host MemAvailable,
GPU_PRIMARY/GPU_SECONDARY (or legacy GPU_BLACKWELL/GPU_AMPERE) env var presence (values hidden),
and optional cubin verification inside the basalt binary.

Options:
  --basalt-bin PATH    Verify embedded cubins inside the given basalt binary
  --image TAG          Docker image carrying cuobjdump (default: basalt-mixed-gpu:cuda13-py312)
  --expect-archs LIST  auto, none, or semicolon/comma subset of 80;86;89;90 (default: auto)
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --basalt-bin)   shift; BASALT_BIN="${1:?--basalt-bin requires a file path}" ;;
    --image)        shift; IMAGE="${1:?--image requires a docker image tag}" ;;
    --expect-archs) shift; EXPECT_ARCHS="${1:?--expect-archs requires a value}" ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "[error] unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

echo "=== [1/4] Host tools ==="
for tool in docker git python3 nvidia-smi; do
  if command -v "$tool" >/dev/null 2>&1; then
    echo " - [ok] $tool found"
  else
    echo " - [missing] $tool" >&2
    exit 1
  fi
done
if docker info >/dev/null 2>&1; then
  echo " - [ok] docker daemon reachable"
else
  echo " - [error] docker daemon is not reachable" >&2
  exit 1
fi

echo "=== [2/4] GPU topology & VRAM headroom (no UUIDs queried) ==="
gpu_csv="$(nvidia-smi --query-gpu=index,name,compute_cap,memory.used,memory.free,memory.total,driver_version --format=csv,noheader)"
gpu_count=0
has_bw=0
has_amp=0
has_ada=0
has_hop=0
has_old=0
detected_raw=""
while IFS=',' read -r idx name cc used free total drv; do
  [ -n "${idx:-}" ] || continue
  gpu_count=$((gpu_count + 1))
  cc_clean="${cc// /}"
  echo " - GPU ${idx}: ${name# } | cc=${cc_clean} | used=${used# } | free=${free# } | total=${total# } | driver=${drv# }"
  case "$cc_clean" in
    12.*) has_bw=1 ;;
    8.0)  has_amp=1; detected_raw="${detected_raw} 80" ;;
    8.6)  has_amp=1; detected_raw="${detected_raw} 86" ;;
    8.9)  has_ada=1; detected_raw="${detected_raw} 89" ;;
    9.0)  has_hop=1; detected_raw="${detected_raw} 90" ;;
    *)    has_old=1 ;;
  esac
done <<< "$gpu_csv"

rec_archs="$(printf '%s\n' $detected_raw | grep -E '^(80|86|89|90)$' | sort -un | paste -sd ';' - || true)"
if [ -z "$rec_archs" ]; then
  rec_archs="none"
fi

if [ "$has_bw" -eq 1 ] && { [ "$has_amp" -eq 1 ] || [ "$has_ada" -eq 1 ] || [ "$has_hop" -eq 1 ]; }; then
  echo " - [ok] detected Blackwell (12.x) + compatible secondary GPU(s) (amp=${has_amp}, ada=${has_ada}, hop=${has_hop})"
  echo " - [next] bash scripts/setup_mixed_gpu.sh all --secondary-archs ${rec_archs}"
  echo " - [next] python3 scripts/mixed_gpu_planner.py --list-presets"
elif [ "$has_bw" -eq 1 ] && [ "$gpu_count" -ge 2 ] && [ "$has_old" -eq 0 ]; then
  echo " - [ok] detected multi-Blackwell topology (count=${gpu_count})"
  echo " - [next] bash scripts/setup_mixed_gpu.sh all --secondary-archs none"
else
  echo " - [note] mixed Blackwell + CC >= 8.0 pair not fully detected (count=${gpu_count}, bw=${has_bw}, amp=${has_amp}, ada=${has_ada}, hop=${has_hop}, legacy=${has_old})"
fi
if [ "$has_old" -eq 1 ]; then
  echo " - [warn] GPU with compute capability < 8.0 detected; BF16 MMA split requires CC >= 8.0 (Turing sm_75 is unsupported)."
fi

echo "=== [3/4] Host RAM & env var presence (values hidden) ==="
if [ -r /proc/meminfo ]; then
  mem_avail_mib="$(awk '/^MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)"
  echo " - MemAvailable: ${mem_avail_mib} MiB"
  if [ "$mem_avail_mib" -lt 24000 ]; then
    echo " - [note] For Qwen4-35B-A3B on 32 GB class RAM, keep concurrent active KV <= ~400K."
  fi
fi
if [ -n "${GPU_PRIMARY:-}" ] || [ -n "${GPU_BLACKWELL:-}" ]; then
  echo " - [ok] primary GPU env var is set (GPU_PRIMARY or GPU_BLACKWELL; value hidden)"
else
  echo " - [note] GPU_PRIMARY (or legacy GPU_BLACKWELL) is not set"
fi
if [ -n "${GPU_SECONDARY:-}" ] || [ -n "${GPU_AMPERE:-}" ]; then
  echo " - [ok] secondary GPU env var is set (GPU_SECONDARY or GPU_AMPERE; value hidden)"
else
  echo " - [note] GPU_SECONDARY (or legacy GPU_AMPERE) is not set"
fi
if [ "$gpu_count" -ge 3 ]; then
  if [ -n "${GPU_TERTIARY:-}" ]; then
    echo " - [ok] GPU_TERTIARY is set (value hidden)"
  else
    echo " - [note] 3+ GPUs detected; set GPU_TERTIARY if using docker/compose.multi-gpu-3card.yml"
  fi
fi

echo "=== [4/4] Optional cubin verification ==="
if [ -n "$BASALT_BIN" ]; then
  if [ ! -f "$BASALT_BIN" ]; then
    echo "[error] basalt binary not found: $BASALT_BIN" >&2
    exit 1
  fi
  exp_norm="${EXPECT_ARCHS//,/;}"
  if [ "$exp_norm" = "auto" ]; then
    exp_norm="$rec_archs"
  fi
  bin_dir="$(cd "$(dirname "$BASALT_BIN")" && pwd)"
  bin_name="$(basename "$BASALT_BIN")"
  archs="$(docker run --rm --network none \
    --read-only --cap-drop ALL --security-opt no-new-privileges:true \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
    -v "$bin_dir:/bin-ro:ro" \
    "$IMAGE" \
    bash -lc 'set -euo pipefail; cuobjdump --list-elf "/bin-ro/$1" | grep -oE "sm_[0-9a-z]+" | sort -u' \
    -- "$bin_name")"
  printf '%s\n' "$archs"
  printf '%s\n' "$archs" | grep -qE '^sm_12[01]$' || { echo "[error] sm_120/sm_121 missing" >&2; exit 1; }
  if [ "$exp_norm" != "none" ]; then
    IFS=';' read -r -a exp_arr <<< "$exp_norm"
    for a in "${exp_arr[@]}"; do
      a="${a// /}"
      case "$a" in
        80|86|89|90)
          printf '%s\n' "$archs" | grep -qx "sm_${a}" || { echo "[error] sm_${a} missing" >&2; exit 1; } ;;
        *)
          echo "[error] unsupported --expect-archs entry '$a' (allowed: 80, 86, 89, 90, auto, none)" >&2
          exit 2 ;;
      esac
    done
  fi
  echo " - [ok] verified Blackwell primary cubin and expected secondary archs ($exp_norm)"
else
  echo " - [skip] pass --basalt-bin <path> to verify embedded cubins"
fi
