#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
# Read-only host readiness check for Blackwell (sm_120) + Ampere (sm_86) without printing GPU UUIDs.
set -euo pipefail

BASALT_BIN=""
IMAGE="${BASALT_BUILDER_IMAGE:-basalt-mixed-gpu:cuda13-py312}"

usage() {
  cat <<'EOF'
Usage: bash scripts/check_mixed_gpu_env.sh [--basalt-bin PATH] [--image TAG]

Checks docker, git, python3, nvidia-smi (without printing UUIDs), compute capabilities,
host MemAvailable, GPU_BLACKWELL/GPU_AMPERE env var presence (values hidden), and optional
sm_120 + sm_86 cubin presence inside the basalt binary.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --basalt-bin) shift; BASALT_BIN="${1:?--basalt-bin requires a file path}" ;;
    --image)      shift; IMAGE="${1:?--image requires a docker image tag}" ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "[error] unknown option: $1" >&2; usage >&2; exit 2 ;;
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
printf '%s\n' "$gpu_csv" | while IFS=',' read -r idx name cc used free total drv; do
  echo " - GPU ${idx}: ${name# } | cc=${cc# } | used=${used# } | free=${free# } | total=${total# } | driver=${drv# }"
done
has_bw=0
has_amp=0
if printf '%s\n' "$gpu_csv" | grep -qE ', *12\.[0-9]+,'; then has_bw=1; fi
if printf '%s\n' "$gpu_csv" | grep -qE ', *8\.(0|6),'; then has_amp=1; fi
if [ "$has_bw" -eq 1 ] && [ "$has_amp" -eq 1 ]; then
  echo " - [ok] detected Blackwell (12.x) + Ampere (8.0/8.6) pair"
else
  echo " - [note] mixed Blackwell + Ampere pair not both detected (bw=${has_bw}, amp=${has_amp})"
fi

echo "=== [3/4] Host RAM & env var presence (values hidden) ==="
if [ -r /proc/meminfo ]; then
  mem_avail_mib="$(awk '/^MemAvailable:/ {printf "%d", $2/1024}' /proc/meminfo)"
  echo " - MemAvailable: ${mem_avail_mib} MiB"
  if [ "$mem_avail_mib" -lt 24000 ]; then
    echo " - [note] For Qwen4-35B-A3B on 32 GB class RAM, keep concurrent active KV <= ~400K."
  fi
fi
for var in GPU_BLACKWELL GPU_AMPERE; do
  if [ -n "${!var:-}" ]; then
    echo " - [ok] ${var} is set (value hidden)"
  else
    echo " - [note] ${var} is not set (export before running docker compose)"
  fi
done

echo "=== [4/4] Optional cubin verification ==="
if [ -n "$BASALT_BIN" ]; then
  if [ ! -f "$BASALT_BIN" ]; then
    echo "[error] basalt binary not found: $BASALT_BIN" >&2
    exit 1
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
  printf '%s\n' "$archs" | grep -qx "sm_120" || { echo "[error] sm_120 missing" >&2; exit 1; }
  printf '%s\n' "$archs" | grep -qx "sm_86" || { echo "[error] sm_86 missing" >&2; exit 1; }
  echo " - [ok] verified sm_120 and sm_86 cubins"
else
  echo " - [skip] pass --basalt-bin <path> to verify embedded cubins"
fi
