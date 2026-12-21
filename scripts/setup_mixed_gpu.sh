#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
# Turn-key, idempotent builder for Basalt v0.10.0 on Blackwell (sm_120) + Ampere (sm_86).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
UPSTREAM_REPO="https://github.com/jesdga95/basalt.git"
UPSTREAM_COMMIT="a4cfc94f798402d9895a55a68fdd3fafcc6ec429"

ROOT="${BASALT_ROOT:-$HOME/basalt-v0.10}"
IMAGE="${BASALT_BUILDER_IMAGE:-basalt-mixed-gpu:cuda13-py312}"
MODELS="museglimmer;qwen4exp"
JOBS=""
CMD="help"

usage() {
  cat <<'EOF'
Usage: bash scripts/setup_mixed_gpu.sh <command> [options]

Commands:
  check          Check docker, nvidia-smi (no UUIDs printed), git, python3, and GPU env vars
  build-image    Build the CUDA 13.0.3 developer/runtime Docker image
  clone-patch    Clone upstream basalt at the pinned commit and apply the Ampere split patch
  build-basalt   Compile basalt offline (--network none) with SPLIT_AMPERE=ON and PEER_AMPERE=ON
  verify-cubins  Verify sm_120 and sm_86 cubins exist inside src/bin/basalt
  setup-venv     Create Python venv and seed example configs into <root>/configs/
  all            Run all steps above in order
  help           Show this help message

Options:
  --root DIR     Target workspace root (default: $HOME/basalt-v0.10)
  --image TAG    Docker builder/runtime image tag (default: basalt-mixed-gpu:cuda13-py312)
  --models LIST  CMake BASALT_MODELS list (default: museglimmer;qwen4exp)
  --jobs N       Parallel build jobs (default: nproc)
EOF
}

if [ "$#" -gt 0 ]; then
  case "$1" in
    check|build-image|clone-patch|build-basalt|verify-cubins|setup-venv|all)
      CMD="$1"; shift ;;
    help|-h|--help)
      usage; exit 0 ;;
    *)
      echo "[error] unknown command: $1" >&2
      usage >&2
      exit 2 ;;
  esac
fi

while [ "$#" -gt 0 ]; do
  case "$1" in
    --root)   shift; ROOT="${1:?--root requires a path}" ;;
    --image)  shift; IMAGE="${1:?--image requires a tag}" ;;
    --models) shift; MODELS="${1:?--models requires a value}" ;;
    --jobs)   shift; JOBS="${1:?--jobs requires an integer}" ;;
    *)
      echo "[error] unknown option: $1" >&2
      usage >&2
      exit 2 ;;
  esac
  shift
done

jobs_re='^[1-9][0-9]*$'
if [ -n "$JOBS" ] && ! [[ "$JOBS" =~ $jobs_re ]]; then
  echo "[error] --jobs must be a positive integer: $JOBS" >&2
  exit 2
fi
models_re='^[A-Za-z0-9_;,-]+$'
if ! [[ "$MODELS" =~ $models_re ]]; then
  echo "[error] --models contains invalid characters: $MODELS" >&2
  exit 2
fi

SRC="$ROOT/src"
BUILD="$ROOT/build-mixed-gpu"
PATCH="$REPO_DIR/engines/basalt-v0.10/models/muse-glimmer-1.5/patch_basalt_v10_muse_ampere.py"

step_check() {
  echo "=== [check] Host prerequisites ==="
  for tool in docker git python3 nvidia-smi; do
    if command -v "$tool" >/dev/null 2>&1; then
      echo " - [ok] $tool found"
    else
      echo " - [missing] $tool is required" >&2
      exit 1
    fi
  done
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
  if [ -n "${GPU_BLACKWELL:-}" ] && [ -n "${GPU_AMPERE:-}" ]; then
    echo " - [ok] GPU_BLACKWELL and GPU_AMPERE env vars are set (values hidden)"
  else
    echo " - [note] Set GPU_BLACKWELL and GPU_AMPERE before running docker compose"
  fi
}

step_build_image() {
  echo "=== [build-image] Building $IMAGE ==="
  docker build -t "$IMAGE" -f "$REPO_DIR/docker/Dockerfile.cuda13-builder" "$REPO_DIR/docker"
}

step_clone_patch() {
  echo "=== [clone-patch] Cloning pinned basalt commit and applying patch ==="
  mkdir -p "$ROOT/models" "$ROOT/configs" "$ROOT/cache" "$SRC/bin"
  if [ ! -d "$SRC/.git" ]; then
    git clone "$UPSTREAM_REPO" "$SRC"
  fi
  git -C "$SRC" checkout --detach "$UPSTREAM_COMMIT"
  local actual_head
  actual_head="$(git -C "$SRC" rev-parse HEAD)"
  if [ "$actual_head" != "$UPSTREAM_COMMIT" ]; then
    echo "[error] upstream commit mismatch: expected $UPSTREAM_COMMIT, got $actual_head" >&2
    exit 1
  fi
  python3 "$PATCH" --src "$SRC" --check
  python3 "$PATCH" --src "$SRC" --apply
}

step_build_basalt() {
  echo "=== [build-basalt] Offline CUDA 13 build ($MODELS) ==="
  mkdir -p "$BUILD" "$SRC/bin"
  docker run --rm --network none \
    --read-only --cap-drop ALL --security-opt no-new-privileges:true \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    --tmpfs /tmp:rw,size=2g \
    -v "$SRC:$SRC:rw" \
    -v "$BUILD:$BUILD:rw" \
    "$IMAGE" \
    bash -lc 'set -euo pipefail; src="$1"; bld="$2"; mods="$3"; jobs="$4"; [ -n "$jobs" ] || jobs="$(nproc)"; cmake -S "$src" -B "$bld" -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="$mods" -DBASALT_PYTHON_ENV=OFF -DSPLIT_AMPERE=ON -DPEER_AMPERE=ON -DBUILD_TESTING=OFF; cmake --build "$bld" -j "$jobs"' \
    -- "$SRC" "$BUILD" "$MODELS" "$JOBS"
}

step_verify_cubins() {
  echo "=== [verify-cubins] Checking embedded GPU architectures ==="
  local archs
  archs="$(docker run --rm --network none \
    --read-only --cap-drop ALL --security-opt no-new-privileges:true \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
    -v "$SRC:$SRC:ro" \
    "$IMAGE" \
    bash -lc 'set -euo pipefail; cuobjdump --list-elf "$1/bin/basalt" | grep -oE "sm_[0-9a-z]+" | sort -u' \
    -- "$SRC")"
  echo "$archs"
  echo "$archs" | grep -qx "sm_120" || { echo "[error] sm_120 missing from basalt binary" >&2; exit 1; }
  echo "$archs" | grep -qx "sm_86"  || { echo "[error] sm_86 missing from basalt binary" >&2; exit 1; }
  echo " - [ok] verified sm_120 and sm_86 cubins"
}

step_setup_venv() {
  echo "=== [setup-venv] Preparing Python venv and example configs ==="
  mkdir -p "$ROOT/venv" "$ROOT/configs" "$ROOT/cache/Muse-Glimmer-1.5" "$ROOT/cache/Muse-Glimmer-1.5-workers" "$ROOT/cache/Qwen4-35B-A3B"
  if [ ! -x "$ROOT/venv/bin/python3" ]; then
    docker run --rm --user "$(id -u):$(id -g)" \
      --read-only --cap-drop ALL --security-opt no-new-privileges:true \
      -e HOME=/tmp -e PIP_CACHE_DIR=/tmp/pip-cache \
      --tmpfs /tmp:rw,size=1g \
      -v "$ROOT/venv:$ROOT/venv:rw" -v "$SRC:$SRC:ro" -w "$SRC" "$IMAGE" \
      bash -lc 'set -euo pipefail; venv="$1"; src="$2"; python3 -m venv "$venv"; "$venv/bin/pip" install --no-input --upgrade pip; if [ -f "$src/requirements.txt" ]; then "$venv/bin/pip" install --no-input -r "$src/requirements.txt"; fi' \
      -- "$ROOT/venv" "$SRC"
  fi
  if [ ! -f "$ROOT/configs/muse_glimmer_split.json" ]; then
    cp "$REPO_DIR/engines/basalt-v0.10/models/muse-glimmer-1.5/config.example.json" "$ROOT/configs/muse_glimmer_split.json"
  fi
  if [ ! -f "$ROOT/configs/qwen4_peer_5slot.json" ]; then
    cp "$REPO_DIR/engines/basalt-v0.10/models/qwen4-35b-a3b/config.example.json" "$ROOT/configs/qwen4_peer_5slot.json"
  fi
  if [ ! -f "$ROOT/configs/unified_router.json" ]; then
    cp "$REPO_DIR/engines/basalt-v0.10/unified-router.example.json" "$ROOT/configs/unified_router.json"
  fi
  echo " - [ok] configs ready under $ROOT/configs/"
}

case "$CMD" in
  check)         step_check ;;
  build-image)   step_build_image ;;
  clone-patch)   step_clone_patch ;;
  build-basalt)  step_build_basalt ;;
  verify-cubins) step_verify_cubins ;;
  setup-venv)    step_setup_venv ;;
  all)
    step_check
    step_build_image
    step_clone_patch
    step_build_basalt
    step_verify_cubins
    step_setup_venv
    echo "[done] Basalt-Mixed-GPU setup complete at $ROOT"
    ;;
  help)
    usage ;;
esac
