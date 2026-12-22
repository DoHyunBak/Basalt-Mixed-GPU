#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
# Turn-key, idempotent builder for Basalt v0.10.0 on Blackwell (sm_120/121) + Ampere/Ada/Hopper (sm_80/86/89/90).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
UPSTREAM_REPO="https://github.com/jesdga95/basalt.git"
UPSTREAM_COMMIT="a4cfc94f798402d9895a55a68fdd3fafcc6ec429"

ROOT="${BASALT_ROOT:-$HOME/basalt-v0.10}"
IMAGE="${BASALT_BUILDER_IMAGE:-basalt-mixed-gpu:cuda13-py312}"
MODELS="museglimmer;qwen4exp"
SECONDARY_ARCHS="80;86;89"
JOBS=""
CMD="help"

usage() {
  cat <<'EOF'
Usage: bash scripts/setup_mixed_gpu.sh <command> [options]

Commands:
  check          Check docker, nvidia-smi (no UUIDs printed), git, python3, and GPU env vars
  build-image    Build the CUDA 13.0.3 developer/runtime Docker image
  clone-patch    Clone upstream basalt at the pinned commit and apply the mixed-arch split patch
  build-basalt   Compile basalt offline (--network none) with selected secondary architectures
  verify-cubins  Verify sm_120/sm_121 plus selected secondary cubins exist inside src/bin/basalt
  setup-venv     Create Python venv and seed example configs into <root>/configs/
  all            Run all steps above in order
  help           Show this help message

Options:
  --root DIR              Target workspace root (default: $HOME/basalt-v0.10)
  --image TAG             Docker builder/runtime image tag (default: basalt-mixed-gpu:cuda13-py312)
  --models LIST           CMake BASALT_MODELS list (default: museglimmer;qwen4exp)
  --secondary-archs LIST  auto, none, or subset of 80;86;89;90 (default: 80;86;89)
  --jobs N                Parallel build jobs (default: nproc)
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
    --root)            shift; ROOT="${1:?--root requires a path}" ;;
    --image)           shift; IMAGE="${1:?--image requires a tag}" ;;
    --models)          shift; MODELS="${1:?--models requires a value}" ;;
    --secondary-archs) shift; SECONDARY_ARCHS="${1:?--secondary-archs requires a value}" ;;
    --jobs)            shift; JOBS="${1:?--jobs requires an integer}" ;;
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

SPLIT_FLAG="ON"
PEER_AMP_FLAG="ON"
PEER_ADA_FLAG="ON"
SPLIT_ARCHS_ARG="80;86;89"

resolve_secondary_archs() {
  local raw="${SECONDARY_ARCHS//,/;}"
  if [ "$raw" = "auto" ]; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
      echo " - [note] nvidia-smi unavailable for --secondary-archs auto; defaulting to 80;86;89" >&2
      raw="80;86;89"
    else
      local cc_lines found="" seen_bw=0
      cc_lines="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)"
      while IFS= read -r line; do
        local cc="${line// /}"
        [ -n "$cc" ] || continue
        case "$cc" in
          8.0) found="${found} 80" ;;
          8.6) found="${found} 86" ;;
          8.9) found="${found} 89" ;;
          9.0) found="${found} 90" ;;
          12.*) seen_bw=1 ;;
          *) echo " - [warn] compute capability $cc is unsupported for BF16 MMA split (requires CC >= 8.0)" >&2 ;;
        esac
      done <<< "$cc_lines"
      raw="$(printf '%s
' $found | grep -E '^(80|86|89|90)$' | sort -un | paste -sd ';' - || true)"
      if [ -z "$raw" ]; then
        if [ "$seen_bw" -eq 1 ]; then
          raw="none"
        else
          echo " - [note] no supported secondary GPU detected; falling back to 80;86;89" >&2
          raw="80;86;89"
        fi
      fi
    fi
  fi

  if [ "$raw" = "none" ]; then
    SECONDARY_ARCHS="none"
    SPLIT_FLAG="OFF"
    PEER_AMP_FLAG="OFF"
    PEER_ADA_FLAG="OFF"
    SPLIT_ARCHS_ARG=""
    return 0
  fi

  local -a parsed=()
  local -a clean=()
  IFS=';' read -r -a parsed <<< "$raw"
  if [ "${#parsed[@]}" -eq 0 ]; then
    echo "[error] --secondary-archs cannot be empty (use auto, none, or subset of 80;86;89;90)" >&2
    exit 2
  fi
  local arch
  for arch in "${parsed[@]}"; do
    arch="${arch// /}"
    case "$arch" in
      80|86|89|90) clean+=("$arch") ;;
      *)
        echo "[error] unsupported --secondary-archs entry '$arch' (allowed: 80, 86, 89, 90, auto, none)" >&2
        exit 2 ;;
    esac
  done

  SECONDARY_ARCHS="$(printf '%s
' "${clean[@]}" | sort -un | paste -sd ';' -)"
  SPLIT_FLAG="ON"
  PEER_AMP_FLAG="OFF"
  PEER_ADA_FLAG="OFF"
  if printf '%s
' "$SECONDARY_ARCHS" | grep -qE '(^|;)(80|86)(;|$)'; then
    PEER_AMP_FLAG="ON"
  fi
  if printf '%s
' "$SECONDARY_ARCHS" | grep -qE '(^|;)89(;|$)'; then
    PEER_ADA_FLAG="ON"
  fi
  SPLIT_ARCHS_ARG="$SECONDARY_ARCHS"
}

resolve_secondary_archs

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
  nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv,noheader
  echo " - [plan] secondary-archs=$SECONDARY_ARCHS SPLIT_AMPERE=$SPLIT_FLAG PEER_AMPERE=$PEER_AMP_FLAG PEER_ADA=$PEER_ADA_FLAG"
  local has_p=0 has_s=0
  if [ -n "${GPU_PRIMARY:-}" ] || [ -n "${GPU_BLACKWELL:-}" ]; then has_p=1; fi
  if [ -n "${GPU_SECONDARY:-}" ] || [ -n "${GPU_AMPERE:-}" ]; then has_s=1; fi
  if [ "$has_p" -eq 1 ] && [ "$has_s" -eq 1 ]; then
    echo " - [ok] primary and secondary GPU env vars are set (values hidden)"
  else
    echo " - [note] Set GPU_PRIMARY and GPU_SECONDARY (or legacy GPU_BLACKWELL/GPU_AMPERE) before running docker compose"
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
  echo "=== [build-basalt] Offline CUDA 13 build ($MODELS, secondary=$SECONDARY_ARCHS) ==="
  mkdir -p "$BUILD" "$SRC/bin"
  docker run --rm --network none \
    --read-only --cap-drop ALL --security-opt no-new-privileges:true \
    -u "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    --tmpfs /tmp:rw,size=2g \
    -v "$SRC:$SRC:rw" \
    -v "$BUILD:$BUILD:rw" \
    "$IMAGE" \
    bash -lc 'set -euo pipefail; src="$1"; bld="$2"; mods="$3"; jobs="$4"; split_flag="$5"; peer_amp="$6"; peer_ada="$7"; sec_archs="$8"; [ -n "$jobs" ] || jobs="$(nproc)"; cmake_args=(-S "$src" -B "$bld" -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS="$mods" -DBASALT_PYTHON_ENV=OFF -DSPLIT_AMPERE="$split_flag" -DPEER_AMPERE="$peer_amp" -DPEER_ADA="$peer_ada" -DBUILD_TESTING=OFF); if [ "$split_flag" = "ON" ] && [ -n "$sec_archs" ]; then cmake_args+=(-DBASALT_SPLIT_ARCHS="$sec_archs"); fi; cmake "${cmake_args[@]}"; cmake --build "$bld" -j "$jobs"' \
    -- "$SRC" "$BUILD" "$MODELS" "$JOBS" "$SPLIT_FLAG" "$PEER_AMP_FLAG" "$PEER_ADA_FLAG" "$SPLIT_ARCHS_ARG"
}

step_verify_cubins() {
  echo "=== [verify-cubins] Checking embedded GPU architectures (secondary=$SECONDARY_ARCHS) ==="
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
  printf '%s
' "$archs"
  printf '%s
' "$archs" | grep -qE '^sm_12[01]$' || { echo "[error] sm_120/sm_121 missing from basalt binary" >&2; exit 1; }
  if [ "$SECONDARY_ARCHS" != "none" ]; then
    local -a req_archs=()
    local a
    IFS=';' read -r -a req_archs <<< "$SECONDARY_ARCHS"
    for a in "${req_archs[@]}"; do
      printf '%s
' "$archs" | grep -qx "sm_${a}" || { echo "[error] sm_${a} missing from basalt binary" >&2; exit 1; }
    done
  fi
  echo " - [ok] verified primary Blackwell cubin and secondary archs ($SECONDARY_ARCHS)"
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
