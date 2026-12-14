#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PROFILE="${MODEL_PROFILE:-mix8}"
MODEL_PATH="${MODEL:-}"
BASALT_DIR="${BASALT_DIR:-}"
HOST_ADDR="${HOST:-0.0.0.0}"
PORT_NUM="${PORT:-8000}"
VISION_ARG="${VISION_MODE:-}"
MAX_CTX_ARG="${MAX_CONTEXT:-}"
MAX_RUN_ARG="${MAX_RUNNING:-}"
ALLOWED_HOSTS_ARG="${ALLOWED_HOSTS:-}"
NO_AUTH=0
DAEMON_MODE=0
AUTO_BUILD=0
DRY_RUN=0

usage() {
  cat << 'EOF'
One-click launcher for Qwen4-35B-A3B on Basalt (Linux x86_64 sm_120 & ARM64 sm_121).

Usage:
  ./start_linux.sh [options]

Options:
  --profile mix8|q8       Weight profile (default: mix8)
  --model PATH            Explicit .basalt model path (overrides --profile)
  --basalt-dir DIR        Path to basalt checkout or release folder
  --host ADDR             Bind address (default: 0.0.0.0)
  --port PORT             HTTP port (default: 8000)
  --vision MODE           0 | dynamic | cpu | off (default: 0 on >=96GiB RAM, else dynamic)
  --max-context N         Max context window (default: 262144 on >=96GiB RAM, else 65536)
  --max-running N         Max concurrent slots (default: 8 on >=96GiB RAM, else 4)
  --allowed-hosts LIST    Comma-separated allowed Host headers
  --no-auth               Disable API key auth (uses no --api-key-file)
  --daemon                Start in background via scripts/serve.sh restart and wait for ready
  --auto-build            Clone & build Zerius486/basalt_gx10 automatically if binary is missing
  --dry-run               Print resolved hardware profile and launch command without starting
  -h, --help              Show this help message
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --profile)       PROFILE="${2:?Missing value for --profile}"; shift 2 ;;
    --model)         MODEL_PATH="${2:?Missing value for --model}"; shift 2 ;;
    --basalt-dir)    BASALT_DIR="${2:?Missing value for --basalt-dir}"; shift 2 ;;
    --host)          HOST_ADDR="${2:?Missing value for --host}"; shift 2 ;;
    --port)          PORT_NUM="${2:?Missing value for --port}"; shift 2 ;;
    --vision)        VISION_ARG="${2:?Missing value for --vision}"; shift 2 ;;
    --max-context)   MAX_CTX_ARG="${2:?Missing value for --max-context}"; shift 2 ;;
    --max-running)   MAX_RUN_ARG="${2:?Missing value for --max-running}"; shift 2 ;;
    --allowed-hosts) ALLOWED_HOSTS_ARG="${2:?Missing value for --allowed-hosts}"; shift 2 ;;
    --no-auth)       NO_AUTH=1; shift ;;
    --daemon)        DAEMON_MODE=1; shift ;;
    --auto-build)    AUTO_BUILD=1; shift ;;
    --dry-run)       DRY_RUN=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)
      echo "ERROR: Unknown option '$1'. Run '$0 --help' for usage." >&2
      exit 2
      ;;
  esac
done

case "$PROFILE" in
  mix8|q8) ;;
  *)
    echo "ERROR: Invalid --profile '$PROFILE' (expected 'mix8' or 'q8')." >&2
    exit 2
    ;;
esac

# 1. Detect GPU and system memory for safe hardware defaults
TOTAL_RAM_GIB="$(awk '/MemTotal:/ {printf "%.0f", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo 0)"
GPU_NAME="Unknown GPU"
COMPUTE_CAP=""
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo "NVIDIA GPU")"
  COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 || true)"
fi

IS_HIGH_MEM=0
if [ "${TOTAL_RAM_GIB:-0}" -ge 96 ]; then
  IS_HIGH_MEM=1
fi

if [ "$IS_HIGH_MEM" -eq 1 ]; then
  MAX_CONTEXT="${MAX_CTX_ARG:-262144}"
  MAX_RUNNING="${MAX_RUN_ARG:-8}"
  PREFILL_CHUNK="${PREFILL_CHUNK:-32768}"
  VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-4096}"
  CONV_CACHE_MIB="${CONV_CACHE_MIB:-24576}"
  CONV_CACHE_SLOTS="${CONV_CACHE_SLOTS:-32}"
  CHECKPOINT_POOL_MIB="${CHECKPOINT_POOL_MIB:-6144}"
  VISION_MODE="${VISION_ARG:-0}"
else
  MAX_CONTEXT="${MAX_CTX_ARG:-65536}"
  MAX_RUNNING="${MAX_RUN_ARG:-4}"
  PREFILL_CHUNK="${PREFILL_CHUNK:-16384}"
  VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-1024}"
  CONV_CACHE_MIB="${CONV_CACHE_MIB:-4096}"
  CONV_CACHE_SLOTS="${CONV_CACHE_SLOTS:-16}"
  CHECKPOINT_POOL_MIB="${CHECKPOINT_POOL_MIB:-2048}"
  VISION_MODE="${VISION_ARG:-dynamic}"
fi

# 2. Locate Basalt engine binary (and optionally auto-build Zerius486/basalt_gx10)
RESOLVED_BIN=""
RESOLVED_DIR=""
if [ -n "${BASALT_BIN:-}" ] && [ -x "$BASALT_BIN" ]; then
  RESOLVED_BIN="$BASALT_BIN"
  RESOLVED_DIR="$(cd "$(dirname "$RESOLVED_BIN")/.." && pwd)"
else
  SEARCH_DIRS=()
  [ -n "$BASALT_DIR" ] && SEARCH_DIRS+=("$BASALT_DIR")
  SEARCH_DIRS+=("$HOME/Projects/basalt" "$HOME/Projects/basalt_gx10" "$REPO_DIR/basalt" "$REPO_DIR/../basalt")
  for d in "${SEARCH_DIRS[@]}"; do
    if [ -x "$d/bin/basalt" ]; then
      RESOLVED_BIN="$d/bin/basalt"
      RESOLVED_DIR="$(cd "$d" && pwd)"
      break
    elif [ -x "$d/build/bin/basalt" ]; then
      RESOLVED_BIN="$d/build/bin/basalt"
      RESOLVED_DIR="$(cd "$d" && pwd)"
      break
    fi
  done
  if [ -z "$RESOLVED_BIN" ] && command -v basalt >/dev/null 2>&1; then
    RESOLVED_BIN="$(command -v basalt)"
    RESOLVED_DIR="$(cd "$(dirname "$RESOLVED_BIN")/.." && pwd)"
  fi
fi

if [ -z "$RESOLVED_BIN" ] && [ "$AUTO_BUILD" -eq 1 ]; then
  TARGET_DIR="${BASALT_DIR:-$HOME/Projects/basalt}"
  ARCH_VAL="120"
  if [ "$(uname -m)" = "aarch64" ] || [ "$COMPUTE_CAP" = "12.1" ]; then
    ARCH_VAL="121"
  fi
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] Would clone & build Zerius486/basalt_gx10 into $TARGET_DIR (sm_${ARCH_VAL})"
    RESOLVED_BIN="$TARGET_DIR/bin/basalt"
    RESOLVED_DIR="$TARGET_DIR"
  else
    echo "Building Zerius486/basalt_gx10 into $TARGET_DIR (CUDA arch ${ARCH_VAL})..."
    if [ ! -d "$TARGET_DIR/.git" ]; then
      git clone https://github.com/Zerius486/basalt_gx10.git "$TARGET_DIR"
    fi
    export PATH="/usr/local/cuda/bin:$PATH"
    CC_C="${CC:-gcc-13}"
    CXX_C="${CXX:-g++-13}"
    command -v "$CC_C" >/dev/null 2>&1 || CC_C="gcc"
    command -v "$CXX_C" >/dev/null 2>&1 || CXX_C="g++"
    cmake -S "$TARGET_DIR" -B "$TARGET_DIR/build" -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER="$CC_C" \
      -DCMAKE_CXX_COMPILER="$CXX_C" \
      -DCMAKE_CUDA_HOST_COMPILER="$CXX_C" \
      -DCMAKE_CUDA_ARCHITECTURES="$ARCH_VAL" \
      -DBASALT_MODELS=qwen4exp \
      -DBUILD_TESTING=OFF
    cmake --build "$TARGET_DIR/build" --target basalt basalt-bench basalt-vision --parallel
    RESOLVED_BIN="$TARGET_DIR/bin/basalt"
    RESOLVED_DIR="$TARGET_DIR"
  fi
fi

if [ -z "$RESOLVED_BIN" ]; then
  cat >&2 << 'EOF'
ERROR: Could not find Basalt executable (`bin/basalt`).

Option A - Build automatically:
  ./start_linux.sh --auto-build

Option B - Clone and build manually:
  git clone https://github.com/Zerius486/basalt_gx10.git ~/Projects/basalt
  cmake -S ~/Projects/basalt -B ~/Projects/basalt/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 \
    -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=OFF
  cmake --build ~/Projects/basalt/build --target basalt basalt-bench basalt-vision --parallel
EOF
  exit 2
fi

# 3. Ensure Basalt server Python environment (.venv) exists when requirements.txt is present
if [ -n "$RESOLVED_DIR" ] && [ -f "$RESOLVED_DIR/requirements.txt" ] && [ ! -x "$RESOLVED_DIR/.venv/bin/python" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] Would initialize $RESOLVED_DIR/.venv from $RESOLVED_DIR/requirements.txt"
  else
    echo "Initializing Python virtual environment at $RESOLVED_DIR/.venv..."
    python3 -m venv "$RESOLVED_DIR/.venv"
    "$RESOLVED_DIR/.venv/bin/pip" install --upgrade pip -q
    "$RESOLVED_DIR/.venv/bin/pip" install -r "$RESOLVED_DIR/requirements.txt"
  fi
fi

# 4. Locate .basalt model pack
if [ -z "$MODEL_PATH" ]; then
  if [ "$PROFILE" = "mix8" ]; then
    CANDIDATES=(
      "$HOME/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt"
      "$REPO_DIR/models/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt"
    )
  else
    CANDIDATES=(
      "$HOME/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt"
      "$REPO_DIR/models/Qwen4-35B-A3B-Q8_0-HCFP8.basalt"
    )
  fi
  for p in "${CANDIDATES[@]}"; do
    if [ -f "$p" ]; then
      MODEL_PATH="$p"
      break
    fi
  done
fi

if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
  cat >&2 << EOF
ERROR: Could not find Qwen4-35B-A3B ($PROFILE) .basalt model pack.

Expected one of:
  ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt
  ~/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt

Convert official Qwen4-35B-A3B-FP8 weights using README.md Section 4.2, or pass --model PATH.
EOF
  exit 2
fi

# 5. API key setup
API_KEY_FILE="${API_KEY_FILE:-$HOME/.basalt_api_key}"
if [ "$NO_AUTH" -eq 1 ]; then
  API_KEY_FILE="/dev/null"
elif [ ! -s "$API_KEY_FILE" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] Would generate new API key at $API_KEY_FILE"
  else
    mkdir -p "$(dirname "$API_KEY_FILE")"
    python3 -c 'import secrets; print("sk-basalt-" + secrets.token_urlsafe(24))' > "$API_KEY_FILE"
    chmod 600 "$API_KEY_FILE"
    echo "Generated local API key at $API_KEY_FILE"
  fi
fi

# 6. Export configuration and hand off to scripts/serve.sh
export BASALT_BIN="$RESOLVED_BIN"
export MODEL_PROFILE="$PROFILE"
export MODEL="$MODEL_PATH"
export HOST="$HOST_ADDR"
export PORT="$PORT_NUM"
export MAX_CONTEXT MAX_RUNNING PREFILL_CHUNK VRAM_RESERVE_MIB
export CONV_CACHE_MIB CONV_CACHE_SLOTS CHECKPOINT_POOL_MIB
export VISION_MODE
export MEDIA_CACHE="${MEDIA_CACHE:-1}"
export VISION_TMPDIR="${VISION_TMPDIR:-/dev/shm}"
export EXP_FLAGS="${EXP_FLAGS:-q8_tile_min=256}"
export API_KEY_FILE
export ALLOWED_HOSTS="$ALLOWED_HOSTS_ARG"

DISPLAY_HOST="$HOST_ADDR"
[ "$DISPLAY_HOST" = "0.0.0.0" ] && DISPLAY_HOST="127.0.0.1"

echo "========================================================================"
echo "  Qwen4-35B-A3B One-Click Launcher (Linux / Basalt SM12x)"
echo "------------------------------------------------------------------------"
echo "  Hardware      : $GPU_NAME | ${TOTAL_RAM_GIB} GiB RAM ($(uname -m))"
echo "  Engine        : $BASALT_BIN"
echo "  Model Pack    : $MODEL_PATH ($PROFILE)"
echo "  Context/Slots : ${MAX_CONTEXT} ctx x ${MAX_RUNNING} slots | KV=int8 | Vision=${VISION_MODE}"
echo "  Endpoint      : http://${DISPLAY_HOST}:${PORT_NUM}/v1  (model: ${ALIAS:-Qwen4-35B-A3B-FP8})"
if [ "$NO_AUTH" -eq 1 ]; then
  echo "  Auth          : DISABLED (--no-auth)"
else
  echo "  API Key File  : $API_KEY_FILE"
fi
echo "========================================================================"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "Command (dry-run):"
  "$REPO_DIR/scripts/serve.sh" print
  exit 0
fi

if [ "$DAEMON_MODE" -eq 1 ]; then
  "$REPO_DIR/scripts/serve.sh" restart 240
  echo "Server running in background. Check logs via: $REPO_DIR/scripts/serve.sh logs 80"
  exit 0
fi

exec "$REPO_DIR/scripts/serve.sh" run
