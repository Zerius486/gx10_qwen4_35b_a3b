#!/usr/bin/env bash
set -euo pipefail

BASALT_BIN="${BASALT_BIN:-$HOME/Projects/basalt/bin/basalt}"
MODEL_PROFILE="${MODEL_PROFILE:-mix8}"
if [ -z "${MODEL:-}" ]; then
  case "$MODEL_PROFILE" in
    mix8) MODEL="$HOME/models/qwen4_35b_a3b/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt" ;;
    q8)   MODEL="$HOME/models/qwen4_35b_a3b/Qwen4-35B-A3B-Q8_0-HCFP8.basalt" ;;
    *)
      echo "ERROR: Unknown MODEL_PROFILE='$MODEL_PROFILE' (expected 'mix8' or 'q8')" >&2
      exit 2
      ;;
  esac
fi
ALIAS="${ALIAS:-Qwen4-35B-A3B-FP8}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_RUNNING="${MAX_RUNNING:-8}"
MAX_CONTEXT="${MAX_CONTEXT:-262144}"
KV_CACHE="${KV_CACHE:-int8}"
MORE_SAMPLERS="${MORE_SAMPLERS:-off}"
PREFILL_CHUNK="${PREFILL_CHUNK:-32768}"
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-4096}"
VISION_MODE="${VISION_MODE:-0}"
MEDIA_CACHE="${MEDIA_CACHE:-1}"
VIDEO_MAX_TOKENS="${VIDEO_MAX_TOKENS:-}"
VISION_TMPDIR="${VISION_TMPDIR:-/dev/shm}"
EXP_FLAGS="${EXP_FLAGS:-q8_tile_min=256}"
THINKING_MAX_CODEBLOCKS="${THINKING_MAX_CODEBLOCKS:-6}"
THINKING_LOOP_TOKENS="${THINKING_LOOP_TOKENS:-128}"
FORCE_CALL_ON_REOPEN="${FORCE_CALL_ON_REOPEN:-1}"
CONV_CACHE_MIB="${CONV_CACHE_MIB:-24576}"
CONV_CACHE_SLOTS="${CONV_CACHE_SLOTS:-32}"
CONV_CACHE_EVICTION="${CONV_CACHE_EVICTION:-value}"
CONV_CACHE_MIN_FREE_MIB="${CONV_CACHE_MIN_FREE_MIB:-4096}"
PROMPT_CACHE="${PROMPT_CACHE:-16}"
PROMPT_CACHE_EVERY="${PROMPT_CACHE_EVERY:-4096}"
CHECKPOINT_POOL_MIB="${CHECKPOINT_POOL_MIB:-6144}"
API_KEY_FILE="${API_KEY_FILE:-$HOME/.basalt_api_key}"
ALLOWED_HOSTS="${ALLOWED_HOSTS:-}"
CORS_ORIGIN="${CORS_ORIGIN:-*}"
PID_FILE="${PID_FILE:-/tmp/basalt_serve_${PORT}.pid}"
LOG_FILE="${LOG_FILE:-/tmp/basalt_serve_${PORT}.log}"

usage() {
  cat << 'EOF'
Usage:
  serve.sh run       Run Basalt serve in foreground (for systemd)
  serve.sh start     Start Basalt serve in background
  serve.sh stop      Stop running Basalt serve
  serve.sh restart   Restart Basalt serve and wait until ready
  serve.sh wait [s]  Wait until /v1/models responds (default timeout: 180s)
  serve.sh status    Show server process status
  serve.sh logs [n]  Show last n log lines (default: 80)

Environment overrides:
  HOST (default 0.0.0.0), PORT (default 8000),
  MODEL_PROFILE (mix8|q8, default mix8), MODEL (explicit .basalt path overrides MODEL_PROFILE), ALIAS,
  API_KEY_FILE (default ~/.basalt_api_key),
  ALLOWED_HOSTS (comma-separated allowed Host headers, e.g. 100.x.y.z,your-host.ts.net,your-host),
  CORS_ORIGIN,
  MAX_RUNNING, MAX_CONTEXT, KV_CACHE (default int8), MORE_SAMPLERS (on|off, default off), PREFILL_CHUNK, EXP_FLAGS,
  VISION_MODE (0|dynamic|cpu|off, default 0 = resident GPU 0 sidecar),
  MEDIA_CACHE (default 1), VIDEO_MAX_TOKENS (default empty = model dialect 12288),
  VISION_TMPDIR (default /dev/shm),
  THINKING_MAX_CODEBLOCKS (default 6, 0=off), THINKING_LOOP_TOKENS (default 128, 0=off),
  FORCE_CALL_ON_REOPEN (default 1),
  CONV_CACHE_MIB, CONV_CACHE_SLOTS, CONV_CACHE_EVICTION,
  CONV_CACHE_MIN_FREE_MIB, PROMPT_CACHE, PROMPT_CACHE_EVERY,
  CHECKPOINT_POOL_MIB, EXTRA_ARGS
EOF
}

SERVE_ARGS=()
build_serve_args() {
  SERVE_ARGS=(
    serve
    --model "$MODEL"
    --alias "$ALIAS"
    --host "$HOST"
    --port "$PORT"
    --max-running "$MAX_RUNNING"
    --stall-seconds 180
    --drafter dflash2
    --kv "$KV_CACHE"
    --ple-io ram
    --max-context "$MAX_CONTEXT"
    --vram-reserve-mib "$VRAM_RESERVE_MIB"
    --mmap-experts
    --more-samplers "$MORE_SAMPLERS"
    --prefill "$PREFILL_CHUNK"
    --prompt-cache "$PROMPT_CACHE"
    --prompt-cache-every "$PROMPT_CACHE_EVERY"
    --checkpoint-pool-mib "$CHECKPOINT_POOL_MIB"
  )
  if [ -n "${VISION_MODE:-}" ] && [ "${VISION_MODE}" != "off" ] && [ "${VISION_MODE}" != "OFF" ] && [ "${VISION_MODE}" != "none" ] && [ "${VISION_MODE}" != "NONE" ]; then
    SERVE_ARGS+=(--vision "$VISION_MODE")
    case "${MEDIA_CACHE:-0}" in
      1|true|TRUE|yes|YES) SERVE_ARGS+=(--media-cache) ;;
    esac
    if [ -n "${VIDEO_MAX_TOKENS:-}" ] && [ "${VIDEO_MAX_TOKENS}" -gt 0 ] 2>/dev/null; then
      SERVE_ARGS+=(--video-max-tokens "$VIDEO_MAX_TOKENS")
    fi
  fi
  if [ "${CONV_CACHE_MIB:-0}" -gt 0 ]; then
    SERVE_ARGS+=(
      --conversation-cache-mib "$CONV_CACHE_MIB"
      --conversation-cache-slots "$CONV_CACHE_SLOTS"
      --conversation-cache-eviction "$CONV_CACHE_EVICTION"
      --conversation-cache-min-free-mib "$CONV_CACHE_MIN_FREE_MIB"
    )
  fi
  if [ "${THINKING_MAX_CODEBLOCKS:-0}" -gt 0 ]; then
    SERVE_ARGS+=(--thinking-max-codeblocks "$THINKING_MAX_CODEBLOCKS")
  fi
  if [ "${THINKING_LOOP_TOKENS:-0}" -gt 0 ]; then
    SERVE_ARGS+=(--thinking-loop-tokens "$THINKING_LOOP_TOKENS")
  fi
  case "${FORCE_CALL_ON_REOPEN:-0}" in
    1|true|TRUE|yes|YES) SERVE_ARGS+=(--force-call-on-reopen) ;;
  esac
  if [ -n "$EXP_FLAGS" ]; then
    SERVE_ARGS+=(--exp "$EXP_FLAGS")
  fi
  if [ -n "$API_KEY_FILE" ] && [ -s "$API_KEY_FILE" ]; then
    SERVE_ARGS+=(--api-key-file "$API_KEY_FILE")
  fi
  if [ -n "$ALLOWED_HOSTS" ]; then
    local hosts_arr=()
    IFS=',' read -r -a hosts_arr <<< "$ALLOWED_HOSTS"
    for h in "${hosts_arr[@]}"; do
      h="${h#"${h%%[![:space:]]*}"}"
      h="${h%"${h##*[![:space:]]}"}"
      [ -n "$h" ] && SERVE_ARGS+=(--allowed-host "$h")
    done
  fi
  if [ -n "$CORS_ORIGIN" ]; then
    SERVE_ARGS+=(--cors-origin "$CORS_ORIGIN")
  fi
  if [ -n "${EXTRA_ARGS:-}" ]; then
    local extra_args=()
    read -r -a extra_args <<< "${EXTRA_ARGS}"
    SERVE_ARGS+=("${extra_args[@]}")
  fi
}

is_running() {
  if [ -f "$PID_FILE" ]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  fi
  pgrep -x basalt >/dev/null 2>&1
}

stop_server() {
  if [ -f "$PID_FILE" ]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      for _ in $(seq 1 20); do
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.5
      done
    fi
    rm -f "$PID_FILE"
  fi
  pkill -x basalt 2>/dev/null || true
  for _ in $(seq 1 10); do
    pgrep -x basalt >/dev/null 2>&1 || break
    sleep 0.5
  done
  pgrep -x basalt >/dev/null 2>&1 && pkill -9 -x basalt 2>/dev/null || true
  pkill -x basalt-vision 2>/dev/null || true
  for _ in $(seq 1 10); do
    pgrep -x basalt-vision >/dev/null 2>&1 || break
    sleep 0.2
  done
  pgrep -x basalt-vision >/dev/null 2>&1 && pkill -9 -x basalt-vision 2>/dev/null || true
}

configure_vision_env() {
  if [ -n "${VISION_TMPDIR:-}" ] && [ -d "$VISION_TMPDIR" ] && [ -w "$VISION_TMPDIR" ]; then
    export BASALT_VISION_TMPDIR="$VISION_TMPDIR"
  fi
}

run_foreground() {
  configure_vision_env
  build_serve_args
  exec "$BASALT_BIN" "${SERVE_ARGS[@]}"
}

start_server() {
  stop_server
  configure_vision_env
  build_serve_args
  nohup "$BASALT_BIN" "${SERVE_ARGS[@]}" < /dev/null > "$LOG_FILE" 2>&1 &
  echo "$!" > "$PID_FILE"
  echo "Started basalt serve (pid=$!, host=$HOST:$PORT, log=$LOG_FILE)"
}

wait_ready() {
  local timeout_s="${1:-180}"
  local deadline=$((SECONDS + timeout_s))
  local probe_host="$HOST"
  [ "$probe_host" = "0.0.0.0" ] && probe_host="127.0.0.1"
  local curl_auth=()
  if [ -n "$API_KEY_FILE" ] && [ -s "$API_KEY_FILE" ]; then
    local key
    key="$(head -n 1 "$API_KEY_FILE" | tr -d '\r\n')"
    [ -n "$key" ] && curl_auth=(-H "Authorization: Bearer $key")
  fi
  while [ "$SECONDS" -lt "$deadline" ]; do
    if ! pgrep -x basalt >/dev/null 2>&1; then
      echo "ERROR: basalt serve is not running:" >&2
      tail -n 60 "$LOG_FILE" >&2 || true
      return 1
    fi
    if curl -sf "${curl_auth[@]}" "http://${probe_host}:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "READY: http://${probe_host}:${PORT}/v1/models"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: Timed out after ${timeout_s}s waiting for basalt serve" >&2
  tail -n 60 "$LOG_FILE" >&2 || true
  return 1
}

cmd="${1:-}"
case "$cmd" in
  run)     run_foreground ;;
  print)
    configure_vision_env
    build_serve_args
    printf '%q ' "$BASALT_BIN" "${SERVE_ARGS[@]}"
    printf '\n'
    ;;
  start)   start_server ;;
  stop)    stop_server && echo "Stopped." ;;
  restart) start_server && wait_ready "${2:-180}" ;;
  wait)    wait_ready "${2:-180}" ;;
  status)
    if is_running; then
      pgrep -a basalt || true
    else
      echo "Not running"
      exit 1
    fi
    ;;
  logs)    tail -n "${2:-80}" "$LOG_FILE" ;;
  *)       usage; exit 2 ;;
esac
