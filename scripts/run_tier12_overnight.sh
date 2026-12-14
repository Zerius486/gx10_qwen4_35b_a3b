#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/Projects/gx10_qwen4_35b_a3b}"
BASALT_DIR="${BASALT_DIR:-$HOME/Projects/basalt}"
DATASETS_DIR="${DATASETS_DIR:-/tmp/bench_datasets}"
MODELS_DIR="${MODELS_DIR:-$HOME/models/qwen4_35b_a3b}"

Q8_MODEL="${Q8_MODEL:-$MODELS_DIR/Qwen4-35B-A3B-Q8_0-HCFP8.basalt}"
MIX8_MODEL="${MIX8_MODEL:-$MODELS_DIR/Qwen4-35B-A3B-MIX8-32-HCFP8.basalt}"
NVFP4_MODEL="${NVFP4_MODEL:-$MODELS_DIR/Qwen4-35B-A3B-NVFP4-HCFP8.basalt}"

BASALT_PY="${BASALT_PY:-$BASALT_DIR/.venv/bin/python}"
PROJ_PY="${PROJ_PY:-$REPO_DIR/.venv/bin/python}"
GPU_PY="${GPU_PY:-$HOME/gpu_env/bin/python}"

RAW_DIR="$REPO_DIR/results/raw_overnight"
mkdir -p "$RAW_DIR"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

stage_done() {
  [ -f "$RAW_DIR/.stage_${1}.done" ]
}

mark_done() {
  touch "$RAW_DIR/.stage_${1}.done"
}

restore_production_service() {
  local rc=$?
  log "Cleanup triggered (exit_code=$rc): stopping temporary serve.sh and restoring basalt-qwen4.service..."
  HOST=127.0.0.1 "$REPO_DIR/scripts/serve.sh" stop >/dev/null 2>&1 || true
  systemctl --user start basalt-qwen4.service || true

  local api_key=""
  if [ -s "$HOME/.basalt_api_key" ]; then
    api_key="$(head -n 1 "$HOME/.basalt_api_key" | tr -d '\r\n')"
  fi
  local auth_hdr=()
  [ -n "$api_key" ] && auth_hdr=(-H "Authorization: Bearer $api_key")

  local deadline=$((SECONDS + 240))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if systemctl --user is-active --quiet basalt-qwen4.service && \
       curl -sf "${auth_hdr[@]}" "http://127.0.0.1:8000/v1/models" 2>/dev/null | grep -q '"loaded": true'; then
      log "Production basalt-qwen4.service restored and model loaded."
      return 0
    fi
    sleep 3
  done
  log "WARNING: Timed out waiting for basalt-qwen4.service readiness probe."
}
trap restore_production_service EXIT

cd "$REPO_DIR"
rm -f "$RAW_DIR/OVERNIGHT_DONE"

log "Stopping basalt-qwen4.service before benchmark run..."
systemctl --user stop basalt-qwen4.service || true
HOST=127.0.0.1 "$REPO_DIR/scripts/serve.sh" stop >/dev/null 2>&1 || true
sleep 2

cat << 'EOF' > "$RAW_DIR/sampling_meta.json"
{
  "low_effort": {
    "reasoning_effort": "low",
    "temperature": 0.0,
    "thinking_temperature": 0.0,
    "seed": 42,
    "note": "Deterministic greedy verified on preflight (0/5 truncations/loops)"
  },
  "high_effort_math": {
    "reasoning_effort": "high",
    "thinking_temperature": 0.7,
    "temperature": 0.2,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.3,
    "seed": 42
  },
  "niah_256k": {
    "reasoning_effort": "off",
    "temperature": 0.0,
    "seed": 42,
    "max_tokens": 64
  }
}
EOF

# Stage 1: Tier 1A - 4-Domain KLD & PPL (Q8_0 vs MIX8-32 vs NVFP4)
if ! stage_done "1_kld"; then
  log "Stage 1: Running 4-domain KLD / PPL suite across Q8_0, MIX8-32, NVFP4..."
  "$BASALT_PY" "$REPO_DIR/scripts/bench_kld_ppl.py" \
    --basalt-dir "$BASALT_DIR" \
    --repo-dir "$REPO_DIR" \
    --datasets-dir "$DATASETS_DIR" \
    --q8-model "$Q8_MODEL" \
    --mix8-model "$MIX8_MODEL" \
    --nvfp4-model "$NVFP4_MODEL" \
    --out "$REPO_DIR/results/kld_ppl_summary.json"
  mark_done "1_kld"
else
  log "Stage 1 already complete, skipping."
fi

# Stage 2: Tier 1B - 3-Pack basalt-bench throughput (p=16k,32k,64k + conv,struct,prose)
if ! stage_done "2_bench3"; then
  log "Stage 2: Running 3-pack basalt-bench throughput (Q8_0, MIX8-32, NVFP4)..."
  for pair in "q8:$Q8_MODEL" "mix8:$MIX8_MODEL" "nvfp4:$NVFP4_MODEL"; do
    tag="${pair%%:*}"
    mpath="${pair#*:}"
    log "  basalt-bench ($tag)..."
    "$BASALT_DIR/bin/basalt-bench" \
      --model "$mpath" \
      -p 16384,32768,65536 \
      -t conv,struct,prose \
      -- --drafter dflash2 --kv int8 --mmap-experts --exp q8_tile_min=256 \
      > "$REPO_DIR/results/basalt_bench_${tag}.txt"
    cat "$REPO_DIR/results/basalt_bench_${tag}.txt"
  done
  "$PROJ_PY" "$REPO_DIR/scripts/parse_basalt_bench.py" \
    --arm q8 "$REPO_DIR/results/basalt_bench_q8.txt" \
    --arm mix8 "$REPO_DIR/results/basalt_bench_mix8.txt" \
    --arm nvfp4 "$REPO_DIR/results/basalt_bench_nvfp4.txt" \
    --out "$REPO_DIR/results/basalt_bench_3pack.json"
  mark_done "2_bench3"
else
  log "Stage 2 already complete, skipping."
fi

# Stage 3: Remove temporary NVFP4 pack now that Tier 1 is recorded
if [ -f "$NVFP4_MODEL" ]; then
  log "Stage 3: Removing temporary NVFP4 pack ($NVFP4_MODEL)..."
  rm -f "$NVFP4_MODEL"
fi

# Stage 4: Tier 2 - MIX8-32 public benchmarks via OpenAI API (VISION_MODE=off)
if ! stage_done "4_mix8_api"; then
  log "Stage 4: Starting MIX8-32 API server (HOST=127.0.0.1, VISION_MODE=off)..."
  MODEL_PROFILE=mix8 HOST=127.0.0.1 VISION_MODE=off "$REPO_DIR/scripts/serve.sh" restart 240

  log "  Stage 4.1: HumanEval+ (164 tasks) on MIX8-32 (low greedy)..."
  "$PROJ_PY" "$REPO_DIR/scripts/bench_humaneval_plus.py" generate \
    --dataset "$DATASETS_DIR/humaneval_plus.jsonl" \
    --out-samples "$RAW_DIR/humaneval_mix8_low.jsonl" \
    --out-telemetry "$RAW_DIR/humaneval_mix8_low_tel.jsonl" \
    --reasoning-effort low --temperature 0.0 --thinking-temperature 0.0 \
    --seed 42 --concurrency 6 --max-tokens 4096

  log "  Stage 4.2: MATH-500 (500 tasks) on MIX8-32 (low greedy)..."
  "$PROJ_PY" "$REPO_DIR/scripts/bench_math500.py" generate \
    --dataset "$DATASETS_DIR/math500_test.jsonl" \
    --out-jsonl "$RAW_DIR/math500_mix8_low.jsonl" \
    --reasoning-effort low --temperature 0.0 --thinking-temperature 0.0 \
    --seed 42 --concurrency 6 --max-tokens 8192

  log "  Stage 4.3: MATH-500 (500 tasks) on MIX8-32 (high tuned preset)..."
  "$PROJ_PY" "$REPO_DIR/scripts/bench_math500.py" generate \
    --dataset "$DATASETS_DIR/math500_test.jsonl" \
    --out-jsonl "$RAW_DIR/math500_mix8_high.jsonl" \
    --reasoning-effort high --thinking-temperature 0.7 --temperature 0.2 \
    --top-p 0.95 --top-k 20 --presence-penalty 0.3 \
    --seed 42 --concurrency 6 --max-tokens 16384

  log "  Stage 4.4: 256K Multi-Depth NIAH (5x5=25 cells) on MIX8-32..."
  "$BASALT_PY" "$REPO_DIR/scripts/bench_niah_256k.py" \
    --basalt-dir "$BASALT_DIR" \
    --wikitext "$DATASETS_DIR/wikitext2_test.txt" \
    --tokenizer-model "$Q8_MODEL" \
    --arm-name mix8 \
    --contexts 32768,65536,131072,196608,256000 \
    --depths 5,25,50,75,95 \
    --out "$REPO_DIR/results/niah_256k_summary.json"

  HOST=127.0.0.1 "$REPO_DIR/scripts/serve.sh" stop
  mark_done "4_mix8_api"
else
  log "Stage 4 already complete, skipping."
fi

# Stage 5: Tier 2 - Q8_0 paired reference runs via OpenAI API (VISION_MODE=off)
if ! stage_done "5_q8_api"; then
  log "Stage 5: Starting Q8_0-HCFP8 API server (HOST=127.0.0.1, VISION_MODE=off)..."
  MODEL_PROFILE=q8 HOST=127.0.0.1 VISION_MODE=off "$REPO_DIR/scripts/serve.sh" restart 240

  log "  Stage 5.1: HumanEval+ (164 tasks) on Q8_0 (low greedy)..."
  "$PROJ_PY" "$REPO_DIR/scripts/bench_humaneval_plus.py" generate \
    --dataset "$DATASETS_DIR/humaneval_plus.jsonl" \
    --out-samples "$RAW_DIR/humaneval_q8_low.jsonl" \
    --out-telemetry "$RAW_DIR/humaneval_q8_low_tel.jsonl" \
    --reasoning-effort low --temperature 0.0 --thinking-temperature 0.0 \
    --seed 42 --concurrency 6 --max-tokens 4096

  log "  Stage 5.2: MATH-500 (500 tasks) on Q8_0 (low greedy)..."
  "$PROJ_PY" "$REPO_DIR/scripts/bench_math500.py" generate \
    --dataset "$DATASETS_DIR/math500_test.jsonl" \
    --out-jsonl "$RAW_DIR/math500_q8_low.jsonl" \
    --reasoning-effort low --temperature 0.0 --thinking-temperature 0.0 \
    --seed 42 --concurrency 6 --max-tokens 8192

  log "  Stage 5.3: 256K NIAH spot-check (5 depths at 256000) on Q8_0..."
  "$BASALT_PY" "$REPO_DIR/scripts/bench_niah_256k.py" \
    --basalt-dir "$BASALT_DIR" \
    --wikitext "$DATASETS_DIR/wikitext2_test.txt" \
    --tokenizer-model "$Q8_MODEL" \
    --arm-name q8_256k \
    --contexts 256000 \
    --depths 5,25,50,75,95 \
    --out "$REPO_DIR/results/niah_256k_summary.json"

  HOST=127.0.0.1 "$REPO_DIR/scripts/serve.sh" stop
  mark_done "5_q8_api"
else
  log "Stage 5 already complete, skipping."
fi

# Stage 6: Auto-grade MATH-500 with sympy + render KLD & NIAH plots on gx10
log "Stage 6: Grading MATH-500 (sympy) and plotting KLD & NIAH charts..."
SAMPLING_META="$(cat "$RAW_DIR/sampling_meta.json")"
"$GPU_PY" "$REPO_DIR/scripts/bench_math500.py" grade \
  --arm mix8_low "$RAW_DIR/math500_mix8_low.jsonl" \
  --arm mix8_high "$RAW_DIR/math500_mix8_high.jsonl" \
  --arm q8_low "$RAW_DIR/math500_q8_low.jsonl" \
  --sampling-json "$SAMPLING_META" \
  --out "$REPO_DIR/results/math500_summary.json"

"$PROJ_PY" "$REPO_DIR/scripts/plot_tier12_benchmarks.py" --only kld,niah --results-dir "$REPO_DIR/results"

touch "$RAW_DIR/OVERNIGHT_DONE"
log "All overnight stages completed cleanly!"
