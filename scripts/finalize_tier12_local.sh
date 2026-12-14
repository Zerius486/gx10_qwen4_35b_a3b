#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_HOST="${REMOTE_HOST:-gx10}"
REMOTE_REPO="${REMOTE_REPO:-~/Projects/gx10_qwen4_35b_a3b}"
WORK_DIR="${WORK_DIR:-/tmp/bench_datasets}"

mkdir -p "$REPO_DIR/results" "$WORK_DIR/eval"

echo "[1/5] Pulling overnight raw outputs & summaries from ${REMOTE_HOST}..."
scp -r "${REMOTE_HOST}:${REMOTE_REPO}/results/raw_overnight" "$WORK_DIR/"
for fn in kld_ppl_summary.json basalt_bench_3pack.json niah_256k_summary.json \
          basalt_bench_q8.txt basalt_bench_mix8.txt basalt_bench_nvfp4.txt \
          math500_summary.json pareto_quant_kld_speed.png niah_256k_heatmap.png; do
  scp "${REMOTE_HOST}:${REMOTE_REPO}/results/${fn}" "$REPO_DIR/results/" 2>/dev/null || true
done

echo "[2/5] Running official EvalPlus HumanEval+ evaluation..."
cp "$WORK_DIR/raw_overnight/humaneval_mix8_low.jsonl" "$WORK_DIR/eval/humaneval_mix8_low.jsonl"
cp "$WORK_DIR/raw_overnight/humaneval_q8_low.jsonl" "$WORK_DIR/eval/humaneval_q8_low.jsonl"
if [ ! -f "$WORK_DIR/eval/humaneval_mix8_low_eval_results.json" ]; then
  uv run --with evalplus evalplus.evaluate --dataset humaneval --samples "$WORK_DIR/eval/humaneval_mix8_low.jsonl"
fi
if [ ! -f "$WORK_DIR/eval/humaneval_q8_low_eval_results.json" ]; then
  uv run --with evalplus evalplus.evaluate --dataset humaneval --samples "$WORK_DIR/eval/humaneval_q8_low.jsonl"
fi

SAMPLING_META="$(cat "$WORK_DIR/raw_overnight/sampling_meta.json" 2>/dev/null || echo '{}')"
python3 "$REPO_DIR/scripts/bench_humaneval_plus.py" summarize \
  --arm mix8_low "$WORK_DIR/eval/humaneval_mix8_low_eval_results.json" "$WORK_DIR/raw_overnight/humaneval_mix8_low_tel.jsonl" \
  --arm q8_low "$WORK_DIR/eval/humaneval_q8_low_eval_results.json" "$WORK_DIR/raw_overnight/humaneval_q8_low_tel.jsonl" \
  --sampling-json "$SAMPLING_META" \
  --out "$REPO_DIR/results/humaneval_plus_summary.json"

echo "[3/5] Re-grading MATH-500 with sympy + math-verify..."
uv run --with sympy,math-verify python3 "$REPO_DIR/scripts/bench_math500.py" grade \
  --arm mix8_low "$WORK_DIR/raw_overnight/math500_mix8_low.jsonl" \
  --arm mix8_high "$WORK_DIR/raw_overnight/math500_mix8_high.jsonl" \
  --arm q8_low "$WORK_DIR/raw_overnight/math500_q8_low.jsonl" \
  --sampling-json "$SAMPLING_META" \
  --out "$REPO_DIR/results/math500_summary.json"

echo "[4/5] Syncing graded summaries to ${REMOTE_HOST} & rendering all 3 charts..."
scp "$REPO_DIR/results/humaneval_plus_summary.json" "$REPO_DIR/results/math500_summary.json" \
  "${REMOTE_HOST}:${REMOTE_REPO}/results/"
ssh "$REMOTE_HOST" "cd ${REMOTE_REPO} && .venv/bin/python scripts/plot_tier12_benchmarks.py --results-dir results"

echo "[5/5] Pulling final rendered PNGs..."
scp "${REMOTE_HOST}:${REMOTE_REPO}/results/pareto_quant_kld_speed.png" \
    "${REMOTE_HOST}:${REMOTE_REPO}/results/public_benchmarks_comparison.png" \
    "${REMOTE_HOST}:${REMOTE_REPO}/results/niah_256k_heatmap.png" \
    "$REPO_DIR/results/"

echo "DONE! All summaries and charts are in $REPO_DIR/results/"
