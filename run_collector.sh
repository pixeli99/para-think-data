#!/usr/bin/env bash
set -euo pipefail

# Resolve the directory containing this script so the command works from anywhere.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

INPUT_PATH="${INPUT_PATH:-${SCRIPT_DIR}/openr1_questions.jsonl}"
OUTPUT_PATH="${OUTPUT_PATH:-${SCRIPT_DIR}/outputs/openr1_parathinker.jsonl}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-VL-32B-Thinking}"
ANSWER_FIELD="${ANSWER_FIELD:-answer}"

mkdir -p "$(dirname "${OUTPUT_PATH}")"

python "${SCRIPT_DIR}/math_collect_parathinker_style.py" \
  --input "${INPUT_PATH}" \
  --output "${OUTPUT_PATH}" \
  --model "${MODEL_NAME}" \
  --answer_field "${ANSWER_FIELD}" \
  "$@"
