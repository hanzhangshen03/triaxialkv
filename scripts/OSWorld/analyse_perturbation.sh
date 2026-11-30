# Per-tag INT2/INT4 sensitivity from a OSWorld KV+Q capture.
#
# Usage: bash scripts/OSWorld/analyse_perturbation.sh CAPTURE_DIR TOKENIZER [CHAT_TEMPLATE_FAMILY]
#   CAPTURE_DIR  experiment dir of the capture run (contains kv_captures/)
#   TOKENIZER    Qwen/Qwen3-VL-8B-Thinking, Qwen/Qwen3-VL-32B-Thinking or OpenGVLab/InternVL3_5-38B.
#                The chat-template family (Qwen vs InternVL) is auto-detected from it.
EXP=$(realpath "${1:?capture dir}"); TOKENIZER=${2:?tokenizer}; FAMILY=${3:-}
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a
source .env
set +a
mkdir -p "$EXP/calibration_out"
python calibration/analyze_attention_perturbation.py \
  --capture-dir "$EXP/kv_captures" \
  --layers all \
  --head-agg max \
  --tokenizer "$TOKENIZER" \
  ${FAMILY:+--chat-template-family "$FAMILY"} \
  --save-json "$EXP/calibration_out/ds_osworld.json"
