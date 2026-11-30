# Per-tag INT2/INT4 sensitivity from a Claw-Eval KV+Q capture.
#
# Usage: bash scripts/claw_eval/analyse_perturbation.sh CAPTURE_DIR [TOKENIZER] [CHAT_TEMPLATE_FAMILY]
#   CAPTURE_DIR  experiment dir of the capture run (contains kv_captures/)
# The tokenizer is required for Qwen3.5: its special-token IDs differ from Qwen3's.
EXP=$(realpath "${1:?capture dir}"); TOKENIZER=${2:-Qwen/Qwen3.5-4B}; FAMILY=${3:-}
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
  --save-json "$EXP/calibration_out/ds_claw_multimodal.json"
