# Per-tag INT2/INT4 sensitivity from a BFCL Memory KV+Q capture.
#
# Usage: bash scripts/bfcl/analyse_perturbation.sh CAPTURE_DIR TOKENIZER [CHAT_TEMPLATE_FAMILY]
#   CAPTURE_DIR  experiment dir of the capture run (contains kv_captures/)
#   TOKENIZER    Qwen/Qwen3-14B, Qwen/Qwen3-32B, Qwen/Qwen3-235B-A22B-Instruct-2507-FP8
#                or tiiuae/Falcon3-10B-Instruct.
# Falcon3: pass `falcon` as CHAT_TEMPLATE_FAMILY. Its role headers and tool
# brackets are multi-token, so their IDs must be resolved from the tokenizer;
# with the Qwen defaults no messages are found and the per-tag signal collapses.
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
  --save-json "$EXP/calibration_out/ds_bfcl_memory.json"
