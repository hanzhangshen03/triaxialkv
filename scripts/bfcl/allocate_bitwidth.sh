# Per-tag bit allocation for a BFCL Memory capture.
#
# Usage: bash scripts/bfcl/allocate_bitwidth.sh CAPTURE_DIR [INT2_PERCENT] [AXES]
#   INT2_PERCENT  minimum share of tokens kept at INT2, in percent (default 75)
#   AXES          comma list of tag axes to keep (default time,modality,semantic);
#                 drop one for the axis ablation, e.g. time,modality
# Tag weights are cache-occupancy estimates: prefix-cached system prompts count
# once, so they are cheap to upgrade to 4-bit.
set -euo pipefail
EXP=$(realpath "${1:?capture dir}"); INT2_PERCENT=${2:-75}; AXES=${3:-}
cd "$(dirname "$0")/../.."
python calibration/allocate_bitwidth.py \
  --input "$EXP/calibration_out/ds_bfcl_memory.json" \
  --int2-percent "$INT2_PERCENT" \
  ${AXES:+--axes "$AXES"} \
  --output "$EXP/calibration_out/alloc_memory_int2_$INT2_PERCENT${AXES:+_${AXES//,/_}}.json"
