#!/usr/bin/env bash
# Launch an OSCAR INT2-KV server for Qwen3-VL-32B-Thinking, for main.py to
# attach to via configs/osworld/osworld_oscar.yaml (backend: external).
#
# OSCAR is a separate SGLang fork in its own conda env, so it can't be spawned
# by main.py.  With INT2 KV, OSCAR's "triton" backend runs prefill through FlashAttention
# and decode through its own Triton kernel; a 64-token sink and a 256-token
# recent window per request stay in BF16.
# Settings follow OSCAR/rotation/qwen3-vl-32B-thinking/serve.sh,
# minus --reasoning-parser: the BF16/FP4/KIVI OSWorld servers ran without one,
# and the qwen3-vl agent reads the inline <think> block either way.
# mem-fraction 0.70 (not OSCAR's 0.80): at 0.80 the 20 GB HP arena left ~12 GB
# for activations and a ~10k-token screenshot prefill OOMed.
#
# KV=bf16 serves the same fork with an unquantized KV cache (no OSCAR env, same
# attention backends) as the control for whether a gap comes from INT2 or the fork:
#   KV=bf16 bash scripts/OSWorld/serve_oscar.sh
#
# Other models: set MODEL and ROT (the rotations/ dir from OSCAR's compute_rotation.sh), e.g.
#   MODEL=OpenGVLab/InternVL3_5-38B ROT=$OSCAR/rotation/internvl3_5-38B/GPQA/<calib>/rotations ...
# TP sets the tensor-parallel size and MEM the static memory fraction. The BFCL
# runs used MEM=0.80 (0.85 and TP=2 for Qwen3-235B-A22B-Instruct-2507-FP8), e.g.
#   MODEL=Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 TP=2 MEM=0.85 \
#   ROT=$OSCAR_ROOT/rotation/qwen3-235B-A22B-instruct-2507-fp8/GPQA/<calib>/rotations \
#   bash scripts/OSWorld/serve_oscar.sh
set -euo pipefail

# The oscar env has no python-dotenv; pull HF_TOKEN / HF_HUB_CACHE / OSCAR_* from .env.
if [ -f .env ]; then set -a; . ./.env; set +a; fi
: "${OSCAR_ROOT:?set OSCAR_ROOT in .env}" "${OSCAR_PYTHON:?set OSCAR_PYTHON in .env}"

MODEL=${MODEL:-Qwen/Qwen3-VL-32B-Thinking}
ROT=${ROT:-$OSCAR_ROOT/rotation/qwen3-vl-32B-thinking/GPQA/seq30000_prompt121_group128/rotations}
KV=${KV:-int2}
PORT=${PORT:-30001}
TP=${TP:-1}
MEM=${MEM:-0.70}
LOG=${LOG:-./experiments/oscar_server.log}
export HF_HUB_OFFLINE=1

# ninja must be on PATH: OSCAR JIT-compiles a kernel on the first overlap
# decode, and a missing ninja kills the scheduler minutes into the run.
export PATH=$(dirname "$OSCAR_PYTHON"):$PATH

if [ "$KV" = int2 ]; then
  export SGLANG_ENABLE_MIXED_KV_WINDOWS=1
  export SGLANG_OSCAR_K_ROTATION_PATH=$ROT/k_rotation_qqt_r_h_pbr.pt
  export SGLANG_OSCAR_V_ROTATION_PATH=$ROT/v_rotation_sst_r_h_pbr.pt
  export SGLANG_OSCAR_K_CLIP_RATIO=0.96
  export SGLANG_OSCAR_V_CLIP_RATIO=0.92
  export SGLANG_OSCAR_ABSORB_V_ROTATION=1
  export SGLANG_MIXED_KV_PREFIX_TOKENS=64
  export SGLANG_MIXED_KV_RECENT_TOKENS=256
  export SGLANG_MIXED_KV_HP_MAX_SPLITS=8
  export SGLANG_MIXED_KV_HP_DTYPE=bfloat16
  export SGLANG_MIXED_KV_SCALE_DTYPE=float32
  export SGLANG_MIXED_KV_HP_PREFIX_POOL_TOKENS=16384
  KV_ARGS=(--kv-cache-dtype int2 --kv-cache-quant-group-size 128)
elif [ "$KV" = bf16 ]; then
  KV_ARGS=(--kv-cache-dtype auto)
else
  echo "KV must be int2 or bf16, got '$KV'" >&2; exit 1
fi

python -m sglang.launch_server \
  --model-path "$MODEL" \
  --tensor-parallel-size "$TP" \
  --dtype bfloat16 \
  "${KV_ARGS[@]}" \
  --prefill-attention-backend triton \
  --decode-attention-backend triton \
  --max-running-requests 256 \
  --mem-fraction-static "$MEM" \
  --trust-remote-code \
  --host 127.0.0.1 \
  --port "$PORT" \
  2>&1 | tee -a "$LOG"
