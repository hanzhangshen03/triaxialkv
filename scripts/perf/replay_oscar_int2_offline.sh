#!/usr/bin/env bash
# Offline replay of the OSWorld Qwen3-VL-32B-Thinking trace through OSCAR's
# INT2 KV cache.
#
# OSCAR is a separate SGLang fork with its own conda env, so this runs
# scripts/perf/replay_offline.py under the oscar interpreter instead of going
# through main.py (that env has no python-dotenv).  The script itself
# imports nothing from triaxialkv, so it drives OSCAR's Engine unmodified.
#
#   MODE=int2   OSCAR rotation + INT2 KV (default)
#   MODE=bf16   same env, same script, unquantized KV: a control that
#               separates OSCAR's KV format from the SGLang version of its
#               fork.  The paper reports OSCAR's speedup against the SGLang
#               BF16 baseline (configs/replay/replay_bf16_flashinfer_triton.yaml).
#
# With INT2 KV, OSCAR's "triton" backend runs prefill through FlashAttention and decode
# through its own Triton kernel.  A 64-token sink and a 256-token recent
# window per request stay in BF16 (OSCAR's documented settings).
set -euo pipefail

MODE=${MODE:-int2}

TRACE=${1:?usage: replay_oscar_int2_offline.sh TRACE_DIR  (dumped_requests/ of the trace-capture run)}
SAVE_DIR=./experiments/replay_offline_Qwen3-VL-32B-Thinking_OSWorld_OSCAR_${MODE^^}_1000_requests

# main.py normally loads .env via python-dotenv, which the oscar env does not
# have — pull HF_TOKEN / HF_HUB_CACHE / OSCAR_* in from the shell instead.
if [ -f .env ]; then set -a; . ./.env; set +a; fi
: "${OSCAR_ROOT:?set OSCAR_ROOT in .env}" "${OSCAR_PYTHON:?set OSCAR_PYTHON in .env}"
ROT=$OSCAR_ROOT/rotation/qwen3-vl-32B-thinking/GPQA/seq30000_prompt121_group128/rotations

if [ "$MODE" = "int2" ]; then
  # OSCAR rotation + mixed BF16-window / INT2-bulk KV pool.  Paths must be
  # absolute: OSCAR's docs use paths relative to the OSCAR repo, but cwd here
  # is triaxialkv.  These are read in the scheduler subprocess, which inherits
  # the environment, so exporting before launch is enough.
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

  KV_ARGS=(
    --kv-cache-dtype int2
    --kv-cache-quant-group-size 128
    --prefill-attention-backend triton
    --decode-attention-backend triton
  )
else
  # Same Triton kernels so the comparison isolates the KV format, not the
  # attention backend.
  KV_ARGS=(
    --prefill-attention-backend triton
    --decode-attention-backend triton
  )
fi

mkdir -p "$SAVE_DIR"

"$OSCAR_PYTHON" scripts/perf/replay_offline.py \
  --model-path Qwen/Qwen3-VL-32B-Thinking \
  --tp-size 1 \
  --dtype bfloat16 \
  --mem-fraction-static 0.75 \
  --max-running-requests 256 \
  --trust-remote-code \
  --disable-radix-cache \
  "${KV_ARGS[@]}" \
  --input-folder "$TRACE" \
  --req-number 1000 \
  --req-start 0 \
  --batch-size 500 \
  --warmup-frac 0 \
  --skip-warmup \
  --ignore-eos \
  --no-latency-metrics \
  --save-dir "$SAVE_DIR" \
  2>&1 | tee "$SAVE_DIR/log.log"
