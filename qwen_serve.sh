#!/bin/bash
# VLLM_USE_PRECOMPILED=1 uv pip install --editable . --torch-backend=auto
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_SPEC_DECODE_PIECEWISE_DECODE_GRAPH=1
vllm serve /home/zj/hyq/Qwen3.6-27B-FP8 \
  --speculative-config '{"method": "qwen3_next_mtp", "num_speculative_tokens": 7}' \
  --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --tensor-parallel-size 1 \
  --served-model-name qwen36_27b_fp8 \
  --max-model-len 16384 \
  --host 0.0.0.0 \
  --port 22222 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code \
  --max-num-seqs 1 \
  --attention-backend FLASHINFER
