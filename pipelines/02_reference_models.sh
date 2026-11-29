#!/bin/bash
# Reference points: the official Qwen2.5-1.5B-Instruct at full precision, and the original 3B
# converted to GGUF and quantized (f16 and Q4_K_M), evaluated through llama.cpp's own server.
# The 3B f16 GGUF run is the engine check: same weights, same settings, llama.cpp against vLLM.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ST=$R/refs_status.log
trap 'step "FAILED line $LINENO (see the last log)"; docker rm -f lcpp >/dev/null 2>&1 || true' ERR

step "R1 official 1.5B (vLLM, 700 + 50 questions)"
ev $M/qwen2.5-1.5b-instruct R700_1.5b eval_set_700.jsonl
ev $M/qwen2.5-1.5b-instruct R50_1.5b eval_set.jsonl

step "R2 original 3B to GGUF: f16, then Q4_K_M"
[ -f $G/qwen3b-f16.gguf ] || hf $LLAMA_CPP/convert_hf_to_gguf.py $M/qwen2.5-3b-instruct --outtype f16 --outfile $G/qwen3b-f16.gguf > $R/gguf_3b.log 2>&1
[ -f $G/qwen3b-Q4_K_M.gguf ] || $LLAMA_CPP/build/bin/llama-quantize $G/qwen3b-f16.gguf $G/qwen3b-Q4_K_M.gguf Q4_K_M >> $R/gguf_3b.log 2>&1

T3=$M/qwen2.5-3b-instruct
step "R3 3B Q4_K_M in llama-server (700 + 50 questions)"
serve lcpp 8080 qwen3b-Q4_K_M.gguf 32 327680
evl qwen3b-Q4_K_M.gguf R700_3b_q4 eval_set_700.jsonl $T3 8080
evl qwen3b-Q4_K_M.gguf R50_3b_q4 eval_set.jsonl $T3 8080
step "R4 3B f16 GGUF in llama-server (engine check against vLLM)"
serve lcpp 8080 qwen3b-f16.gguf 32 327680
evl qwen3b-f16.gguf R700_3b_f16gguf eval_set_700.jsonl $T3 8080
docker rm -f lcpp > /dev/null
step "REFS DONE"
