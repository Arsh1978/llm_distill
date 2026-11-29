#!/bin/bash
# Shared settings and helpers for every pipeline script. Each pipeline sources this file.
#
# Override any path before running a pipeline, for example:
#   HF_PY=/opt/hf/bin/python VLLM_PY=/opt/vllm/bin/python bash pipelines/01_prune_and_lora.sh
#
# Layout: the pipelines run from scripts/ and write to the normal repository folders:
#   models/   pruned and trained models, GGUF files in models/gguf/
#   data/     generated training data (self calibration, teacher answers, the KD corpus)
#   results/  eval outputs (eval_<tag>.jsonl + eval_<tag>_summary.json), logs, status files
# Our own GPU run wrote the same files; they are committed under results/run2/results/.

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HF_PY=${HF_PY:-$HOME/venv/bin/python}            # torch, transformers, peft, bitsandbytes (requirements.txt)
VLLM_PY=${VLLM_PY:-$HOME/venv-vllm/bin/python}   # vLLM for fast evals and teacher generation (requirements-vllm.txt)
LLAMA_CPP=${LLAMA_CPP:-$HOME/llama.cpp}          # llama.cpp source at commit 8e23278 with build/bin/llama-quantize
# Official llama.cpp CUDA server image, pinned by digest (build b12808). Every GGUF eval used it.
LLAMA_IMG=${LLAMA_IMG:-ghcr.io/ggml-org/llama.cpp@sha256:c94503b4e7839fcacebc7fd04b7cef66376dc15a38e50e221e73871241a12982}
LLAMA_BENCH_IMG=${LLAMA_BENCH_IMG:-ghcr.io/ggml-org/llama.cpp:full-cuda-b12808}

M=../models; G=../models/gguf; D=../data; R=../results
mkdir -p "$ROOT/models/gguf" "$ROOT/results"
cd "$ROOT/scripts"

step() { echo "$(date '+%F %T') $*" | tee -a "$ST"; }
hf() { "$HF_PY" "$@"; }
vl() { "$VLLM_PY" "$@"; }

# vLLM eval: ev <model_dir> <tag> <eval_set file in data/>. Skipped when the summary exists.
ev() {
  [ -f $R/eval_$2_summary.json ] && return 0
  vl run_eval.py "$1" "$2" --eval-set "$3" --vllm > $R/eval_$2.log 2>&1
  grep -H '"accuracy"' $R/eval_$2_summary.json | tee -a "$ST"
}

# Start llama-server in Docker: serve <container> <host_port> <gguf file> <parallel slots> <context>
# 32 slots x 10,240 tokens (context 327,680) for accuracy runs; 1 slot x 4,096 for speed runs.
# Do not use host port 8086 on machines that run InfluxDB (its default port).
serve() {
  docker rm -f "$1" >/dev/null 2>&1 || true
  docker run -d --name "$1" --gpus all -v "$ROOT/models/gguf:/models" -p "$2:8080" "$LLAMA_IMG" \
    -m "/models/$3" -ngl 99 -np "$4" -c "$5" --host 0.0.0.0 --port 8080 > /dev/null
  for i in $(seq 1 100); do
    curl -sf "localhost:$2/props" | grep -q model && return 0   # /props, not /health: proves it is llama-server
    sleep 3
  done
  step "server $1 ($3) did not start"; docker logs "$1" 2>&1 | tail -20 >> "$ST"; return 1
}

# llama.cpp eval: evl <gguf file> <tag> <eval_set> <tokenizer dir> <port>
evl() {
  [ -f $R/eval_$2_summary.json ] && return 0
  rm -f $R/eval_$2.jsonl
  vl run_eval.py "$G/$1" "$2" --eval-set "$3" --server "http://localhost:$5" --tokenizer "$4" > $R/eval_$2.log 2>&1
  grep -H '"accuracy"' $R/eval_$2_summary.json | tee -a "$ST"
}

# GPU speed run: speed <gguf name without .gguf> <tokenizer dir> <port>
speed() {
  [ -f $R/speed_gpu_$1_summary.json ] && return 0
  serve lcppS "$3" "$1.gguf" 1 4096 || return 1
  local pid; pid=$(docker inspect -f '{{.State.Pid}}' lcppS)
  vl bench_speed.py "http://localhost:$3" "gpu_$1" --tokenizer "$2" --pid "$pid" --gpu > $R/speed_gpu_$1.log 2>&1
  docker rm -f lcppS > /dev/null
  grep -E '"all_gen_tok_s_median"' $R/speed_gpu_$1_summary.json | sed "s/^/$1 /" | tee -a "$ST"
}
