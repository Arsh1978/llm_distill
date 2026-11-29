#!/bin/bash
# CPU speed benchmark on a laptop (ours: AMD Ryzen 5 5600U, 6 cores / 12 threads, 24 GB RAM,
# Windows 11, run from Git Bash). Same prompts and settings as the GPU speed runs, but CPU only:
# llama.cpp b12808 CPU build, 6 threads, context 4096, one request at a time, 256 tokens each.
#
# Setup:
#   1. Download the llama.cpp b12808 release for your OS from
#      https://github.com/ggml-org/llama.cpp/releases/tag/b12808 (Windows: llama-b12808-bin-win-cpu-x64.zip)
#      and unzip it, e.g. into tools/llama-b12808-cpu/.
#   2. Put the GGUF files into models/gguf/ (see the README for building or checking them).
#   3. bash pipelines/laptop_cpu_benchmark.sh [model ...]
#      With no arguments every model below that exists in models/gguf/ is measured.
#
# Per model it writes results/speed_cpu_<model>.jsonl + _summary.json (bench_speed.py) and
# results/llamabench_cpu_<model>.json (llama-bench: pp512 prompt speed and tg128 generation speed).
# Close other heavy programs first; the numbers depend on what else the CPU is doing.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT/scripts"
PY=${PY:-python}                                   # the environment from requirements.txt
LLAMA_BIN=${LLAMA_BIN:-$ROOT/tools/llama-b12808-cpu}
THREADS=${THREADS:-6}                              # physical cores
PORT=${PORT:-8090}
G=../models/gguf; R=../results; ST=$R/cpu_bench_status.log
EXE=""; [ -f "$LLAMA_BIN/llama-server.exe" ] && EXE=".exe"
step() { echo "$(date '+%F %T') $*" | tee -a $ST; }
stop_server() { if [ -n "$EXE" ]; then taskkill //F //IM llama-server.exe > /dev/null 2>&1; else kill "$SPID" 2>/dev/null; fi; sleep 5; }

# model name -> Hugging Face folder that holds its tokenizer (all Qwen2.5 models share one tokenizer)
tok_for() {
  case $1 in
    ours44-kd*) echo ../models/kdbig_w4864 ;;
    ours15-kd*) echo ../models/kd15_w3840 ;;
    qwen0.5b*)  echo ../models/qwen2.5-0.5b-instruct ;;
    *)          echo ../models/qwen2.5-3b-instruct ;;
  esac
}
MODELS=${*:-"ours44-kd-Q4_K_M qwen3b-Q4_K_M qwen1.5b-Q4_K_M ours44-kd-Q8_0 qwen3b-Q8_0 ours44-kd-f16 qwen3b-f16 ours15-kd-Q4_K_M qwen0.5b-Q4_K_M"}

step "CPU benchmark start ($THREADS threads)"
for n in $MODELS; do
  [ -f $R/speed_cpu_${n}_summary.json ] && { step "$n already measured, skipped"; continue; }
  [ -f $G/$n.gguf ] || { step "missing $n.gguf, skipped"; continue; }
  "$LLAMA_BIN/llama-server$EXE" -m $G/$n.gguf -t $THREADS -np 1 -c 4096 --host 127.0.0.1 --port $PORT > $R/server_cpu_$n.log 2>&1 &
  SPID=$!
  ok=0; for i in $(seq 1 120); do curl -sf localhost:$PORT/props | grep -q model && { ok=1; break; }; sleep 2; done
  [ $ok = 1 ] || { step "server $n did not start"; stop_server; continue; }
  pid=$($PY -c "import psutil;print([p.pid for p in psutil.process_iter(['name']) if p.info['name'] in ('llama-server','llama-server.exe')][0])")
  step "speed $n (server pid $pid)"
  $PY bench_speed.py http://127.0.0.1:$PORT cpu_$n --tokenizer $(tok_for $n) --pid $pid > $R/speed_cpu_$n.log 2>&1 || step "bench_speed $n failed"
  stop_server
  step "llama-bench $n"
  "$LLAMA_BIN/llama-bench$EXE" -m $G/$n.gguf -t $THREADS -p 512 -n 128 -r 3 -o json > $R/llamabench_cpu_$n.json 2> $R/llamabench_cpu_$n.log || step "llama-bench $n failed"
done
step "CPU BENCHMARK DONE (table: python scripts/summarize_speed.py)"
