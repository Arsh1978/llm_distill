#!/bin/bash
# Build the GGUF files on a laptop from the Hugging Face folders, with the same llama.cpp
# converter commit (8e23278) and quantizer build (b12808) as the GPU server. We did this for
# every file and the results were byte-identical to the server's (checksums/SHA256SUMS.txt).
#
# Setup:
#   git clone https://github.com/ggml-org/llama.cpp tools/llama.cpp-src && git -C tools/llama.cpp-src checkout 8e23278
#   pip install sentencepiece      (the Qwen tokenizer conversion imports it)
#   the llama.cpp b12808 CPU release unzipped into tools/llama-b12808-cpu/ (see laptop_cpu_benchmark.sh)
#
# Usage: bash pipelines/laptop_build_gguf.sh
# Existing files are never overwritten. Missing source folders are skipped.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PY=${PY:-python}
SRC=${LLAMA_SRC:-tools/llama.cpp-src}
LLAMA_BIN=${LLAMA_BIN:-tools/llama-b12808-cpu}
Q=$LLAMA_BIN/llama-quantize; [ -f $Q.exe ] && Q=$Q.exe
export PYTHONPATH=$SRC/gguf-py
G=models/gguf; mkdir -p $G

build() { # build <hf folder> <name> <quant types...>
  local src=$1 name=$2; shift 2
  [ -f $src/config.json ] || { echo "skip $name: $src not found"; return; }
  [ -f $G/$name-f16.gguf ] || $PY $SRC/convert_hf_to_gguf.py $src --outtype f16 --outfile $G/$name-f16.gguf > $G/conv_$name.log 2>&1 || { echo "convert $name failed (see $G/conv_$name.log)"; return; }
  for q in "$@"; do
    [ -f $G/$name-$q.gguf ] || $Q $G/$name-f16.gguf $G/$name-$q.gguf $q > $G/q_${name}_$q.log 2>&1 || echo "quantize $name $q failed"
  done
}
build models/qwen2.5-3b-instruct   qwen3b    Q8_0 Q4_K_M
build models/kdbig_w4864           ours44-kd Q8_0 Q4_K_M
build models/kd15_w3840            ours15-kd Q8_0 Q4_K_M
build models/qwen2.5-1.5b-instruct qwen1.5b  Q4_K_M
build models/qwen2.5-0.5b-instruct qwen0.5b  Q4_K_M
cd models && sha256sum -c ../checksums/SHA256SUMS.txt --ignore-missing
