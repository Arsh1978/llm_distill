#!/bin/bash
# Convert our final 3B cut (kdbig_w4864) and the official 1.5B to GGUF (f16, Q8_0, Q4_K_M) and
# evaluate the GGUF files in llama.cpp's server. The f16 run checks that conversion is lossless
# (it should match the vLLM score of the same model).
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ST=$R/gguf2_status.log
trap 'step "FAILED line $LINENO (see the last log)"; docker rm -f lcpp >/dev/null 2>&1 || true' ERR

conv() { # conv <hf model dir> <gguf name prefix>
  [ -f $G/$2-f16.gguf ] || hf $LLAMA_CPP/convert_hf_to_gguf.py $1 --outtype f16 --outfile $G/$2-f16.gguf > $R/gguf_$2.log 2>&1
  for q in Q8_0 Q4_K_M; do
    [ -f $G/$2-$q.gguf ] || $LLAMA_CPP/build/bin/llama-quantize $G/$2-f16.gguf $G/$2-$q.gguf $q >> $R/gguf_$2.log 2>&1
  done
}
step "G1 convert ours (kdbig_w4864), the official 1.5B and the 3B Q8_0"
conv $M/kdbig_w4864 ours44-kd
conv $M/qwen2.5-1.5b-instruct qwen1.5b
[ -f $G/qwen3b-Q8_0.gguf ] || $LLAMA_CPP/build/bin/llama-quantize $G/qwen3b-f16.gguf $G/qwen3b-Q8_0.gguf Q8_0 > $R/gguf_q8_qwen3b.log 2>&1
(cd $G && sha256sum *.gguf) | tee $R/gguf_sha256.txt >> $ST

TO=$M/kdbig_w4864; T15=$M/qwen2.5-1.5b-instruct
step "G2 ours f16 GGUF (engine check)"
serve lcpp 8080 ours44-kd-f16.gguf 32 327680
evl ours44-kd-f16.gguf G700_ours_f16 eval_set_700.jsonl $TO 8080
step "G3 ours Q4_K_M"
serve lcpp 8080 ours44-kd-Q4_K_M.gguf 32 327680
evl ours44-kd-Q4_K_M.gguf G700_ours_q4 eval_set_700.jsonl $TO 8080
evl ours44-kd-Q4_K_M.gguf G50_ours_q4 eval_set.jsonl $TO 8080
step "G4 official 1.5B Q4_K_M"
serve lcpp 8080 qwen1.5b-Q4_K_M.gguf 32 327680
evl qwen1.5b-Q4_K_M.gguf G700_1p5b_q4 eval_set_700.jsonl $T15 8080
evl qwen1.5b-Q4_K_M.gguf G50_1p5b_q4 eval_set.jsonl $T15 8080
docker rm -f lcpp > /dev/null
step "GGUF DONE"
