#!/bin/bash
# Other ways to reach the 300 to 700 MB range, measured on the same rif700 set, so the edge
# model from 07 can be judged against them:
#   official Qwen2.5-0.5B-Instruct at full precision and at Q4_K_M (0.40 GB)
#   official Qwen2.5-1.5B-Instruct squeezed to Q3_K_M (0.82 GB)
#   our 3B cut squeezed to Q3_K_M (0.94 GB)
#   our edge model at Q8_0
# plus GPU speed for the new files.
#
# Note from our run: the "ours44-kd Q3_K_M" accuracy eval was stopped by hand. At 3 bits the
# model failed to finish 312 of 700 answers, which already showed Q3 is too aggressive for it.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ST=$R/plan1_status.log
trap 'step "FAILED line $LINENO (see the last log)"; docker rm -f lcppP lcppQ lcppS >/dev/null 2>&1 || true' ERR
T05=$M/qwen2.5-0.5b-instruct; T15=$M/qwen2.5-1.5b-instruct; TO=$M/kdbig_w4864; TK=$M/kd15_w3840
Q=$LLAMA_CPP/build/bin/llama-quantize

step "Q0 GGUF files"
[ -f $G/qwen0.5b-f16.gguf ] || hf $LLAMA_CPP/convert_hf_to_gguf.py $T05 --outtype f16 --outfile $G/qwen0.5b-f16.gguf > $R/gguf_qwen0.5b.log 2>&1
[ -f $G/qwen0.5b-Q4_K_M.gguf ] || $Q $G/qwen0.5b-f16.gguf $G/qwen0.5b-Q4_K_M.gguf Q4_K_M >> $R/gguf_qwen0.5b.log 2>&1
[ -f $G/qwen1.5b-Q3_K_M.gguf ] || $Q $G/qwen1.5b-f16.gguf $G/qwen1.5b-Q3_K_M.gguf Q3_K_M > $R/gguf_q3_1.5b.log 2>&1
[ -f $G/ours44-kd-Q3_K_M.gguf ] || $Q $G/ours44-kd-f16.gguf $G/ours44-kd-Q3_K_M.gguf Q3_K_M > $R/gguf_q3_ours.log 2>&1
(cd $G && sha256sum qwen0.5b-*.gguf qwen1.5b-Q3_K_M.gguf ours44-kd-Q3_K_M.gguf) | tee $R/gguf_sha256_plan1.txt >> $ST

step "Q1 official 0.5B at full precision (vLLM)"
ev $T05 V_rif_0p5b eval_set_rif700.jsonl

step "Q2 llama.cpp accuracy, two servers in parallel"
( serve lcppP 8084 qwen0.5b-Q4_K_M.gguf 32 327680 && evl qwen0.5b-Q4_K_M.gguf L_rif_0p5b_q4 eval_set_rif700.jsonl $T05 8084
  serve lcppP 8084 ours44-kd-Q3_K_M.gguf 32 327680 && evl ours44-kd-Q3_K_M.gguf L_rif_ours_q3 eval_set_rif700.jsonl $TO 8084 ) & PA=$!
( serve lcppQ 8085 qwen1.5b-Q3_K_M.gguf 32 327680 && evl qwen1.5b-Q3_K_M.gguf L_rif_1p5b_q3 eval_set_rif700.jsonl $T15 8085
  serve lcppQ 8085 ours15-kd-Q8_0.gguf 32 327680 && evl ours15-kd-Q8_0.gguf L_rif_kd15_q8 eval_set_rif700.jsonl $TK 8085 ) & PB=$!
wait $PA || true; wait $PB || true
docker rm -f lcppP lcppQ > /dev/null 2>&1 || true

step "Q3 GPU speed (port 8087)"
speed qwen0.5b-Q4_K_M $T05 8087
speed qwen1.5b-Q3_K_M $T15 8087
speed ours44-kd-Q3_K_M $TO 8087
step "EDGE COMPARISONS DONE"
