#!/bin/bash
# Benchmark on the reasoning + instruction-following set (data/eval_set_rif700.jsonl) at every
# precision, plus GPU speed for every GGUF file. Needs 02 and 05 first.
#
# Accuracy: full precision in vLLM; Q8_0 and Q4_K_M in llama.cpp. For the 3B and the 1.5B at
# Q4_K_M, the 550 questions shared with eval_set_700 were already answered in 02/05 with the
# same file, image and settings, so only the 150 new questions (eval_set_rif_new150.jsonl) are
# run here; scripts/analyze_bench.py merges them. Our model at Q4 is rerun on all 700 as a check
# of that reuse.
# Speed: data/speed_prompts.json (10 short, 10 long prompts), one request at a time, 256
# generated tokens each, context 4096 (scripts/bench_speed.py), plus llama-bench pp512/tg128.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ST=$R/bench_status.log
trap 'step "FAILED line $LINENO (see the last log)"; docker rm -f lcppA lcppB lcppS >/dev/null 2>&1 || true' ERR
T3=$M/qwen2.5-3b-instruct; TO=$M/kdbig_w4864; T15=$M/qwen2.5-1.5b-instruct

step "B0 inputs"; md5sum $D/eval_set_rif700.jsonl $D/eval_set_rif_new150.jsonl $D/speed_prompts.json bench_speed.py | tee -a $ST

step "B1 GPU speed, one request at a time"
for spec in qwen3b-f16:$T3 qwen3b-Q8_0:$T3 qwen3b-Q4_K_M:$T3 ours44-kd-f16:$TO ours44-kd-Q8_0:$TO ours44-kd-Q4_K_M:$TO qwen1.5b-Q4_K_M:$T15; do
  n=${spec%%:*}
  speed $n ${spec#*:} 8082
  docker run --rm --gpus all -v "$ROOT/models/gguf:/models" $LLAMA_BENCH_IMG --bench -m /models/$n.gguf -ngl 99 \
    -p 512 -n 128 -r 5 -o json > $R/llamabench_gpu_$n.json 2> $R/llamabench_gpu_$n.log || step "llama-bench $n skipped"
done

step "B2 full precision (vLLM)"
ev $T3 V_rif_3b eval_set_rif700.jsonl
ev $TO V_rif_ours eval_set_rif700.jsonl
ev $T15 V_rif_1p5b eval_set_rif700.jsonl

step "B3 llama.cpp Q8_0 and Q4_K_M, two servers in parallel"
serve lcppA 8080 qwen3b-Q8_0.gguf 32 327680
serve lcppB 8081 ours44-kd-Q8_0.gguf 32 327680
( evl qwen3b-Q8_0.gguf L_rif_3b_q8 eval_set_rif700.jsonl $T3 8080
  serve lcppA 8080 qwen3b-Q4_K_M.gguf 32 327680
  evl qwen3b-Q4_K_M.gguf L_new_3b_q4 eval_set_rif_new150.jsonl $T3 8080
  serve lcppA 8080 qwen1.5b-Q4_K_M.gguf 32 327680
  evl qwen1.5b-Q4_K_M.gguf L_new_1p5b_q4 eval_set_rif_new150.jsonl $T15 8080 ) & PA=$!
( evl ours44-kd-Q8_0.gguf L_rif_ours_q8 eval_set_rif700.jsonl $TO 8081
  serve lcppB 8081 ours44-kd-Q4_K_M.gguf 32 327680
  evl ours44-kd-Q4_K_M.gguf L_rif_ours_q4 eval_set_rif700.jsonl $TO 8081 ) & PB=$!
wait $PA; wait $PB
docker rm -f lcppA lcppB > /dev/null
step "BENCH DONE (tables: python scripts/analyze_bench.py and python scripts/summarize_speed.py)"
