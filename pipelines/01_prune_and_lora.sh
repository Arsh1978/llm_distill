#!/bin/bash
# Stages A, B and C for the 3B at three pruning levels (the "run 2" pipeline on the L40S).
#
#   1. Stage A: evaluate the original Qwen2.5-3B-Instruct (700 and 50 questions).
#   2. Self calibration data: the 3B answers GSM8K train and ARC train prompts; only correct
#      answers are kept (data/self_calib.jsonl). Pruning importance is measured on these.
#   3. Stage B: prune every MLP from 11,008 to 8,192 / 6,144 / 4,864 neurons (Minitron
#      activation importance + least squares down_proj compensation), then evaluate.
#   4. Teacher data for LoRA: the 3B's own answers to 5,497 prompts (data/distill.jsonl).
#   5. Stage C: LoRA self distillation of each pruned model on that data, merge, evaluate.
#
# Every step is skipped when its output already exists, so the script can simply be rerun
# after an interruption. Takes about 1 hour 20 minutes on one L40S.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ST=$R/pipeline_status.log
trap 'step "FAILED line $LINENO (see the last log)"' ERR

step "1 Stage A: original 3B"
ev $M/qwen2.5-3b-instruct A700_original eval_set_700.jsonl
ev $M/qwen2.5-3b-instruct A50_original eval_set.jsonl

step "2 self calibration data"
[ -f $D/self_calib.jsonl ] || hf make_self_calibration.py --batch-size 64 > $R/self_calib_gen.log 2>&1

for W in 8192 6144 4864; do
  step "3 prune MLP to width $W, then Stage B evals"
  [ -f $M/exp_width_minitron${W}_ls_self/config.json ] || hf run_pruning_experiment.py width_minitron${W}_ls_self > $R/prune_w$W.log 2>&1
  ev $M/exp_width_minitron${W}_ls_self B700_w$W eval_set_700.jsonl
  ev $M/exp_width_minitron${W}_ls_self B50_w$W eval_set.jsonl
done

step "4 teacher answers for LoRA recovery (vLLM)"
[ -f $D/distill.jsonl ] || vl make_distill_data.py --vllm > $R/distill_gen.log 2>&1

for W in 8192 6144 4864; do
  step "5 LoRA recovery at width $W, then Stage C evals"
  [ -f $M/rec_w$W/config.json ] || hf recover_lora.py $M/exp_width_minitron${W}_ls_self $M/rec_w$W --tag w$W > $R/recover_w$W.log 2>&1
  ev $M/rec_w$W C700_w$W eval_set_700.jsonl
  ev $M/rec_w$W C50_w$W eval_set.jsonl
done
step "PRUNE AND LORA DONE"
