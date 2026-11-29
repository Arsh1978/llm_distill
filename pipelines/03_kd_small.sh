#!/bin/bash
# Logit distillation v1 (5.6M tokens) of the LoRA recovered 44% model from the original 3B.
# Kept for completeness: it raised logic and math but hurt instruction following, which is
# why the large 187M token run (04_kd_big.sh) was built. Needs 01_prune_and_lora.sh first.
#
#   K1  teacher answers for 23,423 prompts (GSM8K train, ARC train, generated logic puzzles,
#       Alpaca, short exact-output tasks); correct and finished answers kept
#   K2  --selftest: packing, chunked loss and precision checks must all PASS before training
#   K3  20-step smoke test without saving
#   K4  full run (1 epoch, 87 steps), then evals of the halfway checkpoint and the final model
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ST=$R/kd_status.log
trap 'step "FAILED line $LINENO (see the last log)"' ERR

step "K1 teacher answers for KD (vLLM)"
[ -f $D/distill_kd.jsonl ] || vl make_distill_data.py --vllm --gsm8k 7473 --arc 3370 --logic 2000 \
  --alpaca 10000 --short-if 1500 --out $D/distill_kd.jsonl > $R/kd_data_gen.log 2>&1
step "K2 selftest"
hf recover_kd.py $M/rec_w4864 $M/kd_w4864 --tag w4864 --selftest > $R/kd_selftest.log 2>&1 || true
grep -E "PASS|FAIL|SELFTEST" $R/kd_selftest.log | tee -a $ST
grep -q "SELFTEST PASSED" $R/kd_selftest.log || { step "selftest did not pass: stopping"; exit 1; }
step "K3 smoke test (20 steps, nothing saved)"
hf recover_kd.py $M/rec_w4864 $M/kd_w4864 --tag w4864 --max-steps 20 --no-save > $R/kd_smoke.log 2>&1
step "K4 full KD run (T=1, 1 epoch)"
[ -f $M/kd_w4864/config.json ] || hf recover_kd.py $M/rec_w4864 $M/kd_w4864 --tag w4864 > $R/kd_w4864.log 2>&1
ev $M/kd_w4864_half K700_w4864_half eval_set_700.jsonl
ev $M/kd_w4864 K700_w4864 eval_set_700.jsonl
ev $M/kd_w4864 K50_w4864 eval_set.jsonl
step "KD SMALL DONE"
