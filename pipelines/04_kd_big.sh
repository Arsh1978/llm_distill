#!/bin/bash
# The main recovery run: full-parameter logit distillation of the LoRA recovered 44% model
# (models/rec_w4864, made by 01_prune_and_lora.sh) from the original 3B on a 187M-token corpus.
# The result, models/kdbig_w4864, is our final 1.73B model ("ours44-kd").
#
#   B1  small test corpus (1% scale) for the self-test
#   B2  --selftest: encoder, flex_attention vs sdpa, loss and gradient equality, resume
#       exactness. If flex_attention fails a test, the run falls back to sdpa at half scale.
#   B3  full corpus with build_kd_mix.py (about 4 minutes, 343,739 examples, 187.2M tokens)
#   B4  20-step smoke test on the full corpus
#   K   training in 4 segments (25/50/75/100% of 2,877 steps) with a resumable state save and
#       a 700-question eval after each segment. About 9.5 hours of training on one L40S.
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ST=$R/kdbig_status.log
trap 'step "FAILED line $LINENO (see the last log)"' ERR

step "B1 small test corpus (scale 0.01)"
[ -f $D/kd_mix_test.off.npy ] || hf build_kd_mix.py --scale 0.01 --out $D/kd_mix_test > $R/kdbig_build_test.log 2>&1
step "B2 selftest (flex_attention)"
if hf recover_kd_big.py $M/rec_w4864 $M/kdbig_w4864 --tag w4864 --data $D/kd_mix_test --selftest > $R/kdbig_selftest.log 2>&1; then
  ATTN=flex_attention; SCALE=1.0
else
  ATTN=sdpa; SCALE=0.5
fi
grep -E "PASS|FAIL|SELFTEST" $R/kdbig_selftest.log | tee -a $ST
step "B3 full corpus (scale $SCALE, attention $ATTN)"
[ -f $D/kd_mix.off.npy ] || hf build_kd_mix.py --scale $SCALE --out $D/kd_mix > $R/kdbig_build.log 2>&1
step "B4 smoke test: 20 steps on the full corpus"
hf recover_kd_big.py $M/rec_w4864 $M/kdbig_smoke --tag smoke --data $D/kd_mix --attn $ATTN --stop-at-step 20 > $R/kdbig_smoke.log 2>&1
rm -rf $M/kdbig_smoke_state $M/kdbig_smoke_step20

OUT=$M/kdbig_w4864
TOTAL=$(grep -oP '[0-9]+(?= steps)' $R/kdbig_smoke.log | head -1)
step "K start: $TOTAL steps"
for f in 1 2 3 4; do
  S=$((TOTAL * f / 4)); [ $f = 4 ] && S=$TOTAL
  CK=${OUT}_step$S; [ $f = 4 ] && CK=$OUT
  if [ ! -f $CK/config.json ]; then
    RES=""; [ -d ${OUT}_state ] && RES="--resume"
    step "K segment $f: train to step $S $RES"
    hf recover_kd_big.py $M/rec_w4864 $OUT --tag w4864 --data $D/kd_mix --attn $ATTN --stop-at-step $S $RES >> $R/kdbig_w4864.log 2>&1
    grep -E "^step $S held-out" $R/kdbig_w4864.log | tail -1 | tee -a $ST
  fi
  ev $CK KB700_w4864_s$S eval_set_700.jsonl
done
ev $OUT KB50_w4864 eval_set.jsonl
step "KD BIG DONE"
