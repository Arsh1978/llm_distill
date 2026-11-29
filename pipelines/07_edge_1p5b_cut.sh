#!/bin/bash
# The edge model (0.59 GB at Q4_K_M): prune the official Qwen2.5-1.5B-Instruct with the same
# method as the 3B, then logit distill it from the original 3B on a 115M-token random subset of
# the same corpus. Needs data/kd_mix from 04_kd_big.sh and the downloaded 1.5B and 3B.
#
#   P1  self calibration data from the 1.5B's own correct answers
#   P2  MLP 8,960 -> 3,840 neurons in all 28 layers (same 57% of MLP neurons removed as the
#       3B's 11,008 -> 4,864). --ls-fp64: the 1.5B has "massive" neurons whose float32 Gram
#       matrix loses positive definiteness, so the least squares solve runs in float64.
#   P3  Stage B eval of the pruned model
#   P4  self-test of the training code on this model (must print SELFTEST PASSED)
#   P5  20-step smoke test, which also reports the number of steps for the budget
#   K   training in 4 segments (no LoRA stage), 700-question eval after each segment
#   F   knowledge line (old 700 set), GGUF f16/Q8_0/Q4_K_M, llama.cpp Q4 eval, GPU speed
set -eo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
ST=$R/p15_status.log
trap 'step "FAILED line $LINENO (see the last log)"; docker rm -f lcppK >/dev/null 2>&1 || true' ERR
SRC=$M/qwen2.5-1.5b-instruct; CAL=$D/self_calib_1p5b.jsonl
CUT=$M/exp_width_minitron3840_ls_self_1p5b; OUT=$M/kd15_w3840; BUD=115000000

step "P1 self calibration from the 1.5B's own answers"
[ -f $CAL ] || hf make_self_calibration.py --model $SRC --batch-size 64 --out $CAL > $R/p15_self_calib.log 2>&1
step "P2 prune MLP 8960 -> 3840 (Minitron + float64 LS compensation)"
[ -f $CUT/config.json ] || hf run_pruning_experiment.py width_minitron3840_ls_self --src $SRC --self-calib $CAL --out-suffix _1p5b --ls-fp64 > $R/p15_prune.log 2>&1
step "P3 Stage B eval"
ev $CUT V_rif_1p5bcut_B eval_set_rif700.jsonl
step "P4 selftest"
hf recover_kd_big.py $CUT $OUT --tag w3840_1p5b --data $D/kd_mix_test --selftest > $R/p15_selftest.log 2>&1 || true
grep -E "PASS|FAIL|SELFTEST" $R/p15_selftest.log | tee -a $ST
grep -q "SELFTEST PASSED" $R/p15_selftest.log || { step "selftest did not pass: stopping"; exit 1; }
step "P5 smoke test: 20 steps with the 115M-token budget"
hf recover_kd_big.py $CUT $M/kd15_smoke --tag smoke_1p5b --data $D/kd_mix --token-budget $BUD --stop-at-step 20 > $R/p15_smoke.log 2>&1
rm -rf $M/kd15_smoke_state $M/kd15_smoke_step20

TOTAL=$(grep -oP '[0-9]+(?= steps)' $R/p15_smoke.log | head -1)
step "K start: $TOTAL steps, budget $BUD tokens"
for f in 1 2 3 4; do
  S=$((TOTAL * f / 4)); [ $f = 4 ] && S=$TOTAL
  CK=${OUT}_step$S; [ $f = 4 ] && CK=$OUT
  if [ ! -f $CK/config.json ]; then
    RES=""; [ -d ${OUT}_state ] && RES="--resume"
    step "K segment $f: train to step $S $RES"
    hf recover_kd_big.py $CUT $OUT --tag w3840_1p5b --data $D/kd_mix --token-budget $BUD --stop-at-step $S $RES >> $R/kd15_w3840.log 2>&1
  fi
  ev $CK V_rif_kd15_s$S eval_set_rif700.jsonl
done

step "F1 old 700 set (knowledge line)"
ev $OUT V700_kd15 eval_set_700.jsonl
step "F2 GGUF f16 -> Q8_0 / Q4_K_M"
N=ours15-kd
[ -f $G/$N-f16.gguf ] || hf $LLAMA_CPP/convert_hf_to_gguf.py $OUT --outtype f16 --outfile $G/$N-f16.gguf > $R/gguf_$N.log 2>&1
for q in Q8_0 Q4_K_M; do [ -f $G/$N-$q.gguf ] || $LLAMA_CPP/build/bin/llama-quantize $G/$N-f16.gguf $G/$N-$q.gguf $q >> $R/gguf_$N.log 2>&1; done
(cd $G && sha256sum $N-*.gguf) | tee $R/gguf_sha256_$N.txt >> $ST
step "F3 llama.cpp Q4_K_M eval"
serve lcppK 8083 $N-Q4_K_M.gguf 32 327680
evl $N-Q4_K_M.gguf L_rif_kd15_q4 eval_set_rif700.jsonl $OUT 8083
docker rm -f lcppK > /dev/null
step "F4 GPU speed"
for q in f16 Q8_0 Q4_K_M; do speed $N-$q $OUT 8083; done
step "EDGE 1.5B CUT DONE"
