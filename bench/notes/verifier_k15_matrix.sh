#!/usr/bin/env bash
# Resumable: finished tags are skipped. Rerun after a reboot:  nohup bench/notes/verifier_k15_matrix.sh &
R=/home/blythboy/serving/bench/notes/verifier_k15_run.sh
LOG=/home/blythboy/serving/bench/notes/verifier_k15_matrix.log
MARLIN="marlin_experts moe_routed_experts marlin_moe_routed marlin_experts_midbatch marlin_experts_bigbatch marlin_experts_prefill"
CANON="marlin_experts_bigbatch_canon marlin_experts_prefill_canon marlin_moe_routed_canon moe_routed_experts_canon"
NONMARLIN="attn_decode_metadata attn_decode_metadata_short attn_decode_metadata_long attn_decode_metadata_reuse verify_input_load attn_qk_kv_store attn_qk_kv_store_exhaustive"
targs() { if [ "$1" = marlin_experts_prefill ]; then echo "--repeats 60 --warmup 5"; fi; }
timed_round() { # $1 = round
  r=$1
  for c in $MARLIN; do for u in 1 4 16 32; do
    if [ $((r % 2)) -eq 1 ]; then a=integration; b=k15; else a=k15; b=integration; fi
    $R t${r}_${c}_${a}_u$u $c $u wt/$a --check --compare $(targs $c)
    $R t${r}_${c}_${b}_u$u $c $u wt/$b --check --compare $(targs $c)
  done; done
}
notime_round() { # $1 = round, $2.. = trees
  r=$1; shift
  for c in $MARLIN; do for u in 1 4 16 32; do for t in "$@"; do
    $R n${r}_${c}_${t}_u$u $c $u wt/$t --check --compare --no-time
  done; done; done
}
canon_round() { r=$1; shift
  for c in $CANON; do for u in 1 4 16 32; do for t in "$@"; do
    $R c${r}_${c}_${t}_u$u $c $u wt/$t --check --compare --no-time
  done; done; done
}
fp64_round() { r=$1; shift
  for c in marlin_experts_fp64 marlin_experts_midbatch_fp64; do for u in 1 4 16 32; do for t in "$@"; do
    $R f${r}_${c}_${t}_u$u $c $u wt/$t --no-time
  done; done; done
}
# Phase 1: gate a/b, first hashes on all 4 trees, timing round 1
timed_round 1;  echo "P1 timed1 $(date -u +%T)" >> $LOG
notime_round 1 stock k15-nok1; echo "P1 notime1 $(date -u +%T)" >> $LOG
canon_round 1 stock integration k15 k15-nok1; echo "P1 canon1 $(date -u +%T)" >> $LOG
for c in $NONMARLIN; do for u in 1 4 16 32; do $R x1_${c}_k15_u$u $c $u wt/k15 --check --no-time; done; done; echo "P1 nonmarlin $(date -u +%T)" >> $LOG
# Phase 2: fp64 reference
fp64_round 1 stock k15 integration k15-nok1; echo "P2 fp64 $(date -u +%T)" >> $LOG
for c in marlin_experts_sweep_fp64 marlin_experts_midbatch_sweep_fp64; do for u in 1 4 16 32; do
  $R s1_${c}_stock_u$u $c $u wt/stock --no-time
done; done; echo "P2 sweep $(date -u +%T)" >> $LOG
# Phase 3: more timing rounds and reproducibility samples
timed_round 2; timed_round 3; echo "P3 timed23 $(date -u +%T)" >> $LOG
for r in 2 3 4 5; do notime_round $r stock; done
for r in 2 3; do notime_round $r k15-nok1 integration k15; done; echo "P3 notime $(date -u +%T)" >> $LOG
for r in 2 3; do canon_round $r stock integration k15 k15-nok1; done; echo "P3 canon $(date -u +%T)" >> $LOG
fp64_round 2 stock k15; fp64_round 3 stock k15; echo "P3 fp64 $(date -u +%T)" >> $LOG
echo MATRIX_DONE >> $LOG
