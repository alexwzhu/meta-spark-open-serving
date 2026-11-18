#!/usr/bin/env bash
# Resumable: finished tags are skipped. Rerun after a reboot.
R=/home/blythboy/serving/bench/notes/verifier_k3_run.sh
for u in 1 4 16 32; do
  $R ex_r1_k3_u$u attn_qk_kv_store_exhaustive $u wt/k3
  $R st_r1_k3_u$u attn_qk_kv_store $u wt/k3
  $R st_r1_integration_u$u attn_qk_kv_store $u wt/integration
  $R st_r1_stock_u$u attn_qk_kv_store $u wt/stock
  $R ex_r1_stock_u$u attn_qk_kv_store_exhaustive $u wt/stock
  $R ex_r1_integration_u$u attn_qk_kv_store_exhaustive $u wt/integration
done
for r in 2 3 4 5; do
  for u in 1 4 16 32; do
    if [ $((r % 2)) -eq 0 ]; then a=integration; b=k3; else a=k3; b=integration; fi
    $R st_r${r}_${a}_u$u attn_qk_kv_store $u wt/$a
    $R st_r${r}_${b}_u$u attn_qk_kv_store $u wt/$b
  done
done
for u in 1 4 16 32; do
  $R ex_r2_integration_u$u attn_qk_kv_store_exhaustive $u wt/integration
  $R ex_r2_k3_u$u attn_qk_kv_store_exhaustive $u wt/k3
done
echo MATRIX_DONE >> /home/blythboy/serving/bench/notes/verifier_k3_matrix.log
