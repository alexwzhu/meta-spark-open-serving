#!/usr/bin/env bash
# Bit checks without timing: stock, integration, k3 on both components at every load.
cd /home/blythboy/serving
for t in "$@"; do
  for c in attn_qk_kv_store attn_qk_kv_store_exhaustive; do
    for u in 1 4 16 32; do
      bench/notes/k3_run.sh $c $t $u --check --no-time
    done
  done
done
