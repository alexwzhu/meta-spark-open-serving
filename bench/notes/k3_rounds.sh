#!/usr/bin/env bash
# Interleaved baseline/patched timing rounds. usage: k3_rounds.sh <first_round> <last_round>
cd /home/blythboy/serving
for r in $(seq "$1" "$2"); do
  for u in 1 4 16 32; do
    for t in wt/integration wt/k3; do
      echo "round $r" >> bench/notes/k3_raw.jsonl
      bench/notes/k3_run.sh attn_qk_kv_store $t $u --check
    done
  done
done
