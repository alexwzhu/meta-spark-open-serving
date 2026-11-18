#!/usr/bin/env bash
# Interleaved integration/k1 rounds, --check --json with timing. usage: k1b32_rounds.sh <first> <last>
cd /home/blythboy/serving
for r in $(seq "$1" "$2"); do
  for u in 1 4 16 32; do
    for t in wt/integration wt/k1; do
      bench/notes/k1b32_run.sh "round$r" $u $t --check
    done
  done
done
echo "done-rounds $1 $2" >> bench/notes/k1_block32_raw.jsonl
