#!/usr/bin/env bash
cd /home/blythboy/serving
for u in 4 16 32; do bench/notes/k1b32_run.sh golden $u wt/stock --save-golden --no-time; done
for r in 1 2 3 4; do for u in 1 4 16 32; do
  if [ $r = 1 ]; then bench/notes/k1b32_run.sh stock-check $u wt/stock --check; else bench/notes/k1b32_run.sh stock-check $u wt/stock --check --no-time; fi
done; done
echo done-stock >> bench/notes/k1_block32_raw.jsonl
