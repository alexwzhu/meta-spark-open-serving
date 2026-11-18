#!/usr/bin/env bash
# K9: sweep the program budget constant in wt/k9 (temporary edit, restored at the end).
cd /home/blythboy/serving
f=wt/k9/python/sglang/kernels/ops/attention/metadata.py
out=bench/notes/k9_budget.jsonl
for b in "$@"; do
  sed -i "s/^_DECODE_METADATA_GRID_PROGRAMS = .*/_DECODE_METADATA_GRID_PROGRAMS = $b/" $f
  for c in attn_decode_metadata_long attn_decode_metadata attn_decode_metadata_short; do
    for u in 16 32; do
      res=$(bench/run $c --users $u --tree wt/k9 --check --json 2>/dev/null | tail -1)
      echo "{\"budget\": $b, \"comp\": \"$c\", \"users\": $u, \"res\": ${res:-null}}" >> $out
    done
  done
done
git -C wt/k9 checkout -- python/sglang/kernels/ops/attention/metadata.py
echo DONE
