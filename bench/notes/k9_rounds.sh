#!/usr/bin/env bash
# K9 worker: interleaved baseline/patched rounds; resumable (skips finished runs).
# usage: k9_rounds.sh <rounds>   -> appends JSON lines to bench/notes/k9_raw.jsonl
cd /home/blythboy/serving
out=bench/notes/k9_raw.jsonl
touch $out
for r in $(seq 1 ${1:-3}); do
  for c in attn_decode_metadata attn_decode_metadata_short attn_decode_metadata_long attn_decode_metadata_reuse; do
    for u in 1 4 16 32; do
      for t in integration k9; do
        key="\"round\": $r, \"comp\": \"$c\", \"users\": $u, \"tree\": \"$t\""
        grep -qF "$key" $out && continue
        res=$(bench/run $c --users $u --tree wt/$t --check --json 2>bench/notes/k9_last_stderr.txt | tail -1)
        rc=$?
        echo "{$key, \"head\": \"$(git -C wt/$t rev-parse --short HEAD)\", \"rc\": $rc, \"res\": ${res:-null}}" >> $out
      done
    done
  done
done
echo DONE
