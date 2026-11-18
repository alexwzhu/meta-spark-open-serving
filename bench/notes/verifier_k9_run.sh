#!/usr/bin/env bash
# K9 verifier matrix: resumable. Usage: verifier_k9_run.sh <rounds>
cd /home/blythboy/serving
OUT=bench/notes/verifier_k9_raw.jsonl
ERR=bench/notes/verifier_k9_stderr.log
touch $OUT
for r in $(seq 1 $1); do
  if (( r % 2 )); then trees="wt/stock wt/integration wt/k9"; else trees="wt/k9 wt/integration wt/stock"; fi
  for c in attn_decode_metadata attn_decode_metadata_short attn_decode_metadata_long attn_decode_metadata_reuse; do
    for u in 1 4 16 32; do
      for t in $trees; do
        key="\"round\": $r, \"component\": \"$c\", \"users\": $u, \"tree\": \"$t\""
        grep -qF "$key" $OUT && continue
        line=$(bench/run $c --users $u --tree $t --check --json 2>>$ERR); rc=$?
        if [ -n "$line" ] && [ "${line:0:1}" = "{" ]; then
          echo "{\"round\": $r, \"rc\": $rc, ${line:1}" >> $OUT
        else
          echo "{\"round\": $r, \"component\": \"$c\", \"users\": $u, \"tree\": \"$t\", \"rc\": $rc, \"failed\": true}" >> $OUT
        fi
      done
    done
  done
done
echo DONE >> bench/notes/verifier_k9_done.flag
