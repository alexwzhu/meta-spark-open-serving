#!/usr/bin/env bash
# Canonical-row-order components (bytes only): goldens from wt/stock, then hashes on every tree. Resumable.
cd /home/blythboy/serving || exit 1
raw=bench/notes/k15_worker_raw.jsonl
one() { if grep -q "\"tag\":\"$1\".*\"component\": \"$2\", \"users\": $3, \"tree\": \"$4\"" $raw 2>/dev/null; then return; fi; bench/notes/k15_run.sh "$@"; }
for c in marlin_experts_bigbatch_canon marlin_experts_prefill_canon; do for u in 1 4 16 32; do
  [ -f bench/golden/${c}_u$u.bin ] || bench/run $c --users $u --tree wt/stock --save-golden --no-time --json >> bench/notes/k15_canon_golden.log 2>&1
done; done
for rep in c1 c2 c3; do for c in marlin_experts_bigbatch_canon marlin_experts_prefill_canon; do for u in 1 4 16 32; do
  one $rep $c $u wt/k15 --no-time; one $rep $c $u wt/k15-nok1 --no-time
  if [ $rep != c3 ]; then one $rep $c $u wt/stock --no-time; one $rep $c $u wt/integration --no-time; fi
done; done; done
echo CANON_DONE
