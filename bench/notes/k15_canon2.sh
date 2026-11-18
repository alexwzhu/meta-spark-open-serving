#!/usr/bin/env bash
# Canonical-row-order variants of the routed components (bytes only). Resumable. Goldens from wt/stock.
cd /home/blythboy/serving || exit 1
raw=bench/notes/k15_worker_raw.jsonl
one() { if grep -q "\"tag\":\"$1\".*\"component\": \"$2\", \"users\": $3, \"tree\": \"$4\"" $raw 2>/dev/null; then return; fi; bench/notes/k15_run.sh "$@"; }
for c in marlin_moe_routed_canon moe_routed_experts_canon; do for u in 1 4 16 32; do
  [ -f bench/golden/${c}_u$u.bin ] || bench/run $c --users $u --tree wt/stock --save-golden --no-time --json >> bench/notes/k15_canon_golden.log 2>&1
done; done
for rep in c1 c2 c3; do for c in marlin_moe_routed_canon moe_routed_experts_canon; do for u in 16 32 1 4; do
  one $rep $c $u wt/k15 --no-time; one $rep $c $u wt/k15-nok1 --no-time
  if [ $rep = c1 ]; then one $rep $c $u wt/stock --no-time; one $rep $c $u wt/integration --no-time; fi
done; done; done
echo CANON2_DONE
