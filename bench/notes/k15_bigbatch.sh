#!/usr/bin/env bash
# marlin_experts_bigbatch (176/208/224/240 tokens): goldens from wt/stock, then hashes and timing. Resumable.
cd /home/blythboy/serving || exit 1
raw=bench/notes/k15_worker_raw.jsonl
c=marlin_experts_bigbatch
one() { if grep -q "\"tag\":\"$1\".*\"component\": \"$2\", \"users\": $3, \"tree\": \"$4\"" $raw 2>/dev/null; then return; fi; bench/notes/k15_run.sh "$@"; }
for u in 1 4 16 32; do
  [ -f bench/golden/${c}_u$u.bin ] || bench/run $c --users $u --tree wt/stock --save-golden --no-time --json >> bench/notes/k15_bigbatch_golden.log 2>&1
done
for u in 1 4 16 32; do
  one b1 $c $u wt/stock; one b1 $c $u wt/k15; one b1 $c $u wt/k15-nok1; one b1 $c $u wt/integration
done
for round in 2 3; do for u in 1 4 16 32; do
  one b$round $c $u wt/integration; one b$round $c $u wt/k15
  if [ $round = 2 ]; then one b2 $c $u wt/k15-nok1 --no-time; one b2 $c $u wt/stock --no-time; fi
done; done
echo BIGBATCH_DONE
