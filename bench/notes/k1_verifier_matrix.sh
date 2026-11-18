#!/usr/bin/env bash
# Resumable: skips runs whose (tag, component, users, tree) already has a line in the raw file.
# v2 (05:38 UTC): stock only in round 1 (queue is ~2.5 min/run with 3 other agents + ncu profiler).
cd /home/blythboy/serving || exit 1
raw=bench/notes/k1_verifier_raw.jsonl
while pgrep -f k1_verifier_run.sh >/dev/null; do sleep 2; done  # let an in-flight run of an older driver finish
one() { # tag comp users tree [extra]
  if grep -q "\"tag\":\"$1\".*\"component\": \"$2\", \"users\": $3, \"tree\": \"$4\"" $raw 2>/dev/null; then return; fi
  bench/notes/k1_verifier_run.sh "$@"
}
for round in 1 2 3 4; do
  for comp in marlin_experts marlin_moe_routed moe_routed_experts; do
    for u in 1 4 16 32; do
      one "r$round" $comp $u wt/integration
      one "r$round" $comp $u wt/k1
      if [ $round -le 1 ]; then one "r$round" $comp $u wt/stock; fi
    done
  done
  if [ $round -le 2 ]; then
    for u in 1 4 16 32; do
      one "r$round" marlin_experts_prefill $u wt/integration --repeats 60 --warmup 5
      one "r$round" marlin_experts_prefill $u wt/k1 --repeats 60 --warmup 5
      if [ $round -le 1 ]; then one "r$round" marlin_experts_prefill $u wt/stock --repeats 60 --warmup 5; fi
    done
  fi
done
echo MATRIX_DONE
