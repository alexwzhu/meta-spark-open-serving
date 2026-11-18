#!/usr/bin/env bash
# Run-to-run reproducibility of the routed component: bench/notes/k15_repro.sh  (appends kind=repro to the raw jsonl)
cd ~/serving
for rep in 1 2 3; do for tree in wt/k15 wt/stock; do for u in 16 32; do
  out=$(bench/run marlin_moe_routed --users $u --tree $tree --check --compare --no-time --json 2>/dev/null | tail -1)
  echo "{\"kind\": \"repro\", \"component\": \"marlin_moe_routed\", \"tree\": \"$tree\", \"users\": $u, \"rep\": $rep, \"result\": $out}" >> bench/notes/k15_precision_raw.jsonl
  echo "$tree u$u rep$rep $(echo "$out" | python3 -c 'import json,sys; r=json.loads(sys.stdin.read()); print(r["sha256_eager"], r["sha256_graph"], r["eager_equals_graph"], r["bit_exact_eager"], r["bit_exact_graph"])')"
done; done; done
