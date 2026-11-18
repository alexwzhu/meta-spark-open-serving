#!/usr/bin/env bash
# Resumable: skips runs whose (tag, component, users, tree) already has a line in the raw file.
# After a reboot: nohup bench/notes/k15_matrix.sh > bench/notes/k15_matrix.log 2>&1 &
cd /home/blythboy/serving || exit 1
raw=bench/notes/k15_worker_raw.jsonl
one() { # tag comp users tree [extra]
  if grep -q "\"tag\":\"$1\".*\"component\": \"$2\", \"users\": $3, \"tree\": \"$4\"" $raw 2>/dev/null; then return; fi
  bench/notes/k15_run.sh "$@"
}
MARLIN="marlin_experts marlin_experts_midbatch marlin_moe_routed moe_routed_experts marlin_experts_prefill"
OTHER="attn_decode_metadata attn_decode_metadata_short attn_decode_metadata_long attn_decode_metadata_reuse verify_input_load attn_qk_kv_store attn_qk_kv_store_exhaustive"
extra() { if [ "$1" = marlin_experts_prefill ]; then echo "--repeats 60 --warmup 5"; fi; }
# Round 1: all four trees (hash gates first).
for comp in $MARLIN; do for u in 1 4 16 32; do
  for tree in wt/k15 wt/k15-nok1 wt/integration wt/stock; do one r1 $comp $u $tree $(extra $comp); done
done; done
# Non-Marlin components, k15 only, bytes only.
for comp in $OTHER; do for u in 1 4 16 32; do one nm $comp $u wt/k15 --no-time; done; done
# Rounds 2, 3: integration vs k15 interleaved; second k15-nok1 hash sample in round 2.
for round in 2 3; do for comp in $MARLIN; do for u in 1 4 16 32; do
  one r$round $comp $u wt/integration $(extra $comp)
  one r$round $comp $u wt/k15 $(extra $comp)
  if [ $round = 2 ]; then one h2 $comp $u wt/k15-nok1 --no-time; fi
done; done; done
echo MATRIX_DONE
