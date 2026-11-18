#!/usr/bin/env bash
# Resumable K7 verifier runs. Appends raw JSON lines to k7_verifier.md.
cd /home/blythboy/serving || exit 1
NOTES=bench/notes/k7_verifier.md
one() { # round component users tree
  local label="RAW $1 $2 u$3 $4 "
  grep -qF "$label" "$NOTES" && return 0
  local out rc
  out=$(bench/run "$2" --users "$3" --tree "wt/$4" --check --json 2>&1); rc=$?
  out=$(printf '%s' "$out" | tail -n 3 | tr '\n' ' ')
  echo "${label}rc=$rc $out" >> "$NOTES"
}
for c in moe_routed_experts marlin_moe_routed; do for u in 1 4 16 32; do one 0 $c $u stock; done; done
for r in 1 2 3 4 5; do
  for c in moe_routed_experts marlin_moe_routed; do for u in 1 4 16 32; do
    if (( r % 2 )); then one $r $c $u integration; one $r $c $u k7; else one $r $c $u k7; one $r $c $u integration; fi
  done; done
done
echo "DONE $(date -u +%FT%TZ)" >> "$NOTES"
