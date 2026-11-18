#!/usr/bin/env bash
# usage: k1b32_run.sh <tag> <users> <tree> [extra bench args]
# Appends one JSON line (+ the component's stderr diagnostic) to k1_block32_raw.jsonl. Goes through bench/run.
cd /home/blythboy/serving || exit 1
tag=$1; users=$2; tree=$3; shift 3
err=$(mktemp)
out=$(bench/run marlin_experts_midbatch --users "$users" --tree "$tree" --json "$@" 2>"$err" | tail -1)
[ -z "$out" ] && out=null
diag=$(grep -h "marlin_experts_midbatch:" "$err" | tail -1 | tr '"' "'")
tailerr=$(grep -v "marlin_experts_midbatch:" "$err" | tail -3 | tr '\n"' ' _' | tail -c 400)
rm -f "$err"
echo "{\"tag\":\"$tag\",\"ts\":\"$(date -u +%H:%M:%S)\",\"tree\":\"$tree\",\"users\":$users,\"r\":$out,\"diag\":\"$diag\",\"err\":\"$tailerr\"}" >> bench/notes/k1_block32_raw.jsonl
