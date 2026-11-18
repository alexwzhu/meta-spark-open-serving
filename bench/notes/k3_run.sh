#!/usr/bin/env bash
# usage: k3_run.sh <component> <tree> <users> [extra bench args]; appends one JSON line (or FAIL) to k3_raw.jsonl
cd /home/blythboy/serving
comp=$1; tree=$2; users=$3; shift 3
out=$(bench/run "$comp" --users "$users" --tree "$tree" --json "$@" 2>bench/notes/k3_last_stderr.txt)
rc=$?
grep -h fp8_probe bench/notes/k3_last_stderr.txt >> bench/notes/k3_probe.log
echo "{\"rc\": $rc, \"args\": \"$*\", \"result\": ${out:-null}}" >> bench/notes/k3_raw.jsonl
echo "rc=$rc $out" | cut -c1-600
