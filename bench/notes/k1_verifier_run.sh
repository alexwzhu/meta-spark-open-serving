#!/usr/bin/env bash
# usage: k1_verifier_run.sh <tag> <component> <users> <tree> [extra bench args]
# Appends one JSON line to k1_verifier_raw.jsonl. Goes through bench/run (GPU lock inside).
cd /home/blythboy/serving || exit 1
tag=$1; comp=$2; users=$3; tree=$4; shift 4
out=$(bench/run "$comp" --users "$users" --tree "$tree" --check --json "$@" 2>/tmp/k1v_err.$$ | tail -1)
rc=$?
if [ -z "$out" ]; then out="{\"component\":\"$comp\",\"users\":$users,\"tree\":\"$tree\",\"error\":\"$(tr '\n"' ' _' </tmp/k1v_err.$$ | tail -c 600)\"}"; fi
rm -f /tmp/k1v_err.$$
echo "{\"tag\":\"$tag\",\"ts\":\"$(date -u +%H:%M:%S)\",\"r\":$out}" >> bench/notes/k1_verifier_raw.jsonl
