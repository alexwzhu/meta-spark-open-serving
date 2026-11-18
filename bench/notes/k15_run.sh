#!/usr/bin/env bash
# usage: k15_run.sh <tag> <component> <users> <tree> [extra bench args]
# Appends one JSON line to k15_worker_raw.jsonl. Goes through bench/run (GPU lock inside).
cd /home/blythboy/serving || exit 1
tag=$1; comp=$2; users=$3; tree=$4; shift 4
err=bench/notes/k15_err.$$
t0=$(date +%s)
out=$(bench/run "$comp" --users "$users" --tree "$tree" --check --json "$@" 2>$err | tail -1)
t1=$(date +%s)
case "$out" in \{*) ;; *) out="{\"component\": \"$comp\", \"users\": $users, \"tree\": \"$tree\", \"error\": \"$(tr '\n"\\' ' __' <$err | tail -c 600)\"}";; esac
obs=$(grep -o 'marlin_experts[a-z_]*: users=.*' $err | tr '"\\' '__' | tail -1)
rm -f $err
echo "{\"tag\":\"$tag\",\"ts\":\"$(date -u +%H:%M:%S)\",\"wall_s\":$((t1-t0)),\"obs\":\"$obs\",\"r\":$out}" >> bench/notes/k15_worker_raw.jsonl
