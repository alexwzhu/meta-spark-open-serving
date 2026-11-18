#!/usr/bin/env bash
# usage: verifier_k3_run.sh <tag> <component> <users> <tree> [extra bench args]
# Appends one JSON line to verifier_k3_raw.jsonl; stderr (fp8_probe) to verifier_k3_stderr.log. GPU lock is inside bench/run.
cd /home/blythboy/serving || exit 1
tag=$1; comp=$2; users=$3; tree=$4; shift 4
raw=bench/notes/verifier_k3_raw.jsonl
grep -q "\"tag\":\"$tag\"" $raw 2>/dev/null && exit 0
err=$(mktemp)
out=$(bench/run "$comp" --users "$users" --tree "$tree" --check --json "$@" 2>$err | tail -1)
if [ -z "$out" ]; then out="{\"component\":\"$comp\",\"users\":$users,\"tree\":\"$tree\",\"error\":\"$(tr '\n"' ' _' <$err | tail -c 600)\"}"; fi
{ echo "== $tag $(date -u +%H:%M:%S)"; cat $err; } >> bench/notes/verifier_k3_stderr.log
rm -f $err
echo "{\"tag\":\"$tag\",\"ts\":\"$(date -u +%H:%M:%S)\",\"r\":$out}" >> $raw
