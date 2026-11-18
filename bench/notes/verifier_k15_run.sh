#!/usr/bin/env bash
# usage: verifier_k15_run.sh <tag> <component> <users> <tree> [extra bench args]
# Appends one JSON line to verifier_k15_raw.jsonl; stderr to verifier_k15_stderr.log.
# Resumable: a tag already present is skipped. GPU lock is inside bench/run.
cd /home/blythboy/serving || exit 1
tag=$1; comp=$2; users=$3; tree=$4; shift 4
raw=bench/notes/verifier_k15_raw.jsonl
grep -q "\"tag\":\"$tag\"" $raw 2>/dev/null && exit 0
err=$(mktemp)
t0=$(date +%s)
out=$(bench/run "$comp" --users "$users" --tree "$tree" --json "$@" 2>$err | tail -1)
rc=${PIPESTATUS[0]}
case "$out" in \{*) ;; *) out="{\"component\":\"$comp\",\"users\":$users,\"tree\":\"$tree\",\"error\":\"$(tr '\n"\\' ' __' <$err | tail -c 600)\"}";; esac
{ echo "== $tag $(date -u +%H:%M:%S)"; cat $err; } >> bench/notes/verifier_k15_stderr.log
rm -f $err
echo "{\"tag\":\"$tag\",\"ts\":\"$(date -u +%H:%M:%S)\",\"secs\":$(( $(date +%s) - t0 )),\"args\":\"$*\",\"r\":$out}" >> $raw
