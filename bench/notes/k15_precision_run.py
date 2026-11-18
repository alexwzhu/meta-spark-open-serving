#!/usr/bin/env python3
"""Resumable K15 precision matrix. Run from ~/serving: nohup python3 bench/notes/k15_precision_run.py > bench/notes/k15_precision_run.log 2>&1 &
Appends one JSON line per run to bench/notes/k15_precision_raw.jsonl; reruns skip finished keys."""
import json, os, subprocess, sys

ROOT = os.path.expanduser("~/serving")
RAW = os.path.join(ROOT, "bench/notes/k15_precision_raw.jsonl")
LOADS = (1, 4, 16, 32)
jobs = []
for comp in ("marlin_experts_fp64", "marlin_experts_midbatch_fp64"):
    for tree in ("wt/stock", "wt/candidate", "wt/k15"):
        for u in LOADS:
            jobs.append(("fp64", comp, tree, u, ["--no-time", "--json"], 0))
for comp in ("marlin_experts", "marlin_experts_midbatch", "marlin_moe_routed", "moe_routed_experts", "marlin_experts_prefill"):
    for u in LOADS:
        jobs.append(("compare", comp, "wt/k15", u, ["--check", "--compare", "--no-time", "--json"], 0))
for comp in ("marlin_experts", "marlin_experts_midbatch"):
    for u in LOADS:
        jobs.append(("compare", comp, "wt/candidate", u, ["--check", "--compare", "--no-time", "--json"], 0))
for rep in (0, 1):
    for tree in ("wt/stock", "wt/k15"):
        for u in (1, 4, 16, 32):
            if rep == 0 and tree == "wt/k15":
                continue
            jobs.append(("compare", "marlin_experts_prefill", tree, u, ["--check", "--compare", "--no-time", "--json"], rep))

for comp in ("marlin_experts_sweep_fp64", "marlin_experts_midbatch_sweep_fp64"):
    for u in LOADS:
        jobs.append(("sweep", comp, "wt/stock", u, ["--no-time", "--json"], 0))
if len(sys.argv) > 1:
    jobs = [j for j in jobs if j[0] in sys.argv[1:]]

done = set()
if os.path.exists(RAW):
    for line in open(RAW):
        try:
            r = json.loads(line)
            done.add((r["kind"], r["component"], r["tree"], r["users"], r["rep"]))
        except Exception:
            pass
for kind, comp, tree, u, flags, rep in jobs:
    key = (kind, comp, tree, u, rep)
    if key in done:
        continue
    head = subprocess.run(["git", "-C", os.path.join(ROOT, tree), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    proc = subprocess.run(["bench/run", comp, "--users", str(u), "--tree", tree] + flags, cwd=ROOT, capture_output=True, text=True)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("{")]
    rec = {"kind": kind, "component": comp, "tree": tree, "users": u, "rep": rep, "head": head, "rc": proc.returncode,
           "stderr_tail": proc.stderr.strip().splitlines()[-2:], "result": json.loads(lines[-1]) if lines else None}
    with open(RAW, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(key, "rc", proc.returncode, flush=True)
    done.add(key)
