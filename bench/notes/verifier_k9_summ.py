#!/usr/bin/env python3
"""Summarise verifier_k9_raw.jsonl: bit checks and interleaved timing per component/load."""
import collections
import json
import os
import statistics

rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(__file__), "verifier_k9_raw.jsonl"))]
bad = [r for r in rows if r.get("failed") or r.get("rc") or not (r.get("bit_exact_eager") and r.get("bit_exact_graph") and r.get("eager_equals_graph"))]
counts = collections.Counter(r["tree"] for r in rows)
print("runs per tree:", dict(counts), "| failing/mismatching runs:", len(bad))
for r in bad:
    print("  BAD", {k: r.get(k) for k in ("round", "component", "users", "tree", "rc", "failed", "bit_exact_eager", "bit_exact_graph")})
hashes = collections.defaultdict(set)
for r in rows:
    if "sha256_eager" in r:
        hashes[(r["component"], r["users"])].update((r["sha256_eager"], r["sha256_graph"]))
print("distinct output hashes per (component, users) over all trees/runs: max", max(len(v) for v in hashes.values()))
groups = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if "graph" in r:
        groups[(r["component"], r["users"])][r["tree"]].append((r["graph"]["median_us"], r["eager"]["median_us"]))
for mode, idx in (("graph", 0), ("eager", 1)):
    print(f"\n{mode}: median of run medians [min-max] us, n runs")
    print("component | users | stock | integration | k9 | k9 vs integ us | speedup | outside range?")
    for (comp, users), trees in sorted(groups.items()):
        cells = {}
        for tree in ("wt/stock", "wt/integration", "wt/k9"):
            vals = [v[idx] for v in trees.get(tree, [])]
            cells[tree] = (statistics.median(vals), min(vals), max(vals), len(vals)) if vals else None
        base, new = cells["wt/integration"], cells["wt/k9"]
        text = " | ".join(f"{c[0]:.2f} [{c[1]:.2f}-{c[2]:.2f}] n{c[3]}" if c else "-" for c in cells.values())
        verdict = ""
        if base and new:
            diff = new[0] - base[0]
            if new[2] < base[1]:
                sep = "yes, faster"
            elif new[1] > base[2]:
                sep = "yes, SLOWER"
            else:
                sep = "no (ranges overlap)"
            verdict = f" | {diff:+.2f} | {base[0] / new[0]:.3f}x ({(base[0] / new[0] - 1) * 100:+.1f}%) | {sep}"
        print(f"{comp.replace('attn_decode_metadata', 'adm')} | {users} | {text}{verdict}")
