#!/usr/bin/env python3
"""Summarize bench/notes/k3_raw.jsonl: bit checks per tree/component, and timing medians of run medians."""
import collections
import json
import statistics
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/home/blythboy/serving/bench/notes/k3_raw.jsonl"
checks = collections.defaultdict(lambda: [0, 0])
times = collections.defaultdict(lambda: {"graph": [], "eager": []})
skip_next = False
for line in open(path):
    line = line.strip()
    if line.startswith("negative-test"):
        skip_next = True
        continue
    if not line.startswith("{"):
        continue
    record = json.loads(line)
    if skip_next:
        skip_next = False
        continue
    result = record["result"] or {}
    key = (result.get("component"), result.get("tree"), result.get("users"))
    if "bit_exact_eager" in result:
        ok = result["bit_exact_eager"] and result["bit_exact_graph"] and record["rc"] == 0
        checks[key][0 if ok else 1] += 1
    if "graph" in result:
        times[key]["graph"].append(result["graph"]["median_us"])
        times[key]["eager"].append(result["eager"]["median_us"])
print("bit checks (pass/fail):")
for key in sorted(checks, key=str):
    print(" ", key, checks[key])
print("timing, median of run medians (us per call = 2 layers):")
for comp in sorted({k[0] for k in times}, key=str):
    for users in (1, 4, 16, 32):
        base = times.get((comp, "wt/integration", users))
        new = times.get((comp, "wt/k3", users))
        if not base or not new:
            continue
        for kind in ("graph", "eager"):
            b, n = statistics.median(base[kind]), statistics.median(new[kind])
            rng = lambda v: (max(v) - min(v)) / statistics.median(v) * 100
            print(
                f"  {comp} u{users} {kind}: {b:.2f} -> {n:.2f} us  speedup {100 * (b / n - 1):+.1f}%"
                f"  saving/layer {(b - n) / 2:.2f} us  runs {base[kind]} / {new[kind]}"
                f"  range {rng(base[kind]):.2f}% / {rng(new[kind]):.2f}%"
            )
