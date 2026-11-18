#!/usr/bin/env python3
"""Summarize k1_block32_raw.jsonl: bit checks per tree/load and integration-vs-k1 timing."""
import collections, json, statistics
TOK = {1: 64, 4: 80, 16: 96, 32: 112}
checks = collections.defaultdict(lambda: [0, 0, set(), set()])
times = collections.defaultdict(lambda: {"graph": [], "eager": []})
for line in open("/home/blythboy/serving/bench/notes/k1_block32_raw.jsonl"):
    if not line.startswith("{"):
        continue
    d = json.loads(line)
    r = d["r"] or {}
    tag = d["tag"]
    if tag.startswith("negative"):
        print("NEGATIVE", d["tree"], d["users"], r.get("bit_exact_eager"), r.get("bit_exact_graph"), r.get("sha256_eager"))
        continue
    key = (d["tree"], d["users"])
    if not r:
        checks[key][1] += 1
        continue
    checks[key][2].add((r.get("sha256_eager"), r.get("sha256_graph")))
    checks[key][3].add(d["diag"].split("gemm_calls=")[-1])
    if "bit_exact_eager" in r:
        checks[key][0 if (r["bit_exact_eager"] and r["bit_exact_graph"]) else 1] += 1
    if "graph" in r and tag.startswith("round"):
        times[key]["graph"].append(r["graph"]["median_us"])
        times[key]["eager"].append(r["eager"]["median_us"])
print("bit checks: tree users tokens pass fail shas(eager,graph) gemm-diag")
for key in sorted(checks):
    c = checks[key]
    print(" ", key[0], key[1], TOK[key[1]], c[0], c[1], sorted(c[2]), sorted(c[3]))
rng = lambda v: (max(v) - min(v)) / statistics.median(v) * 100
for kind in ("graph", "eager"):
    for u in (1, 4, 16, 32):
        b, n = times.get(("wt/integration", u)), times.get(("wt/k1", u))
        if not b or not n:
            continue
        bm, nm = statistics.median(b[kind]), statistics.median(n[kind])
        print(f"  {kind} u{u}/{TOK[u]}tok: {bm:.2f} -> {nm:.2f} us  {100*(bm/nm-1):+.2f}%  runs {b[kind]} / {n[kind]}  range {rng(b[kind]):.2f}% / {rng(n[kind]):.2f}%")
