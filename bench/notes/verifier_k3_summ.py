#!/usr/bin/env python3
"""Summarise verifier_k3_raw.jsonl: bit checks per tree/component/load, and median-of-run-medians timing."""
import json, statistics as st, collections, os
rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(__file__), "verifier_k3_raw.jsonl"))]
bits = collections.defaultdict(list); tim = collections.defaultdict(lambda: {"graph": [], "eager": []})
for d in rows:
    r = d["r"]; tag = d["tag"]
    comp = "mut:" + tag if tag.startswith("mut") else r["component"]
    key = (comp, r["tree"], r["users"])
    if "error" in r: bits[key].append("ERR"); continue
    bits[key].append((r.get("bit_exact_eager"), r.get("bit_exact_graph"), r.get("eager_equals_graph")))
    if "graph" in r and not tag.startswith("mut"):
        tim[key]["graph"].append(r["graph"]["median_us"]); tim[key]["eager"].append(r["eager"]["median_us"])
print("== bit checks (eager, graph, eager==graph) per run")
for k in sorted(bits): print(k, len(bits[k]), "runs", "ALL PASS" if all(b == (True, True, True) for b in bits[k]) else bits[k])
print("== timing, us per call (2 layers); median of run medians [min..max] n")
for comp in ("attn_qk_kv_store", "attn_qk_kv_store_exhaustive"):
    for u in (1, 4, 16, 32):
        out = [comp, f"u{u}"]
        med = {}
        for tree in ("wt/stock", "wt/integration", "wt/k3"):
            t = tim.get((comp, tree, u))
            if not t or not t["graph"]: continue
            for m in ("graph", "eager"):
                v = t[m]; med[(tree, m)] = st.median(v)
                out.append(f"{tree[3:]} {m} {st.median(v):.2f} [{min(v):.2f}..{max(v):.2f}] n={len(v)}")
        if ("wt/integration", "graph") in med and ("wt/k3", "graph") in med:
            for m in ("graph", "eager"):
                a, b = med[("wt/integration", m)], med[("wt/k3", m)]
                out.append(f"{m}: saving {a-b:.2f} us/call = {(a-b)/2:.2f} us/layer, -{(a-b)/a*100:.1f}% time, speedup {a/b:.3f}x")
        print("\n  ".join(out))
