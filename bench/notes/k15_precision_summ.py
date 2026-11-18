#!/usr/bin/env python3
"""Summarise bench/notes/k15_precision_raw.jsonl. python3 bench/notes/k15_precision_summ.py"""
import json, os, collections
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k15_precision_raw.jsonl")
recs = [json.loads(l) for l in open(RAW) if l.strip()]
TOK = {"marlin_experts_fp64": {1: 8, 4: 32, 16: 128, 32: 256}, "marlin_experts_midbatch_fp64": {1: 64, 4: 80, 16: 96, 32: 112}}
fp = {(r["component"], r["tree"], r["users"]): r for r in recs if r["kind"] == "fp64" and r["result"]}
shapes = sorted(((TOK[c][u], c, u) for c in TOK for u in TOK[c]))
trees = ("wt/stock", "wt/candidate", "wt/k15")

def g(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)

print("## reference independence (sha of refs must agree across trees)")
for tok, c, u in shapes:
    row = [(t, fp[(c, t, u)]["result"]["reference"]) for t in trees if (c, t, u) in fp]
    if not row:
        continue
    shas = {(r["sha_x0_tree_prenorm"], r["sha_ref_pipeline"], r["sha_ref_fp64"]) for _, r in row}
    print(tok, "tokens: trees", len(row), "distinct ref sha sets", len(shas), "block", {t: r["moe_block_size"][0] for t, r in row},
          "order_check", max(r["fp64_gemm_order_check_max_rel"] for _, r in row),
          "eager==graph stage shas", all(r["eager"]["sha_gemm2_out"] == r["graph"]["sha_gemm2_out"] for _, r in row),
          "wrapped==bench", all(r[m]["wrapped_run_equals_bench_output"] for _, r in row for m in ("eager", "graph")))

for stage, keys in (
    ("final_vs_pipeline", ("max_abs_err", "mean_abs_err", "rms_err", "max_ulp_err", "mean_ulp_err", "frac_correctly_rounded", "frac_ulp_err_gt_1")),
    ("final_vs_fp64", ("max_abs_err", "mean_abs_err", "rms_err", "max_ulp_err", "mean_ulp_err", "frac_correctly_rounded")),
    ("gemm1", ("max_abs_err", "mean_abs_err", "rms_err", "max_ulp_err", "mean_ulp_err", "rms_ulp_err", "frac_correctly_rounded", "frac_equal_kernel_model", "n_not_kernel_model", "max_ulp_dist_kernel_model")),
    ("gemm2", ("max_abs_err", "mean_abs_err", "rms_err", "max_ulp_err", "mean_ulp_err", "rms_ulp_err", "frac_correctly_rounded", "frac_equal_kernel_model", "n_not_kernel_model", "max_ulp_dist_kernel_model")),
    ("silu_mul", ("max_ulp_err", "mean_ulp_err", "frac_correctly_rounded")),
    ("finalize", ("max_ulp_err", "mean_ulp_err", "frac_correctly_rounded")),
):
    for mode in ("eager", "graph"):
        print(f"\n## {stage} [{mode}]")
        print("| tokens | tree | block | n | " + " | ".join(keys) + " |")
        print("|" + "---|" * (4 + len(keys)))
        for tok, c, u in shapes:
            for t in trees:
                if (c, t, u) not in fp:
                    continue
                ref = fp[(c, t, u)]["result"]["reference"]
                s = ref[mode][stage]
                print(f"| {tok} | {t[3:]} | {ref['moe_block_size'][0]} | {s['n']} | " + " | ".join(g(s[k]) for k in keys) + " |")

print("\n## --compare vs stock golden")
keys = ("n", "n_diff", "frac_diff", "max_ulp", "mean_ulp", "n_ulp_1", "n_ulp_2", "n_ulp_gt2", "max_abs", "mean_abs", "max_abs_over_golden_rms", "max_rel", "mean_rel")
print("| component | users | tree | rep | check e/g | mode | " + " | ".join(keys) + " |")
print("|" + "---|" * (6 + len(keys)))
for r in recs:
    if r["kind"] != "compare" or not r["result"]:
        continue
    res = r["result"]
    chk = f"{'pass' if res.get('bit_exact_eager') else 'FAIL'}/{'pass' if res.get('bit_exact_graph') else 'FAIL'}"
    for mode in ("eager", "graph"):
        s = res["compare"][mode]
        if mode == "graph" and all(s.get(k) == res["compare"]["eager"].get(k) for k in keys):
            print(f"| {r['component']} | {r['users']} | {r['tree'][3:]} | {r['rep']} | {chk} | graph | same as eager |")
            continue
        print(f"| {r['component']} | {r['users']} | {r['tree'][3:]} | {r['rep']} | {chk} | {mode} | " + " | ".join(g(s.get(k, '-')) for k in keys) + " |")
bad = [(r["kind"], r["component"], r["tree"], r["users"], r["rc"], r["stderr_tail"]) for r in recs if not r["result"]]
print("\nruns without a result:", bad)

# ---- ordering-noise sweep (stock tree forced to each block size; main seed + 8 resamples) ----
CAND = (8, 16, 32, 48, 64)
def rule(tokens, experts):
    for b in CAND:
        if tokens * 8 / experts / b < 0.9:
            break
    return b
TOKS = {"marlin_experts_sweep_fp64": {1: 8, 4: 32, 16: 128, 32: 256}, "marlin_experts_midbatch_sweep_fp64": {1: 64, 4: 80, 16: 96, 32: 112}}
METRICS = (("final_vs_pipeline", "frac_correctly_rounded", +1), ("final_vs_pipeline", "rms_err", -1), ("final_vs_pipeline", "mean_ulp_err", -1),
           ("final_vs_pipeline", "mean_abs_err", -1), ("final_vs_fp64", "rms_err", -1), ("final_vs_fp64", "mean_abs_err", -1),
           ("gemm1", "n_not_kernel_model", -1), ("gemm1", "rms_ulp_err", -1), ("gemm2", "n_not_kernel_model", -1), ("gemm2", "rms_ulp_err", -1))
sw = sorted(((TOKS[r["component"]][r["users"]], r) for r in recs if r["kind"] == "sweep" and r["result"]), key=lambda x: x[0])
print("\n## ordering noise: stock tree, stock-rule block vs k15-rule block, 9 input samples per shape (seed 1234 + 8 resamples)")
print("better = k15-rule order closer to the reference. mean = mean over samples of each order's metric.")
print("| tokens | stock blk | k15 blk | samples differing | metric | stock-order mean | k15-order mean | k15 better / equal / worse |")
print("|---|---|---|---|---|---|---|---|")
tot = collections.defaultdict(lambda: [0, 0, 0])
for tok, r in sw:
    ref = r["result"]["reference"]
    sb, kb = str(rule(tok, 32)), str(rule(tok, 256))
    samples = [ref["block_sweep"]] + [e["sweep"] for e in ref["resamples"]]
    ndiff = sum(s[sb]["sha_final"] != s[kb]["sha_final"] for s in samples)
    for stage, key, sign in METRICS:
        a = [s[sb][stage][key] for s in samples]; b = [s[kb][stage][key] for s in samples]
        better = sum((y - x) * sign > 0 for x, y in zip(a, b)); worse = sum((y - x) * sign < 0 for x, y in zip(a, b))
        eq = len(a) - better - worse
        if ndiff:
            t = tot[(stage, key)]; t[0] += better; t[1] += eq; t[2] += worse
        print(f"| {tok} | {sb} | {kb} | {ndiff}/{len(samples)} | {stage}.{key} | {sum(a)/len(a):.5g} | {sum(b)/len(b):.5g} | {better} / {eq} / {worse} |")
print("\ntotals over shapes where the orders differ (k15-order better / equal / worse):")
for k, v in tot.items():
    print(" ", ".".join(k), v)
print("\ndistinct outputs per sweep (main seed):")
for tok, r in sw:
    bs = r["result"]["reference"]["block_sweep"]
    print(" ", tok, "tokens:", {b: (o["sha_final"][:8], o["active_blocks"]) for b, o in bs.items()}, "max routes/expert", max(r["result"]["reference"]["routes_per_local_expert"]))

print("\n## run-to-run reproducibility, marlin_moe_routed (tree's own router), eager/graph sha per run")
rows = collections.defaultdict(list)
for r in recs:
    if r["component"] == "marlin_moe_routed" and r["kind"] in ("repro", "compare") and r["result"]:
        rows[(r["tree"], r["users"])].append((r["result"]["sha256_eager"][:8], r["result"]["sha256_graph"][:8]))
for (tree, u), v in sorted(rows.items()):
    shas = {s for pair in v for s in pair}
    print(f"  {tree} u{u}: {len(v)} runs, {len(shas)} distinct outputs in {2*len(v)} evaluations: {v}")
print("\n## reproducibility vs experts spanning blocks (stock tree, forced block, 5 eager runs each; cells = (experts with routes > block, distinct outputs))")
agg = collections.defaultdict(lambda: [0, 0])
for r in recs:
    if r["kind"] != "sweep_repro":
        continue
    ref = r["result"]["reference"]
    for name, s in [("seed1234", ref["block_sweep"])] + [(e["seed"], e["sweep"]) for e in ref["resamples"]]:
        cells = {b: (o["experts_spanning_blocks"], o["distinct_outputs_in_5_runs"]) for b, o in s.items()}
        print(f"  {ref['tokens']} tokens {name}: {cells}")
        for b, (span, distinct) in cells.items():
            a = agg["spanning" if span else "none"]; a[0] += 1; a[1] += distinct > 1
for k, (n, varied) in agg.items():
    print(f"  cells with {k} multi-block expert: {n}, of which non-reproducible in 5 runs: {varied}")
