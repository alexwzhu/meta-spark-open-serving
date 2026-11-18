# K1 verifier notes (running log; successor: continue from the last entry)

Started 2026-11-18 ~05:10 UTC. Branch k1 HEAD 2b96683 (wt/k1), base integration 105cd0f, stock 297e54f.
Blind: have NOT read the K1 entry in LEDGER.md.

## What changed (git -C wt/k1 diff integration..k1)
- kernels/ops/moe/moe_wna16_marlin.py: wrapper no longer masks `expert_ids_are_sorted` with `not is_ep`
  (module arg is now sorted=True under EP when the caller certifies it). Docstring updated.
- kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh: static_assert(!kIsEP || !kExpertIdsAreSorted) removed;
  determine_exec_config, for kIsEP && kExpertIdsAreSorted, takes numRegs = max(sorted variant, generic variant)
  when computing reg_size -> allow_count (blocks_per_sm).
- Only in-tree caller that passes sorted=True with is_ep=True: srt/layers/muse_spark/muse_spark_fp4_moe.py
  (_marlin_expert_outputs, both GEMMs). fused_marlin_moe.py, lora runners pass sorted = (expert_map is None).
- Components that execute it: marlin_experts, marlin_moe_routed, moe_routed_experts, marlin_experts_prefill
  (all call MuseSpark1xFp4Experts._forward_marlin with 32/256 local experts => is_ep=True).
  attn_decode_metadata*, verify_input_load do not touch Marlin.

## JIT cache
- Loader: kernels/jit/utils/compile/{loader,cache}.py. Root = $SGLANG_JIT_CACHE_DIR or ~/.cache/sglang/jit
  (container: /root/.cache/sglang/jit/sm90a/<module>/build-<build_key>/deps-<deps_key>/).
  build_key = module args + direct source digests + ninja text + env fingerprint (target, nvcc/c++ version, pkg versions);
  deps_key = digests of transitive headers.
- bench/run cannot pass env; bench.py takes flock(/tmp/gpu.lock) itself, so an outer `flock /tmp/gpu.lock` would
  self-deadlock. Cold builds: `docker exec -e PYTHONDONTWRITEBYTECODE=1 -e SGLANG_JIT_CACHE_DIR=<tmp> okc python /work/bench/bench.py ...`
  (same command as bench/run, lock taken by bench.py).

## Raw results: bench/notes/k1_verifier_raw.jsonl (one JSON line per run, with "tag" and "ts" added)

## Plan / how to resume
- `bench/notes/k1_verifier_matrix.sh` runs the whole bit-check + timing matrix (resumable, skips finished runs):
  rounds r1..r4 interleaved integration/k1 (+stock in r1,r2) on marlin_experts, marlin_moe_routed, moe_routed_experts at 1/4/16/32;
  marlin_experts_prefill r1,r2 with --repeats 60 --warmup 5. Every run has --check --json.
- Probe run 05:11 UTC: marlin_experts u16 wt/k1 bit_exact eager+graph true, graph 617.0us eager 806.3us.
- 05:13 UTC: matrix started (nohup). After a reboot just rerun the matrix script.

## Findings so far (05:20 UTC), from the EXISTING container cache (read-only cuobjdump -elf of cached .so; no GPU)
- Cache leaf for stock/integration .cuh (sha cf42bf33): module ..._bf16_t_true_false_false_false_false build-285378276fc3a34d,
  ninja log: cuda_0.o 231.0 s. Leaf for k1 HEAD .cuh (sha c2dbf5c9): ..._true_false_true_false_false build-3bf2ef0e56bff0b0, cuda_0.o 435.5 s.
- Kernel instantiations: stock module 182 Marlin<> (+5 permute_cols +MarlinDefault); k1 module 364 Marlin<> (182 sorted + 182 generic).
- Register counts saved: bench/notes/k1v/{stock,k1}_regs.txt. Generic kernels have identical numRegs in both TUs (0/182 differ).
- NVFP4 (w=fe2m1f, s=fe4m3fn, grp_blocks 1) bf16 EP no-bias, sorted vs generic regs:
  thr128: m8 127/128, m1 157/158, m2 211/210, m3 244/254, m4 255/255; thr256: m8 127/128, m1 166/168, m2 215/208, m3 242/253, m4 255/255.
  => max(sorted,generic) gives the same allow_count as generic for every block size (m2: sorted>generic but no threshold crossed).
  Without the max(), m8 would change (127 vs 128: thr256 255//127=2 vs 1; thr128 510//127=4 vs 3).
- 5 non-NVFP4 instantiations (integer q types, m_block_size_8, group_blocks 2/4) have sorted 128 vs generic 127 => max() gives a SMALLER
  allow_count than stock would on this very machine (not reachable: only the Muse Spark NVFP4 caller passes sorted+EP).
- Block sizes: bench reaches 8 (u1), 16 (u4), 48 (u16), 64 (u32 and all prefill). NOT 32 (m2), used by the server at decode batch 8..14.
- Cold build script: bench/notes/k1_verifier_cold.sh -> k1_verifier_cold.log (private cache /tmp/k1v_jit_{k1,integration} in container; delete after).
- 05:26 UTC my own cold build, wt/k1 (private cache /tmp/k1v_jit_k1, marlin modules removed): ninja cuda_0.o 430.5 s (+0.08 s link);
  .lock 05:16:38 -> publish 05:23:49. Whole bench.py wall 512 s cold (includes GPU-lock queue wait), 108.7 s warm (cache hit; wall is mostly queue wait).
  k1 builds ONE marlin module (bf16,ep=true,bias=false,sorted=true,...) with 364 Marlin<> instantiations; bit check passed with the fresh build.
  integration cold build still running (see k1_verifier_cold.log).
- 05:33 UTC cold build wt/integration (private cache): ninja cuda_0.o 204.4 s (.lock 05:27:31 -> publish 05:30:55); wall 317.5 s cold, 115.7 s warm
  (walls include queue wait behind other agents; warm = cache hit, no compile). 182 Marlin<> instantiations, one module (sorted=false).
  => cold JIT build of the changed .cuh: k1 430.5 s vs integration 204.4 s (+226 s, 2.11x). Earlier builds in the shared cache: 435.5 s vs 231.0 s.
  Private caches removed. COLD STEP DONE.
- Remaining: matrix (k1_verifier_matrix.sh, resumable) -> python3 bench/notes/k1_verifier_summ.py -> ledger append -> compare with worker entry.
- 05:38 UTC matrix restarted as v2 (stock only in r1). Driver is nohup; rerun the script after a reboot.
- 06:10 UTC, 43 runs done (round 1 almost complete). So far: k1/integration/stock all bit-exact (eager+graph) on marlin_experts,
  marlin_moe_routed, moe_routed_experts at 1/4/16/32 and marlin_experts_prefill u1. marlin_experts_prefill u4: ALL THREE trees fail
  (stock too, eager!=graph, different sha each) -> stock non-reproducible there, as the component docstring says.
  r1 graph speedups int->k1: marlin_experts 3.2/2.2/4.7/6.9 %, marlin_moe_routed 1.4/1.6/4.5/6.6 %, moe_routed_experts 2.7/2.0/4.3/6.2 % (u1/u4/u16/u32).
  Summary any time: python3 bench/notes/k1_verifier_summ.py
- 06:43 UTC: 84 raw lines, matrix still running
- 07:00 UTC: 113 raw lines, matrix still running
- 07:08 UTC MATRIX_DONE (129 raw lines, 0 errors). Full table: bench/notes/k1_verifier_summary.txt.
  Bit: k1 4/4 (u16 5/5) eager+graph on marlin_experts, marlin_moe_routed, moe_routed_experts at 1/4/16/32; prefill u1 2/2.
  integration same; stock 1/1 each. prefill u4/u16/u32: 0/N on ALL trees incl. stock (every run a different sha) -> unestablished.
  Graph int->k1 (median of 4 run medians): marlin_experts 152.03->147.40 (+3.05%), 320.43->312.65 (+2.43%), 647.72->617.88 (+4.61%), 805.92->747.25 (+7.28%);
  marlin_moe_routed +1.64/+1.68/+4.53/+6.39 %; moe_routed_experts +2.33/+2.14/+4.37/+6.18 %; prefill (2 rounds) +7.91/+9.47/+6.68/+7.13 %.
- NEXT: append ledger block (one cat >> LEDGER.md), then read worker's K1 entry and compare.
- 07:15 UTC DONE. Ledger block `#### K1 - verifier result - 2026-11-18 - k1` appended, plus one follow-up line comparing with the worker entry
  (disagreement: bench block sizes are 8/16/48/64, not 8/16/32; block 32 untested). Verdict: verified with caveats. Nothing left to run.
