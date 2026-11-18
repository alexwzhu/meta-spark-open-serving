# bench

Times one SGLang component at Muse Spark shapes on the VM's single H200 and compares its
output bytes with stock. Lives outside `sglang/`, so it never enters the patch.

## Commands (run from `~/serving` on the VM host)

    bench/run --list
    bench/run marlin_experts --users 16                      # time ~/serving/sglang
    bench/run marlin_experts --users 16 --tree wt/k4 --check # time a worktree, bytes must equal stock
    bench/run marlin_experts --users 16 --tree wt/k4 --check --json

`bench/run` executes `bench.py` in the `okc` container (the judge's image) and takes a GPU
lock, so concurrent calls queue. Do not run GPU work any other way, except the profiler's
`ncu` command under Profiling.

Loads are 1, 4, 16, 32 users; a verify step is `users * 8` tokens.

## Worktrees

    cd ~/serving/sglang && git worktree add -b k4 ../wt/k4 integration
    ...edit under ~/serving/wt/k4...
    cd ~/serving && for u in 1 4 16 32; do bench/run marlin_experts --users $u --tree wt/k4 --check --json; done

`--tree` selects which checkout is imported; it is verified at startup. `wt/stock` is the
untouched reference. JIT kernels rebuild automatically when a `.cuh` changes.

## Output

- `graph`: time per CUDA-graph replay. This is how decode and verify run in the server, so
  it is the number that counts. Host-side overhead does not show up here.
- `eager`: time per eager call, including Python and launch overhead. Relevant to prefill.
- `bit_exact_eager` / `bit_exact_graph`: output bytes equal the stock golden. Exit status is
  non-zero if either is false.
- A win needs `--check` to pass at all four loads and a `graph` speedup above 2%.
  Run-to-run spread on stock is under 1%.

## Stock baseline (H200, `marlin_experts`, one layer, one EP rank)

| users | tokens | graph median | eager median |
|---|---|---|---|
| 1 | 8 | 152 us | 335 us |
| 4 | 32 | 322 us | 500 us |
| 16 | 128 | 651 us | 830 us |
| 32 | 256 | 812 us | 1000 us |

## Goldens

`bench/golden/<component>_u<users>.bin`, written from `wt/stock`:

    bench/run <component> --users N --tree wt/stock --save-golden

Regenerate only when a component's inputs change, and only from `wt/stock`.

## Adding a component

Add `components/<name>.py` with `build(users) -> state` and `run(state) -> tensor(s)`, and
list it in `COMPONENTS` in `bench.py`. Inputs and weights must come from a seeded CPU
`torch.Generator`, so they are identical across trees. Validate on stock first: save goldens,
rerun with `--check`, and confirm a deliberate numeric change fails the check.

## Profiling

    docker exec -e PYTHONDONTWRITEBYTECODE=1 okc bash -lc 'cd /work && ncu \
      --kernel-name regex:<name> --launch-count 2 \
      python bench/bench.py marlin_experts --users 16 --tree wt/stock --no-time'

Only the profiler role runs this (see `SWARM.md`). `bench.py` takes the GPU lock, so the
command queues behind bench runs as it is; do not wrap it in `flock`, or it will hang
waiting on its own lock. Leave out `--kernel-name` to list every kernel the component
launches.

## Limits

- Synthetic weights and uniform random routing: this measures kernel time and bit-exactness,
  not real expert load distributions.
- One GPU: no all-reduce or all-gather, and no end-to-end serving. Those need a check run.

## Comparing numerically (`--compare`) and the fp64 reference

For a change that is allowed to alter the fp32 reduction order (K15), `--check` fails by
design wherever the order changes. Two tools replace it; neither touches a golden.

    bench/run marlin_experts --users 16 --tree wt/k15 --compare --no-time --json
    bench/run marlin_experts_fp64 --users 16 --tree wt/k15 --no-time --json

`--compare` adds `"compare": {"eager": {...}, "graph": {...}}`: the tree's eager and graph
outputs against the stock golden of that component and load. It combines with `--check`,
timing or `--no-time`; without it nothing changes. Exit status is 0 unless a shape or dtype
differs or an output is non-finite where stock is finite (`COMPARE FAILED`). Fields
(`bench/precision.py`):

- `match_dtype`, `match_shape`; `n`, `n_diff`, `frac_diff`: elements whose bytes differ.
- `max_ulp`, `mean_ulp` (over all finite pairs), `mean_ulp_of_diff`, `mean_signed_ulp`,
  `n_ulp_1`, `n_ulp_2`, `n_ulp_gt2`: for bf16, fp16, fp32 and fp64 only. The bit pattern is
  mapped to a signed integer, `+magnitude_bits` for sign 0 and `-magnitude_bits` for sign 1
  (magnitude_bits = the pattern without the sign bit); the distance is `|line_a - line_b|`.
  Adjacent representable values are 1 apart, +0 and -0 are 0 apart (they still count in
  `n_diff`), and a pair straddling zero is the sum of both magnitudes, so a tiny value
  changing sign is thousands of "ulps": read `max_ulp` together with `max_abs`.
- `max_abs`, `mean_abs`: `|out - golden|` in float64. `max_abs_over_golden_rms` = `max_abs`
  divided by the RMS of the golden tensor.
- `max_rel`, `mean_rel`: `|out - golden| / |golden|` over pairs with `golden != 0`; pairs
  with a zero golden are left out and counted in `rel_skipped_zero`.
- NaN and inf never enter the ulp / abs / rel statistics; they are counted in
  `nonfinite_out`, `nonfinite_golden`, `nonfinite_where_golden_finite`.
- Integer outputs get `n_diff`, `max_abs`, `mean_abs`; bool and complex only `n_diff`.
  With several output tensors the fields are totals and `tensors` lists each one.

`marlin_experts_fp64` and `marlin_experts_midbatch_fp64` run the same forward as their base
component and add `"reference"`: the tree's error against float64 (module docstring of
`components/marlin_experts_fp64.py` has the full definitions). The weights are dequantized
from the seeded checkpoint-layout tensors to their exact values, independent of the tree's
Marlin repack. Reported per mode (eager, graph):

- `gemm1`, `gemm2`: each Marlin launch against the exact GEMM of its own captured bf16
  input. `frac_equal_kernel_model` compares with what the kernel returns under exact
  accumulation, `rn_bf16(rn_bf16(acc) * global_scale)` (the kernel rounds to bf16 twice);
  about 0.999 on stock, which is what validates the dequantization.
- `silu_mul`, `finalize`: the two non-GEMM kernels against float64 on their own inputs.
- `final_vs_pipeline`: the output against the fair reference, bf16 between stages exactly
  where the real path stores bf16 and exact arithmetic inside every stage.
- `final_vs_fp64`: the output against a fully float64 forward with no intermediate rounding.

Errors are in bf16 ulps of the reference value's binade (`*_ulp_err`, real-valued),
`frac_correctly_rounded` is the share of elements equal to the correctly rounded reference.
A component may define `reference_report(state, eager_outputs, graph_outputs) -> dict`;
bench.py prints it under `"reference"`.

`marlin_experts_sweep_fp64` and `marlin_experts_midbatch_sweep_fp64` add two more blocks to
`"reference"` (run them on `wt/stock`; each is about 1-3 minutes):

- `block_sweep`: the same tree forced to each Marlin block size (8, 16, 32, 48, 64) by
  overriding the module's candidate tuple for one call. Every block size is a valid
  summation order of the same kernel, so the spread of the metrics over the sweep is their
  ordering noise. Each entry also has `experts_spanning_blocks` (local experts with more
  routes than the block size) and `distinct_outputs_in_5_runs` (run-to-run reproducibility).
- `resamples`: the same sweep on 8 further seeded hidden-state / route samples (same
  weights), compact fields only. Paired per sample, this is the test of whether one block
  rule is closer to the reference than another.

The fp64 components keep about 13 GB of dequantized weights on the GPU while they run.
