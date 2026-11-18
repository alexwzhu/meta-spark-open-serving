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
