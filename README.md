# serving

Working directory for the Open Kernel Challenge serving track: a lossless patch to SGLang
v0.5.23 that makes it serve Muse Spark Open faster. The rules are in [RULES.md](RULES.md).

A swarm of Claude agents develops the patch on a single-GPU VM, where each change is timed
and checked byte-for-byte against stock. End-to-end scoring happens on the challenge's
8×H200 node through `okc`, run from the Mac.

## Architecture

```
  Mac                         Nebius VM (1x H200)                 Challenge node (8x H200)
 . . . . . . .        . . . . . . . . . . . . . . . . . .        . . . . . . . . . . .
 .           .        .                                 .        .                   .
 .   User    . . . .> .   Orchestrator                  .        .   Scores the      .
 .           .        .        :                        .        .   patch against   .
 .           .        .        v                        .        .   stock SGLang    .
 .           .        .   Workers . . > Verifier        .        .                   .
 .           .        .        :            :           .        .                   .
 .           .        .        v            v           .        .                   .
 .           .        .   Benchmark on the GPU          .        .                   .
 .           .        .   (faster? same bytes?)         .        .                   .
 .           .        .        :                        .        .                   .
 .           .        .        v                        .        .                   .
 .   okc   < . . . . ..   Integrator . > patch.diff     .        .                   .
 .     :     .        .                                 .        .                   .
 . . . : . . .        . . . . . . . . . . . . . . . . . .        . . . . . . . . . . .
       :                                                                   ^
       . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . :
                          check and scored runs
```

The orchestrator spawns three kinds of short-lived agents, each started fresh for a single
job. A **worker** takes one backlog item, implements it in its own git worktree and
benchmarks it. A **verifier** independently reruns the benchmark and bit check on that
worker's branch, and an **integrator** merges the verified changes and produces the patch.
The orchestrator runs up to four workers at a time; they share the one GPU through a lock.

## How a change moves through the system

1. The **orchestrator** picks an open item from [BACKLOG.md](BACKLOG.md) and launches a fresh
   **worker** for it.
2. The worker edits SGLang in its own git worktree and runs `bench/run`, which times the
   affected component on the GPU and compares its output bytes with stock.
3. A separate **verifier** reruns the same checks without seeing the worker's numbers and
   reviews the diff against the rules. The result goes in [LEDGER.md](LEDGER.md).
4. The **integrator** merges verified changes into the `integration` branch, reruns
   everything on the combined tree, and writes `patch.diff`.
5. The user copies `patch.diff` to the Mac and runs `okc serve check`, the only end-to-end
   measurement.

A change that fails the bit check at any load is rejected, whatever its speedup.

## What runs where

| Place | Does | Cannot do |
|---|---|---|
| VM (1× H200) | Time single components, check bit-exactness, profile with Nsight Compute | Serve the full model (it needs 8 GPUs), test scheduler or flag changes |
| Challenge node (8× H200) | Serve the model end to end, score against stock | Be used freely: 3 check runs and 1 scored run per day |
| Mac | Hold `okc` credentials, submit patches | Run anything on a GPU |

## Files

| Path | Purpose |
|---|---|
| [RULES.md](RULES.md) | The track's rules, scoring and launch flags |
| [PLAN.md](PLAN.md) | The environment and swarm setup plan |
| [SWARM.md](SWARM.md) | Agent roles, ground rules and the merge gate |
| [BACKLOG.md](BACKLOG.md) | Candidate optimisations with locations and bit-exactness risk |
| [LEDGER.md](LEDGER.md) | Record of every attempt and its measured result |
| [bench/](bench/README.md) | The benchmark and bit-check harness |
| `sglang/` | SGLang v0.5.23, the code being patched |
| `flags`, `patch.diff` | The launch flags and patch that `okc` submits |
