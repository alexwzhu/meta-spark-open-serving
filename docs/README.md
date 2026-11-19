Working directory for the Open Kernel Challenge serving track, a lossless patch to SGLang 
that makes it serve Muse Spark Open faster. 

A swarm of agents develops the patch on a NVIDIA H200 NVLink, where each change is timed
and checked against stock SGLang, byte for byte except where a change knowingly reorders
floating-point sums (K15), which is checked for precision instead. Scoring happens on the challenge's 8×H200 node.

## Status (2026-11-19)

`patch.diff` scored **1.075×** against stock SGLang (1.118× / 1.063× / 1.059× / 1.060× at
1 / 4 / 16 / 32 users), with outputs agreeing with stock and no extra GPU memory. It holds six
changes: K5, K8, K1, K7, K3 and K15. `BACKLOG.md` describes each, `LEDGER.md` has the
measurements and the end-to-end results, and `STATUS.md` is the progress log.

## Architecture

```
  My Mac                       Nebius VM (1x H200)              Challenge node (8x H200)
 . . . . . . .        . . . . . . . . . . . . . . . . . .        . . . . . . . . . . .
 .           .        .                                 .        .                   .
 .   User    . . . .> .   Orchestrator                  .        .   Scores the      .
 .           .        .        :                        .        .   patch against   .
 .           .        .        v                        .        .   stock SGLang    .
 .           .        .   Workers . . > Verifier        .        .                   .
 .           .        .        :            :           .        .                   .
 .           .        .        v            v           .        .                   .
 .           .        .   Benchmark on the GPU          .        .                   .
 .           .        .   (correctness? speed?)         .        .                   .
 .           .        .        :                        .        .                   .
 .           .        .        v                        .        .                   .
 .   okc   < . . . . ..   Integrator . > patch.diff     .        .                   .
 .     :     .        .                                 .        .                   .
 . . . : . . .        . . . . . . . . . . . . . . . . . .        . . . . . . . . . . .
       :                                                                   ^
       . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . :
                          check and scored runs
```

Orchestrator spawns four kinds of short-lived agents, each started fresh for a single
job. A profiler runs Nsight Compute on the benchmarks to show where GPU time goes, which
sets the order of the backlog. A worker takes one backlog item, implements it in its own git worktree and
benchmarks it. A verifier independently reruns the benchmark and bit check on that
worker's branch, and an integrator merges verified changes and writes the patch.
The orchestrator runs up to four workers at a time; they share the one GPU through a lock.
