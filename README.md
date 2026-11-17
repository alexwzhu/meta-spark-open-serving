Working directory for the Open Kernel Challenge serving track, a lossless patch to SGLang 
that makes it serve Muse Spark Open faster. 

A swarm of Claude agents develops the patch on a NVIDIA H200 NVLink, where each change is timed
and checked byte-for-byte against stock. End-to-end scoring happens on the challenge's
8×H200 node.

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

The orchestrator spawns three kinds of short-lived agents, each started fresh for a single
job. A **worker** takes one backlog item, implements it in its own git worktree and
benchmarks it. A **verifier** independently reruns the benchmark and bit check on that
worker's branch, and an **integrator** merges the verified changes and produces the patch.
The orchestrator runs up to four workers at a time; they share the one GPU through a lock.
