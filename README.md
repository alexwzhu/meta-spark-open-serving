Working directory for the Open Kernel Challenge serving track, a lossless patch to SGLang 
that makes it serve Muse Spark Open faster. The rules are in [RULES.md](RULES.md).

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
