# Plan: Nebius GPU environment and agent swarm for the serving track

## Context

The goal is a lossless patch to `sglang/` (v0.5.23) that makes SGLang serve Muse Spark Open faster,
scored by `okc serve submit` on an 8xH200 node. This Mac has no GPU. A Nebius VM (one Hopper GPU
for now) will host a swarm of Claude agents that microbenchmark and profile individual kernels.
One GPU cannot serve the 816B model, so the VM validates kernel-level changes only; end-to-end
results come from `okc serve check` (3 per day) run on the Mac.

Decisions already made:
- `okc` stays on the Mac. `patch.diff` and `flags` are copied back from the VM per submission.
- The VM is the single source of truth for code after the first copy.
- Swarm shape: thin orchestrator, fresh worker per attempt, independent verifier, one integrator,
  coordinating through git plus `LEDGER.md` / `BACKLOG.md`.

Needed from the user before step 1: the SSH host alias for the VM (assumed `nebius` below), and
the Claude login on the VM (step 4), which only they can do.

## Steps

### 1. Verify the VM (read-only)
- `ssh nebius nvidia-smi`, `docker info`, disk space, GPU model (H100 or H200).
- Confirm the NVIDIA container runtime works: `docker run --rm --gpus all <image> nvidia-smi`.

### 2. Write the swarm state files locally, before copying
In `/Users/alexzhu/Desktop/serving/`:
- `BACKLOG.md`: the candidate table from this session (file:line, expected gain, bit-exactness
  risk), the "leave alone" list (draft count 8, Marlin block size, FA3 page-table width and split
  count, all-reduce algorithm, mixed chunk), and the config facts (62 layers, hidden 8192,
  256 experts top-8, expert width 4096, 32 local experts per rank, verify = batch x 8 tokens).
- `LEDGER.md`: empty, with the entry format (hypothesis, files, speedup with spread, bit-exact
  result, verdict).
- `SWARM.md`: role briefs for orchestrator, profiler, worker, verifier, integrator; the merge
  gate (bit-exact pass plus a win over the noise threshold, confirmed by the verifier); the
  RULES.md limits; a pointer to `sglang/.claude/rules/`.

### 3. Copy and put under git
- `rsync -az ~/Desktop/serving/ nebius:~/serving/`
- On the VM: `git init` in `~/serving/sglang`, commit as `stock`, create `integration` from it.
  Tag the stock commit so worktrees and golden outputs always have a fixed reference.

### 4. Container and Claude Code
- Pull the judge image by digest (from RULES.md) and start a long-lived container with
  `--gpus all --cap-add SYS_ADMIN --ipc host`, mounting `~/serving` at `/work`.
- Inside: `pip install -e sglang/python --no-deps`. Check for `ncu`; if absent, install the
  Nsight Compute package matching the image's CUDA version, and confirm it can read counters on
  a trivial kernel.
- Install Claude Code on the VM (`curl -fsSL https://claude.ai/install.sh | bash`). The user
  logs in. Decide whether agents run inside the container or on the host calling
  `docker exec`; default is on the host, with the bench command wrapping `docker exec`.

### 5. Bench and bit-exactness harness (the gate for everything else)
New directory `~/serving/bench/` on the VM, outside `sglang/` so it never enters the patch:
- `bench.py <component> --users 1|4|16|32`: builds seeded synthetic inputs and weights at the
  real shapes and times one component. First components, in backlog order:
  - Marlin FP4 expert path: `_forward_marlin` in
    `sglang/python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py`, via
    `kernels/ops/moe/moe_wna16_marlin.py`
  - pre/post expert projections (`models/muse_spark.py:812-821`, `726-738`)
  - FP8 KV write and Q cast (`mem_cache/memory_pool.py:2891-2985`,
    `kernels/ops/attention/muse_spark_qk_norm_rope_store.py`)
  - attention metadata kernel (`kernels/ops/attention/metadata.py:505-592`)
- `golden.py`: captures outputs from the `stock` tag once; `bench.py --check` compares
  byte-for-byte and exits non-zero on any difference.
- Timing: warmup, N repeats, report median and spread; a win must exceed 2% and the spread.
- Takes `flock /tmp/gpu.lock` itself so concurrent agents queue.
- Validate the harness on stock first: bit check passes against itself, timings are stable
  run to run.

### 6. Profile stock, then launch the swarm
- Profiler agent runs `ncu` on the harness components and reorders `BACKLOG.md` by measured time.
- Orchestrator session in tmux on the VM launches up to 4-6 workers, each in its own worktree
  off `integration`, one backlog item each. Each worker's diff goes to a verifier that reruns
  `bench.py --check` blind. The integrator merges verified wins, reruns all components on the
  combined tree, and regenerates the patch.

### 7. Submission loop (Mac)
- `scp nebius:~/serving/{patch.diff,flags} ~/Desktop/serving/`
- Before first use, confirm a VM-generated patch matches what `okc serve diff` produces from
  the same tree on the Mac; if not, apply the VM diff to the Mac tree and let `okc` generate it.
- Check-run budget per day: (1) flags only at 32 users (`--min-free-slots-delay 1`, optionally
  `--prefill-decode-interval`), (2) integrated kernel wins at 16 users, (3) reserve.
  Scored run only for a patch that already passed a check. Submissions are the user's call
  each time; they are not automated.

## Verification
- Step 1-4: `nvidia-smi` in the container; `python -c "import sglang"`; `ncu` reads counters;
  `claude --version` on the VM.
- Step 5: `bench.py --check` passes on stock for every component and load; two consecutive
  timing runs agree within the reported spread; a deliberately perturbed kernel fails the check.
- Step 6: one worker end to end on the lowest-risk backlog item (drop the unused packed top-k
  ids / per-call workspace memset) produces a ledger entry the verifier reproduces.
- Step 7: `okc serve check patch.diff` accepts the patch (no 422) and reports correctness.

## Open risks
- Deadline: the Quesma post says the round ends Nov 19; confirm on the official site, since it
  limits the total to a handful of check and scored runs.
- H100 vs H200: same code paths, different memory bandwidth; treat VM speedups as relative.
- Synthetic weights exercise kernel timing and bit-exactness, not real routing distributions;
  expert load per block should be sampled to match top-8 of 256 with 32 local experts.
