# Swarm

How agents work on the serving-track patch on the GPU VM. Read `RULES.md` and `BACKLOG.md` first.

## Ground rules

- The patch must be lossless and its outputs must agree with stock. A change that fails the
  bit check is rejected, whatever its speedup.
- Patchable: source files and JSON configs under `sglang/python/sglang/`, except
  `srt/model_loader/`. No renames, no binaries, at most 400 KB total, no added line over
  400 characters, nothing obfuscated.
- At most 2 GB more GPU memory per GPU than stock at peak. TTFT at most 2x stock.
- Write it like an SGLang pull request: nothing special-cased to this workload or its load
  levels, nothing that breaks other models or GPUs. Follow `sglang/.claude/rules/` and read
  the skill it names before touching speculative code, `Scheduler`/`ModelRunner` init, or
  env vars.
- `bench/` and the `*.md` files here are outside `sglang/` and never enter the patch.
- This VM has one GPU and cannot serve the model. It measures single kernels with synthetic
  weights. End-to-end results come only from `okc serve check`, which the user runs.
  Agents never submit.

## Shared state

- `stock` tag: untouched v0.5.23, the reference for golden outputs.
- `integration` branch: current best patch. Only the integrator commits to it.
- One git worktree per attempt, branched from `integration`.
- `BACKLOG.md`: candidates and status. `LEDGER.md`: one entry per attempt.

## The one bench command

All GPU work goes through `bench/run`, from `~/serving` on the VM host. It runs in the `okc`
container (the judge's image) and takes the GPU lock itself, so runs queue. See
`bench/README.md` for worktrees, output fields, profiling and how to add a component.

    bench/run <component> --users 1|4|16|32 --tree wt/<branch>           # time it
    bench/run <component> --users ... --tree wt/<branch> --check --json  # bytes vs stock golden

A win counts only if `--check` passes at every load and the `graph` speedup exceeds 2%
(stock run-to-run spread is under 1%). Do not run GPU work any other way; concurrent runs
corrupt timings.

The one exception is Nsight Compute. Only the profiler runs `ncu`, with the command under
Profiling in `bench/README.md`. That command profiles `bench.py`, which takes the GPU lock
itself, so it queues like any bench run. Do not wrap it in `flock`: the lock would be held
twice and the run would hang. A worker whose hypothesis needs a profile asks the
orchestrator for one.

## Roles

**Orchestrator** (long-lived, thin). Picks open backlog items, launches one worker per item
(up to 4 at a time), reads only their reports, updates `BACKLOG.md` status. Does not edit
code. Launches the profiler before the first round of workers and after each merge round.

**Profiler** (one-off; rerun after merges). Runs Nsight Compute on every bench component on
`wt/integration` at 1 and 32 users. Reports time per kernel and what limits the top kernels
(memory, compute, occupancy), and reorders the open items in `BACKLOG.md` by measured time.
Does not edit code under `sglang/`.

**Worker** (fresh per attempt, time-boxed). Takes one backlog item in its own worktree.
Reads the item's notes and the ledger, implements the smallest change that tests the
hypothesis, runs the bench and bit check, appends a ledger entry, commits. If the item needs
a bench component that does not exist, adds it under `bench/` and validates it on stock first.
Reports: branch, diff summary, numbers, bit-check result, anything surprising.

**Verifier** (fresh per attempt). Given only the branch name and backlog id, not the worker's
numbers. Reruns the bench and bit check, checks the diff against the ground rules above, and
writes its own result into the ledger entry. Rejects on any mismatch.

**Integrator** (fresh per merge round). Merges verified branches into `integration`, reruns
every component at every load on the combined tree (wins do not add, and two changes can
break bit-exactness together), backs out whatever fails, regenerates `patch.diff`.

## Items the VM cannot test

Backlog items marked S (scheduler, flags, env defaults) and anything needing 8 GPUs (the
collective half of K2). Workers may implement and review these, mark them
`needs-check-run`, and leave the decision to spend a check run to the user.
