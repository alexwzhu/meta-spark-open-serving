# Status

Progress log for the serving-track swarm, newest section last. Details are in `LEDGER.md`.

## 2026-11-18 - round 1 (reconcile after interrupted session)

Environment: `okc` container up, `bench/run --list` shows 8 components, goldens present for
all 8 components at 1/4/16/32 users (none regenerated). `git worktree list` matches the
expected state: integration and k5/k9 at 105cd0f, k1 169c652, k7 7984ccb, k8 c15d2ad,
k4 97e3fce, k6 ff57a31, stock 297e54f. Only wt/k9 had uncommitted edits (metadata.py).

Reconciled:
- K5: closing note appended to the ledger; verified and merged (105cd0f). Not re-run.
- K4, K6: rejected (lossless, under 1%). Left as is.

Launched (workers, in progress):
- K1 (k1): review inherited commit, bench, ledger entry.
- K7 (k7): same.
- K8 (k8): same.
- K9 (k9): review uncommitted metadata.py diff, finish or discard, bench, commit, ledger entry.

Next: one blind verifier per branch as each worker reports, then the integrator.

## 2026-11-18 - round 1 results so far, restart after VM reboot

Finished before the reboot (all in the ledger):
- K8 (k8, c15d2ad): VERIFIED, not merged yet. Bit check pass at 1/4/16/32 on
  `verify_input_load`. Host-side saving of about 10-20 us per verify step (well under 1% of
  a step); goes in as a safe cleanup, not a measurable speedup.
- K7 (k7, 7984ccb): worker done. Bit check pass on both routed components. Graph, worker's
  numbers: +4.0-4.2% at 1 user, +2.0-2.9% at 4, +0.8-1.0% at 16, +0.6% at 32. Verifier pending.
- K1 (k1, 2b96683): worker done. The inherited commit failed the bit check at 1 user (grid
  changed); fixed with a register budget. Graph on `marlin_experts`, worker's numbers:
  +2.5% / +2.4% / +5.2% / +7.7% at 1/4/16/32; prefill shapes +7-10%. Open: stock is not
  reproducible on `marlin_experts_prefill` above 512 tokens, so bits are unestablished
  there; first JIT build looked slow (~7 min). Verifier pending.
- K9: worker lost in the reboot; wt/k9 still uncommitted. `attn_decode_metadata_reuse`
  component and goldens exist.

Launched after the reboot (in progress):
- Integrator (patch only): write patch.diff = integration (stock + K5) vs stock-v0.5.23.
- Blind verifiers: K1 (with cold JIT build timing and portability of the register fix), K7.
- Worker: K9 (commit WIP first, finish or discard, bench on 4 metadata components).
- Profiler: queued, starts when the patch integrator frees a slot (limit is 4 agents).

## 2026-11-18 - step 1 done: patch.diff on disk

- `patch.diff` = integration 105cd0f (stock + K5) vs `stock-v0.5.23`, python/sglang/ only.
  4464 bytes, 2 files (+29/-2): `srt/layers/muse_spark/muse_spark_fp4_moe.py`,
  `srt/models/muse_spark.py`. Longest added line 87 chars. Applies cleanly to wt/stock;
  applied tree equals integration. Nothing under model_loader, no renames or binaries.
- `bench/make_patch.sh [ref]` regenerates it and replaces the file only if every check passes.
- In progress: K1 and K7 verifiers, K9 worker (WIP committed on k9), profiler (launched now).

## 2026-11-18 - step 4 done: profile of integration (105cd0f)

Full tables are in BACKLOG.md ("## Profile") and bench/notes/profiler.md; raw ncu reports in
bench/profiles/.
- One MoE layer is 147-189 us at 1 user and 864 us at 32. The two Marlin launches are
  48-65% of it at 1 user and about 90% at 16/32. Pre-expert projection GEMM 23-36 us
  (DRAM bound), router 15-28 us on the side stream, 9-14 small launches 33-56 us together.
- Marlin is math-pipe bound at 1/4 users and occupancy bound at 16/32 (254-255 registers,
  2 blocks per SM, register spills at 32). Cost per weight byte doubles from 8-row to
  64-row blocks.
- Order of open items by time at stake per verify step: K2 (up to 2.5-3.7 ms, check run
  only), K3 (0.4-0.75 ms, inferred), K10, K11, K12 (host time or not measurable here).
- New candidates: K13 (skip compute for padded m-blocks in Marlin; estimated 10-25% of
  Marlin at 16/32 users, not measured), K14 (drop the input copy on the 8-token projection
  path, up to 5 us per layer at 1 user).
- Observation, not a proposal: the Marlin block-size rule (on the Leave-alone list) sizes
  blocks about 8x too large under EP; it is the largest inefficiency measured (about
  24 ms per step at 32 users) but changing it changes the fp32 reduction order.
- Not visible on the VM: FA3 attention, all-reduce, draft model, scheduler, host time.

In progress: K1 and K7 verifiers, K9 worker; K3 worker launched into the free slot.
