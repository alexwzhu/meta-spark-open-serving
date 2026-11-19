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

## 2026-11-18 - K7 verified

- K7 (k7, 7984ccb): VERIFIED, not merged yet. Bit check 88/88 pass on `moe_routed_experts`
  and `marlin_moe_routed` at 1/4/16/32. Verifier's graph numbers, integration -> k7:
  +4.1-4.6% at 1 user, +2.1-3.0% at 4, +0.8-1.0% at 16, +0.5-0.6% at 32 (4-8 us per layer
  at every load). Above the 2% bar at 1 and 4 users only; no regression. Two style nits
  (defensive getattr copied from stock, comment wrapping) noted for the integrator.
- Waiting on: K1 verifier, K9 worker (then its verifier), K3 worker. Integrator for step 5
  starts when K1 and K9 are settled.

## 2026-11-18 - K3 worker done, verifier launched

- K3 (k3, 0f337d5): worker done, 5 files +63/-18. Enables the existing fused QK-norm/RoPE +
  FP8 KV store kernel for the FlashAttention backend on decode/verify. Finding: on this
  torch build `bf16.to(float8_e4m3fn)` saturates at +-448, so the fused kernel differed from
  stock only on NaN inputs; the worker made its clamp propagate NaN and all 65536 bf16
  patterns now match. New components `attn_qk_kv_store` and `attn_qk_kv_store_exhaustive`
  (goldens from stock). Bit check pass at 1/4/16/32. Worker's graph numbers: about 5 us
  saved per layer at every load (about 0.32-0.35 ms per verify step over 62 layers).
  Caveat: it also changes NaN handling on the TRT-LLM fused path (NaN stored as FP8 NaN
  instead of -448). Blind verifier launched.
- Still running: K1 verifier, K9 worker.

## 2026-11-18 - K1 verified with caveats; block-32 coverage launched

- K1 (k1, 2b96683): VERIFIED by the blind verifier, with caveats. Bit check pass at
  1/4/16/32 on `marlin_experts`, `marlin_moe_routed`, `moe_routed_experts` (4/4 runs each)
  and on prefill at 512 tokens. Graph, integration -> k1:
  `marlin_experts` +3.1% / +2.4% / +4.6% / +7.3%; `moe_routed_experts` +2.3% / +2.1% /
  +4.4% / +6.2%; `marlin_moe_routed` +1.6% / +1.7% / +4.5% / +6.4%; prefill shapes +6.7-9.5%.
- K1 caveats (all go under needs-check-run):
  - Cold JIT build of the Marlin module: 430.5 s on k1 vs 204.4 s on integration (+226 s,
    364 kernel instantiations instead of 182). Paid once per cold server start.
  - Prefill at 2048/8192/16384 tokens: stock itself is not reproducible in the bench, so
    bit-exactness is unestablished there for any tree.
  - Block size 32 (decode batch 8-14) was never executed by the bench, and it is the one
    case where the sorted kernel needs more registers than the generic one (211 vs 210,
    215 vs 208); safe by margin on this compiler, by measurement not by construction.
  - The grid-equality argument depends on nvcc version and arch; same image on the judge.
- Launched: a bench-coverage worker adding a component at 64-112 tokens (block size 32) and
  checking k1 against stock there, before K1 is merged.
- Still running: K9 worker, K3 verifier. Verified and waiting to merge: K1, K7, K8.

## 2026-11-18 - K9 worker done, verifier launched

- K9 (k9, 5a634bc): worker kept the inherited diff (metadata.py +55/-38; caps the launch
  grid at 4096 programs, grid fixed at capture time, table width untouched). Bit check pass
  on all four metadata components at 1/4/16/32 (96 runs). Worker's graph numbers: no change
  at 1 and 4 users; at 16/32 users +25% / +30% on typical contexts (4-8 us), +72% / +171%
  on short contexts (7-17 us), but -2.4% / -3.0% (1-2 us slower) when every row is near
  max context. The op runs once per verify step, so the effect is microseconds per step.
  Worker's reading: not a win at every load; merge only as a harmless cleanup or reject.
  Blind verifier launched.
- Still running: K3 verifier, K1 block-32 coverage worker.

## 2026-11-18 - K3 verified

- K3 (k3, 0f337d5): VERIFIED by the blind verifier. Bit check pass at 1/4/16/32 on
  `attn_qk_kv_store` (5/5) and `attn_qk_kv_store_exhaustive` (2/2); mutated copies (old
  clamp, no slot-0 skip) fail, so the fused path is really taken. Graph, integration -> k3,
  us per 2 layers: 20.30 -> 9.98, 21.49 -> 11.07, 26.27 -> 15.78, 33.35 -> 22.21 at
  1/4/16/32 users: 5.2-5.6 us saved per layer, about 0.32-0.35 ms per verify step.
- K3 needs a check run for: the fused kernel now launching directly before FA3 (FA3 is
  stubbed in the bench); whether the server's gates actually take the new path (otherwise
  no gain, stock code runs); batch sizes not benched (BLOCK_M differs from stock at verify
  batch 7; reduction layout shown identical from compiled IR only); TP-8 head counts.
  One NaN-only behaviour change on the TRT-LLM path (NaN stored as FP8 NaN, not -448).
- Verified and waiting to merge: K1, K3, K7, K8. Still running: K9 verifier, K1 block-32
  coverage worker.

## 2026-11-18 - K1 block-size 32 gap closed

- New component `marlin_experts_midbatch` (64/80/96/112 tokens = decode batch 8/10/12/14,
  all Marlin block size 32; goldens from stock, stock reproducible 4/4 per shape, negative
  test fails as it should). k1 (2b96683) passes the bit check 3/3 at all four shapes, eager
  and graph. Graph, integration -> k1: +3.4% / +3.6% / +3.3% / +3.7%.
- K1 is clear to merge. Still for a check run: cold JIT build +226 s, prefill >= 2048 tokens.
- Waiting on the K9 verifier, then the step 5 integrator (K1, K3, K7, K8, and K9 per verdict).

## 2026-11-18 - K9 dropped; integrator on hold

- K9: left out of the patch on the user's instruction. Its verifier and its detached bench
  loop were stopped (no verifier result); closing note in the ledger, backlog status
  `rejected`, branch k9 kept at 5a634bc.
- The user has a merged candidate of K5 + K1 + K3 + K7 + K8 on branch `patch-candidate`
  (wt/candidate, 63c7862) under bit check. The step 5 integrator is NOT launched until the
  user reports that result. No agents are running. patch.diff is still integration
  105cd0f (stock + K5).

## 2026-11-18 - restart after VM stop; candidate adopted, K15 started

User decisions: (1) adopt the user's merged candidate `patch-candidate` 63c7862
(integration + K8 + K1 + K7 + K3; user's combined bit check 45/48, the 3 failures being
`marlin_experts_prefill` at 2048+ tokens where stock fails identically); (2) the Marlin
block-size rule is off the Leave-alone list: a change of fp32 reduction order is acceptable
if it is not lower precision. K9 stays out. K13 is blocked until K15 is settled.

Launched (in progress):
- Integrator: fast-forward integration to 63c7862, regenerate patch.diff, write a draft
  patch-blocksize.diff from k15 16631d2, ledger entry, backlog statuses.
- K15 tooling/precision worker: `--compare` mode in bench.py, fp64 reference for
  `marlin_experts`, error of stock / candidate / k15 against it at every shape.
- K15 worker: PR review of the rule, other Marlin callers, byte-equality at 1 user, K1
  interaction (k15 vs k15 with K1 reverted, every load incl. mid-batch), timing of every
  Marlin component vs integration, cold JIT build, memory.
Next: blind verifier for k15, then final patch-blocksize.diff.

## 2026-11-18 - Integration round 2 done: integration = 63c7862

- Integrator (git only, no GPU): `integration` fast-forwarded 105cd0f -> 63c7862
  (= the user's `patch-candidate`: stock + K5 + K8 c15d2ad + K1 2b96683 + K7 7984ccb +
  K3 0f337d5; no new commit). Ancestry, clean worktrees and contents confirmed; diff vs
  105cd0f is 8 files, +113/-32, all under python/sglang/.
- Combined bit check is the user's reported result on wt/candidate, not rerun: 45/48 over
  12 components x 1/4/16/32 users. The 3 failures are `marlin_experts_prefill` at 2048+
  tokens (users 4/16/32), where stock and the old integration fail identically (stock is
  not reproducible there), so they are not attributable to the patch.
- patch.diff regenerated from 63c7862: 18419 bytes, 9 files, +142/-34, longest added line
  108 chars, sha256 dff3afc287c36fd3; every make_patch.sh check passes.
- `bench/make_patch.sh [ref] [out]`: optional output path added (default unchanged).
  DRAFT patch-blocksize.diff from k15 16631d2 (63c7862 + one commit): 18952 bytes,
  9 files, +147/-35, longest line 108, all checks pass. Unverified; regenerate after K15
  is settled. patch.diff was not touched by that run.
- BACKLOG: K1, K3, K7, K8 -> merged. Ledger: "Integration round 2".
- needs-check-run for the combined patch: K1 cold JIT build +226 s (430.5 s vs 204.4 s)
  and bits at prefill >= 2048 tokens; K3 FA3 hand-off, server gates, unbenched batch
  sizes, TRT-LLM NaN-only change; K8 and K7 paths not exercised on the VM; 8-GPU and
  end to end.
- Not done this round: no combined timing (no GPU work); the profiler rerun after the
  merge is the orchestrator's to launch.

## 2026-11-18 - integration at 63c7862; K15 precision evidence in

- Integration fast-forwarded to 63c7862 (stock + K5, K8, K1, K7, K3). patch.diff
  regenerated: 18419 bytes, 9 files, +142/-34. Draft patch-blocksize.diff from k15
  16631d2: 18952 bytes (differs only in the block-size rule). K1/K3/K7/K8 marked merged.
- K15 precision worker done (measured k15 at WIP c78ce07). New: `bench/run ... --compare`,
  components `marlin_experts_fp64`, `marlin_experts_midbatch_fp64` (+ sweep variants).
  - Precision: k15's error against the fp64 pipeline reference equals stock's within
    ordering noise (max abs error identical at every shape; rms within +-0.2%; over 54
    paired samples k15 closer/equal/further 30/4/20). Not lower precision.
  - k15 vs stock bytes: equal at 8, 32 and 512 tokens; 0.06-0.23% of elements differ at
    64-256 tokens, mostly by 1 ulp.
  - FINDING: k15 makes decode outputs non-reproducible run to run at 16/32 users
    (`marlin_moe_routed`: 3 distinct outputs in 6 runs at 16 users, 6 in 6 at 32), where
    stock is reproducible. Cause: with small blocks an expert's routes span several
    blocks and the within-bucket order is not deterministic; stock has the same effect
    only at prefill >= 2048 tokens. Variation is the same size as k15-vs-stock.
- Still running: K15 review/timing worker (it is also testing a canonical-order variant).

## 2026-11-18 - K15 worker done; patch-blocksize.diff regenerated; verifier launched

- k15 = integration 63c7862 + e55ac58 (one line: divide by `global_num_experts`; exactly
  unchanged without EP). patch-blocksize.diff regenerated from e55ac58: 18908 bytes,
  9 files, +145/-35, all make_patch.sh checks pass. patch.diff unchanged (63c7862).
- Timing, graph us per layer, integration -> k15 (worker, 3 rounds):
  `marlin_experts` 147.5 -> 147.9 (u1), 313.5 -> 298.5 (+5.0%, u4), 617.8 -> 373.3
  (+65.5%, u16), 751.1 -> 398.1 (+88.7%, u32); mid-batch 64-112 tokens +36-37%;
  176-240 tokens +61-89%; routed components 0 / +4-5% / +54-61% / +74-82%; prefill
  512 tokens +44.9%, 2048+ tokens unchanged. About 0.9 / 14.7 / 21 ms per verify step at
  4 / 16 / 32 users. Whole patch vs stock on `marlin_experts`: 1.73x (u16), 2.03x (u32).
- Gate: bytes equal stock at 1 and 4 users and 512 tokens; differ (finite, last bits) at
  64-256 tokens. K1 interaction: k15 == k15 with K1 reverted at every reproducible shape
  and at every shape under canonical row order. Cold JIT build unchanged (433 s vs 437 s,
  same module). Peak GPU memory does not grow. Non-Marlin components 28/28 pass.
- OPEN DECISION for the user: k15 decode outputs vary run to run from about 12 users up
  (experts spanning two blocks; in-bucket row order comes from atomicAdd in the aligner).
  Stock has this only at prefill >= 2048 tokens.
- Same rule defect exists in 4 other Marlin callers (fused_marlin_moe.py:249, three LoRA
  runners); not changed, proposed as a separate PR.
- Running: blind verifier for k15. K13 still blocked.

## 2026-11-19 08:20 UTC - current state: patch.diff scored 1.075x

- `patch.diff` = stock + K5 + K8 + K1 + K7 + K3 + K15 (VM integration e55ac58): 18,908 bytes,
  9 files, +145/-35, sha256 7e05d022c57bd75d. Unchanged since commit b1e02cb.
- Scored run 0b5c0cb43d144d09 with this patch: passed, 1.075x (c1 1.118, c4 1.063, c16 1.059,
  c32 1.060). Correctness passed with margin, so K15's run-to-run last-bit variation is
  accepted by the judge. Previous score 1.014x (K5 only). Table in LEDGER.md.
- The K15 blind verifier never wrote a verdict (cut off by the VM stop on 2026-11-18).
- Round of 2026-11-19 02:45-06:40 UTC on the VM (baseline e55ac58), as last read at 06:10 UTC:
  K16 and K17 verified with conditions, K17b worker done with its verifier running, K18
  partial, K14 rejected, K13 parked; see BACKLOG.md "Added 2026-11-19". None of it is in
  `patch.diff` and none adds speed at the four scored loads except the unfinished K18.
  The VM was found STOPPED at 07:15 UTC; that round's branches, patch files
  (patch-k16.diff, patch-k17.diff, patch-k17b.diff, patch-k16-k17.diff), ledger entries and
  notes are on its disk only. The VM's own BACKLOG / LEDGER / STATUS are newer than these
  copies for that round and must be merged by hand at the next sync, not overwritten.
- Deadline 2026-11-20 07:59 UTC. Today's scored run is used; one more becomes available at
  00:00 UTC on 2026-11-20.
