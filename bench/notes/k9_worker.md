# K9 worker notes (started 2026-11-18, after 3rd reboot)

- Inherited uncommitted diff in wt/k9 committed as WIP 8d69bae (metadata.py, +52/-38).
- Diff idea: grid = (batch, min(cdiv(max_seq_pages, block), 4096 // batch)); each program loops
  over every grid_cols-th column block of its row up to num_store_pages (live pages, or
  max_seq_pages when zero_tail). Grid depends only on static shapes -> CUDA-graph safe.
  For batch <= 4 at 131072 pages the grid is unchanged (1024 cols) -> expect no change at u1/u4.
- Raw results: bench/notes/k9_raw.jsonl (one JSON line per run), driver bench/notes/k9_rounds.sh (resumable).

## Run 1: inherited diff as-is (WIP 8d69bae, budget 4096 programs) vs integration 105cd0f
3 interleaved rounds, 96 runs, all rc=0, all bit_exact_eager/graph true (raw: k9_raw.jsonl).
Graph median of run medians, us (base -> k9):
- typical: u1 8.52->8.56 (-0.5%), u4 10.16->10.20 (-0.4%), u16 20.94->16.73 (+25.2%, 4.2us), u32 35.41->27.30 (+29.7%, 8.1us)
- short:   u1 8.38->8.37, u4 10.02->10.13 (-1.1%), u16 17.52->10.18 (+72%, 7.3us), u32 27.39->10.12 (+171%, 17.3us)
- long:    u1 9.32->9.30, u4 15.74->15.07 (+4.4%? k9 range 3.9%, grid identical at u4 so noise), u16 43.08->44.15 (-2.4%), u32 75.36->77.71 (-3.0%)  <-- REGRESSION, outside spread
- reuse (6 launches): u1 17.81->17.83, u4 32.20->32.45 (-0.8%), u16 74.21->69.69 (+6.5%), u32 129.07->115.53 (+11.7%)
Eager: u1/u4 about 0.3-1 us slower per launch (one more scalar arg), u16/u32 follow graph.
Next: try budget 8192 / 16384 on long+typical+short at u16/u32 to see if the long regression goes away.
- deliberate bug (zero_tail not cleared) on wt/k9: attn_decode_metadata_reuse u4 --check FAILS (bit_exact false eager+graph); single-call component passes (no zero_tail there). Restored.
- budget sweep in k9_budget.jsonl; kept 4096. Final commit 5a634bc (comment-only change vs timed 8d69bae). Final check pass below:
attn_decode_metadata u1 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata u4 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata u16 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata u32 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_short u1 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_short u4 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_short u16 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_short u32 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_long u1 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_long u4 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_long u16 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_long u32 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_reuse u1 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_reuse u4 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_reuse u16 "bit_exact_eager": true, "bit_exact_graph": true
attn_decode_metadata_reuse u32 "bit_exact_eager": true, "bit_exact_graph": true
- Ledger entry appended. Branch k9 head 5a634bc, one commit on 105cd0f. DONE.
