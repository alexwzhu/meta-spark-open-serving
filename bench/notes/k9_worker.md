# K9 worker notes (started 2026-11-18, after 3rd reboot)

- Inherited uncommitted diff in wt/k9 committed as WIP 8d69bae (metadata.py, +52/-38).
- Diff idea: grid = (batch, min(cdiv(max_seq_pages, block), 4096 // batch)); each program loops
  over every grid_cols-th column block of its row up to num_store_pages (live pages, or
  max_seq_pages when zero_tail). Grid depends only on static shapes -> CUDA-graph safe.
  For batch <= 4 at 131072 pages the grid is unchanged (1024 cols) -> expect no change at u1/u4.
- Raw results: bench/notes/k9_raw.jsonl (one JSON line per run), driver bench/notes/k9_rounds.sh (resumable).
