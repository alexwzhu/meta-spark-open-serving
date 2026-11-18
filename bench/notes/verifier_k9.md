# K9 verifier notes (blind; started 2026-11-18)

Trees: stock 297e54f, integration 105cd0f, k9 5a634bc (one commit on integration, all clean).
Diff: python/sglang/kernels/ops/attention/metadata.py only (+55/-38): `_fused_decode_metadata_kernel`
grid changes from (B, cdiv(max_seq_pages, block_cols)) to (B, min(that, max(1, 4096 // B)));
each program loops over every grid_cols-th column block up to num_store_pages.
metadata.py is identical in stock and integration.

Relevant components: attn_decode_metadata (typical), _short, _long, _reuse (long-then-short into the
same buffers; backend / paged zero_tail / plain 256-col variants). All return every written tensor
in full width with seeded stale prefill.

Raw results: bench/notes/verifier_k9_raw.jsonl (appended per run by verifier_k9_run.sh, resumable:
`nohup bench/notes/verifier_k9_run.sh 5 &`). Each round runs stock, integration, k9 back to back per
(component, load) with --check; order reversed on even rounds.

First run: stock attn_decode_metadata u1 --check: bit_exact eager+graph true, graph 8.46 us, eager 29.16 us.

## Reasoning (written while the matrix runs, before any timing was seen)

- Coverage equivalence: stock program (b, c) handles block c iff c*BC < num_live (or always, zero_tail,
  with store mask cols < max_seq_pages). New program (b, c), c < G, handles blocks c, c+G, c+2G, ... while
  block*BC < num_store_pages (num_live, or max_seq_pages under zero_tail). Union over c in [0, G) is every
  block k with k*BC < num_store_pages = the stock set; blocks are disjoint so no write overlaps; loop body
  is the stock body verbatim. Holds for any B, max_seq_pages, block_cols 128/256, seq_len 0..max (and
  negative: no block), G = 1 (B > 4096: one program walks the whole row).
- G >= 1 whenever the loop is reachable: max_seq_pages == 0 gives G = 0 but grid (1,1) and the kernel
  returns before the loop (step 0 never used). skip_page_table likewise. batch 0: grid (0, G), as stock (0, N).
- Lengths/prefix-sum block (pid 0,0) unchanged and always present.
- Triton 3.8.0 visit_For accepts a runtime tensor step (only negative constexpr special-cased).
- int32: col_start + G*BC < 2*max_seq_pages + BC, overflow only for max_seq_pages > 2^30 (stock's own
  `cols` arithmetic has the same order of limit).
- CUDA graph: grid and the grid_cols scalar come from max_seq_pages (python int), block_cols, and
  cache_seqlens_int32.shape[0]; all capture-time. seq_lens read on device at replay as before.
- Table width / max_seq_pages / page_table shape / cache_seqlens / cu_seqlens untouched: nothing feeding FA3
  num_splits or max_seqlen_k changes.
- Callers: flashattention_backend.py:483 (fa4 translated verify, zero_tail=True, v2p maps), :2967
  (_set_decode_page_metadata, benched), xpu_backend.py:1869 (max_seq_pages from metadata.max_seq_len_k).
  All get the same kernel; semantics identical by the argument above.
- For B <= 4 at width 131072/128 the grid is unchanged (min(1024, 4096//B) = 1024); B=16 -> 256 cols,
  B=32 -> 128 cols (each program walks up to 4 / 8 blocks).
- Bench limitation: outputs are written in place and the same inputs replayed, so bit_exact_graph cannot
  detect a replay that writes less than the eager call (buffers already hold the eager result).
  bit_exact_eager (first call into seeded stale buffers) is the strong check. Cannot be fixed without
  editing bench code.
- Constant 4096: a program budget, not a context or batch constant; comment says trade-off is measured but
  not on what hardware. 5-line comment block vs comment-style.md "one or two lines".

07:55 run script died at 136/240 lines (no reboot; killed along with my waiter task). Restarted with setsid; resumable, skips finished keys.
