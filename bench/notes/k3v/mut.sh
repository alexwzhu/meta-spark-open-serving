#!/usr/bin/env bash
# Mutation runs on scratch COPIES of wt/k3/python (bench/notes/k3v/mut{A,B}); expected to FAIL the check where noted.
R=/home/blythboy/serving/bench/notes/verifier_k3_run.sh
$R mutA_oldclamp_ex_u1 attn_qk_kv_store_exhaustive 1 bench/notes/k3v/mutA --no-time
$R mutA_oldclamp_st_u1 attn_qk_kv_store 1 bench/notes/k3v/mutA --no-time
$R mutB_slot0_st_u1 attn_qk_kv_store 1 bench/notes/k3v/mutB --no-time
$R mutB_slot0_ex_u1 attn_qk_kv_store_exhaustive 1 bench/notes/k3v/mutB --no-time
