# K15 verifier notes (blind; started 2026-11-18 11:35 UTC)

k15 head e55ac58 (one commit on integration 63c7862). k15-nok1 head c652425.
Raw: verifier_k15_raw.jsonl (tagged lines), stderr: verifier_k15_stderr.log.
Scripts: verifier_k15_run.sh (one run, resumable by tag), verifier_k15_matrix*.sh.

## Git checks
- diff integration..k15: 1 file, +3/-1, muse_spark_fp4_moe.py: block rule divides by global_num_experts instead of num_local_experts.
- k15-nok1 = k15 + 2 revert commits; diff k15..k15-nok1 touches only moe_wna16_marlin.cuh and moe_wna16_marlin.py;
  it is byte-identical to reverse of (169c652^..2b96683) (sha of diff matches), and those 2 files equal stock 297e54f in nok1.
  Rule line in nok1 == k15 (global_num_experts). All 4 worktrees clean.

## Block size per shape (top-8, 256 global / 32 local)
stock/integration rule: tokens<3.6*block: 1..28->8, 29..57->16, 58..115->32, 116..172->48, 173+->64
k15 rule: tokens<28.8*block: 1..230->8, 231..460->16, 461..921->32, 922..1382->48, 1383+->64

## Round 1 (11:32-11:59 UTC), one run per tree
- --check on k15: PASS at marlin_experts u1,u4; moe_routed_experts u1,u4; marlin_moe_routed u1,u4; prefill u1 (512 tok, block 32 vs stock 64, still byte-equal).
  FAIL (expected, block changes): marlin_experts u16,u32; routed u16,u32; midbatch all; bigbatch all. prefill u4/u16/u32 fail on every tree incl. stock (stock irreproducible there).
- k15 eager != graph (not reproducible) where stock is: marlin_moe_routed u16,u32; bigbatch 176/208/224. nok1 same shapes.
- timing r1 graph int->k15: marlin_experts 147.1->147.5, 314->299, 619->373, 753->398; midbatch ~480->350; bigbatch ~748->395..465; prefill 512: 764->530; prefill >=2048 equal.
- Non-Marlin (7 components x 4 loads) on k15: all --check PASS (28/28).
- Canon round 1 (4 comps x 4 loads x 4 trees): every tree eager==graph; k15 hash == k15-nok1 hash at all 16; stock==integration at all 16;
  k15 == stock golden at prefill_canon 512/2048/8192/16384 and at routed u1,u4; differs at bigbatch_canon all 4, routed canon u16,u32.

## fp64 reference, round 1 (12:22-12:36 UTC)
```
me_fp64          u1  stock       f1 e b8  | 0.34760 0.42950 7.708 0.999700    29 | 0.34760 0.42660 3.102 0.999300 | 0.99450 0.26450 0.002141 0.02137 | 0.29590 4.87900 0.006926 | 8deb107ba93f09f0 order_chk=1.164e-09
me_fp64          u1  k15         f1 e b8  | 0.34760 0.42950 7.708 0.999700    29 | 0.34760 0.42660 3.102 0.999300 | 0.99450 0.26450 0.002141 0.02137 | 0.29590 4.87900 0.006926 | 8deb107ba93f09f0 order_chk=1.164e-09
me_fp64          u1  integration f1 e b8  | 0.34760 0.42950 7.708 0.999700    29 | 0.34760 0.42660 3.102 0.999300 | 0.99450 0.26450 0.002141 0.02137 | 0.29590 4.87900 0.006926 | 8deb107ba93f09f0 order_chk=1.164e-09
me_fp64          u1  k15-nok1    f1 e b8  | 0.34760 0.42950 7.708 0.999700    29 | 0.34760 0.42660 3.102 0.999300 | 0.99450 0.26450 0.002141 0.02137 | 0.29590 4.87900 0.006926 | 8deb107ba93f09f0 order_chk=1.164e-09
me_fp64          u4  stock       f1 e b16 | 0.34720 0.42980 22.810 0.999800    61 | 0.34850 0.47760 78.210 0.999300 | 0.99560 0.26620 0.002003 0.01703 | 0.29050 6.45200 0.006556 | d4b79d22a17f5369 order_chk=2.08e-10
me_fp64          u4  k15         f1 e b8  | 0.34720 0.42980 22.810 0.999800    61 | 0.34850 0.47760 78.210 0.999300 | 0.99560 0.26620 0.002003 0.01703 | 0.29050 6.45200 0.006556 | d4b79d22a17f5369 order_chk=2.08e-10
me_fp64          u4  integration f1 e b16 | 0.34720 0.42980 22.810 0.999800    61 | 0.34850 0.47760 78.210 0.999300 | 0.99560 0.26620 0.002003 0.01703 | 0.29050 6.45200 0.006556 | d4b79d22a17f5369 order_chk=2.08e-10
me_fp64          u4  k15-nok1    f1 e b8  | 0.34720 0.42980 22.810 0.999800    61 | 0.34850 0.47760 78.210 0.999300 | 0.99560 0.26620 0.002003 0.01703 | 0.29050 6.45200 0.006556 | d4b79d22a17f5369 order_chk=2.08e-10
me_fp64          u16 stock       f1 e b48 | 0.34890 0.43240 32.520 0.999800   257 | 0.34950 0.83840 484.500 0.999300 | 0.98880 0.29420 0.002043 0.03009 | 0.29240 7.12000 0.006565 | a08f380a0e08b5cb order_chk=1.276e-09
me_fp64          u16 k15         f1 e b8  | 0.34890 0.43250 32.520 0.999800   263 | 0.34910 0.61600 239.000 0.999300 | 0.98780 0.29600 0.002046 0.03009 | 0.29240 7.11700 0.006565 | cc327f4e8bcfe1ee order_chk=1.276e-09
me_fp64          u16 integration f1 e b48 | 0.34890 0.43240 32.520 0.999800   257 | 0.34950 0.83840 484.500 0.999300 | 0.98880 0.29420 0.002043 0.03009 | 0.29240 7.12000 0.006565 | a08f380a0e08b5cb order_chk=1.276e-09
me_fp64          u16 k15-nok1    f1 e b8  | 0.34890 0.43250 32.520 0.999800   263 | 0.34910 0.61600 239.000 0.999300 | 0.98780 0.29600 0.002046 0.03009 | 0.29240 7.11700 0.006565 | cc327f4e8bcfe1ee order_chk=1.276e-09
me_fp64          u32 stock       f1 e b64 | 0.34820 0.42940 17.610 0.999800   476 | 0.34820 0.43660 82.450 0.999300 | 0.98850 0.27860 0.002016 0.0277 | 0.29140 8.73100 0.00646 | 0a67fe47d6dcb761 order_chk=4.8e-09
me_fp64          u32 k15         f1 e b16 | 0.34820 0.42940 17.610 0.999800   482 | 0.34810 0.42880 11.700 0.999300 | 0.98730 0.28130 0.00202 0.0277 | 0.29140 8.73100 0.00646 | 4322beb4f91d232e order_chk=4.8e-09
me_fp64          u32 integration f1 e b64 | 0.34820 0.42940 17.610 0.999800   476 | 0.34820 0.43660 82.450 0.999300 | 0.98850 0.27860 0.002016 0.0277 | 0.29140 8.73100 0.00646 | 0a67fe47d6dcb761 order_chk=4.8e-09
me_fp64          u32 k15-nok1    f1 e b16 | 0.34820 0.42940 17.610 0.999800   482 | 0.34810 0.42880 11.700 0.999300 | 0.98730 0.28130 0.00202 0.0277 | 0.29140 8.73100 0.00646 | 4322beb4f91d232e order_chk=4.8e-09
me_midbatch_fp64 u1  stock       f1 e b32 | 0.34860 0.47560 135.700 0.999700   139 | 0.34680 0.43320 38.130 0.999300 | 0.98710 0.45360 0.001933 0.02453 | 0.29310 7.29300 0.00619 | fae5f42980347a5d order_chk=5.873e-10
me_midbatch_fp64 u1  k15         f1 e b8  | 0.34870 0.48990 135.700 0.999800   130 | 0.34680 0.43360 33.630 0.999300 | 0.98830 0.44700 0.001929 0.02453 | 0.29310 7.29200 0.00619 | cbc1255b73154d83 order_chk=5.873e-10
me_midbatch_fp64 u1  integration f1 e b32 | 0.34860 0.47560 135.700 0.999700   139 | 0.34680 0.43320 38.130 0.999300 | 0.98710 0.45360 0.001933 0.02453 | 0.29310 7.29300 0.00619 | fae5f42980347a5d order_chk=5.873e-10
me_midbatch_fp64 u1  k15-nok1    f1 e b8  | 0.34870 0.48990 135.700 0.999800   130 | 0.34680 0.43360 33.630 0.999300 | 0.98830 0.44700 0.001929 0.02453 | 0.29310 7.29200 0.00619 | cbc1255b73154d83 order_chk=5.873e-10
me_midbatch_fp64 u4  stock       f1 e b32 | 0.34790 0.44060 83.620 0.999700   189 | 0.34720 0.44240 66.540 0.999300 | 0.98680 0.30110 0.002041 0.02717 | 0.28990 8.15300 0.00656 | c4a33a04d2964405 order_chk=5.78e-09
me_midbatch_fp64 u4  k15         f1 e b8  | 0.34790 0.44120 83.620 0.999700   182 | 0.34710 0.44200 66.540 0.999400 | 0.98820 0.29570 0.002038 0.02717 | 0.29000 8.15400 0.00656 | 115d292bd2cd078f order_chk=5.78e-09
me_midbatch_fp64 u4  integration f1 e b32 | 0.34790 0.44060 83.620 0.999700   189 | 0.34720 0.44240 66.540 0.999300 | 0.98680 0.30110 0.002041 0.02717 | 0.28990 8.15300 0.00656 | c4a33a04d2964405 order_chk=5.78e-09
me_midbatch_fp64 u4  k15-nok1    f1 e b8  | 0.34790 0.44120 83.620 0.999700   182 | 0.34710 0.44200 66.540 0.999400 | 0.98820 0.29570 0.002038 0.02717 | 0.29000 8.15400 0.00656 | 115d292bd2cd078f order_chk=5.78e-09
me_midbatch_fp64 u16 stock       f1 e b32 | 0.34810 0.42980 20.780 0.999700   194 | 0.34680 0.43180 35.310 0.999200 | 0.98390 0.30750 0.002039 0.0292 | 0.29300 8.21900 0.00645 | 66a0c0b54f26ec04 order_chk=5.26e-10
me_midbatch_fp64 u16 k15         f1 e b8  | 0.34820 0.42990 20.780 0.999700   188 | 0.34730 0.50430 157.400 0.999300 | 0.98290 0.30950 0.002041 0.0292 | 0.29300 8.21900 0.00645 | 415eb5a6d4352e2a order_chk=5.26e-10
me_midbatch_fp64 u16 integration f1 e b32 | 0.34810 0.42980 20.780 0.999700   194 | 0.34680 0.43180 35.310 0.999200 | 0.98390 0.30750 0.002039 0.0292 | 0.29300 8.21900 0.00645 | 66a0c0b54f26ec04 order_chk=5.26e-10
me_midbatch_fp64 u16 k15-nok1    f1 e b8  | 0.34820 0.42990 20.780 0.999700   188 | 0.34730 0.50430 157.400 0.999300 | 0.98290 0.30950 0.002041 0.0292 | 0.29300 8.21900 0.00645 | 415eb5a6d4352e2a order_chk=5.26e-10
me_midbatch_fp64 u32 stock       f1 e b32 | 0.34860 0.43370 55.160 0.999700   213 | 0.34730 0.43220 38.130 0.999300 | 0.98870 0.27610 0.002016 0.03175 | 0.29210 6.30400 0.006476 | 50625bc04772ee79 order_chk=1.31e-09
me_midbatch_fp64 u32 k15         f1 e b8  | 0.34860 0.43370 55.160 0.999800   201 | 0.34730 0.43010 27.630 0.999300 | 0.98920 0.27410 0.002015 0.03175 | 0.29200 6.30400 0.006476 | 640b51aa685b5172 order_chk=1.31e-09
me_midbatch_fp64 u32 integration f1 e b32 | 0.34860 0.43370 55.160 0.999700   213 | 0.34730 0.43220 38.130 0.999300 | 0.98870 0.27610 0.002016 0.03175 | 0.29210 6.30400 0.006476 | 50625bc04772ee79 order_chk=1.31e-09
me_midbatch_fp64 u32 k15-nok1    f1 e b8  | 0.34860 0.43370 55.160 0.999800   201 | 0.34730 0.43010 27.630 0.999300 | 0.98920 0.27410 0.002015 0.03175 | 0.29200 6.30400 0.006476 | 640b51aa685b5172 order_chk=1.31e-09
```
graph rows equal eager rows on all of these: 32 graph rows

## block sweep on stock (9 samples per shape: base + 8 resamples), paired k15-rule block minus stock-rule block
```

== marlin_experts 8 tokens: stock block 8, k15 block 8; 9 samples; g1 n=98304
   repro distinct_in_5 / spanning experts per block (base sample): b8:1/0 b16:1/0 b32:1/0 b48:1/0 b64:1/0
   repro distinct_in_5 max over resamples: b8:1(span max 0) b16:1(span max 0) b32:1(span max 0) b48:1(span max 0) b64:1(span max 0)
   gemm1    .n_not_kernel_model     means b8:20.2222 b16:20.2222 b32:21 b48:21 b64:21 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 20.2222..21
   gemm1    .rms_ulp_err            means b8:0.429233 b16:0.429233 b32:0.4294 b48:0.4294 b64:0.4294 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.429233..0.4294
   gemm1    .mean_ulp_err           means b8:0.347922 b16:0.347922 b32:0.347922 b48:0.347922 b64:0.347922 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.347922..0.347922
   gemm2    .n_not_kernel_model     means b8:23.6667 b16:23.6667 b32:25.3333 b48:25.3333 b64:25.3333 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 23.6667..25.3333
   gemm2    .rms_ulp_err            means b8:0.4301 b16:0.4301 b32:0.428278 b48:0.428278 b64:0.428278 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.428278..0.4301
   final_vs_.frac_correctly_rounded means b8:0.991078 b16:0.991078 b32:0.989356 b48:0.989356 b64:0.989356 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.989356..0.991078
   final_vs_.mean_ulp_err           means b8:0.276689 b16:0.276689 b32:0.2804 b48:0.2804 b64:0.2804 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.276689..0.2804
   final_vs_.rms_err                means b8:0.00216844 b16:0.00216844 b32:0.00217467 b48:0.00217467 b64:0.00217467 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.00216844..0.00217467
   final_vs_.mean_ulp_err           means b8:6.145 b16:6.145 b32:6.14467 b48:6.14467 b64:6.14467 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 6.14467..6.145
   final_vs_.rms_err                means b8:0.007003 b16:0.007003 b32:0.00700356 b48:0.00700356 b64:0.00700356 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.007003..0.00700356

== marlin_experts 32 tokens: stock block 16, k15 block 8; 9 samples; g1 n=294912
   repro distinct_in_5 / spanning experts per block (base sample): b8:1/0 b16:1/0 b32:1/0 b48:1/0 b64:1/0
   repro distinct_in_5 max over resamples: b8:1(span max 0) b16:1(span max 0) b32:1(span max 0) b48:1(span max 0) b64:1(span max 0)
   gemm1    .n_not_kernel_model     means b8:66.1111 b16:66.1111 b32:67 b48:67 b64:67 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 66.1111..67
   gemm1    .rms_ulp_err            means b8:0.429078 b16:0.429078 b32:0.429133 b48:0.429133 b64:0.429133 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.429078..0.429133
   gemm1    .mean_ulp_err           means b8:0.3473 b16:0.3473 b32:0.347311 b48:0.347311 b64:0.347311 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.3473..0.347311
   gemm2    .n_not_kernel_model     means b8:88.7778 b16:88.7778 b32:93.1111 b48:93.1111 b64:93.1111 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 88.7778..93.1111
   gemm2    .rms_ulp_err            means b8:0.4496 b16:0.4496 b32:0.441711 b48:0.441711 b64:0.441711 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.441711..0.4496
   final_vs_.frac_correctly_rounded means b8:0.985378 b16:0.985378 b32:0.985078 b48:0.985078 b64:0.985078 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.985078..0.985378
   final_vs_.mean_ulp_err           means b8:0.300533 b16:0.300533 b32:1.07352 b48:1.07352 b64:1.07352 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.300533..1.07352
   final_vs_.rms_err                means b8:0.00206567 b16:0.00206567 b32:0.00206856 b48:0.00206856 b64:0.00206856 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.00206567..0.00206856
   final_vs_.mean_ulp_err           means b8:9.27733 b16:9.27733 b32:9.27767 b48:9.27767 b64:9.27767 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 9.27733..9.27767
   final_vs_.rms_err                means b8:0.00663956 b16:0.00663956 b32:0.00663967 b48:0.00663967 b64:0.00663967 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.00663956..0.00663967

== marlin_experts 128 tokens: stock block 48, k15 block 8; 9 samples; g1 n=1081344
   repro distinct_in_5 / spanning experts per block (base sample): b8:1/0 b16:1/0 b32:1/0 b48:1/0 b64:1/0
   repro distinct_in_5 max over resamples: b8:2(span max 2) b16:1(span max 0) b32:1(span max 0) b48:1(span max 0) b64:1(span max 0)
   gemm1    .n_not_kernel_model     means b8:264.556 b16:263.444 b32:272.556 b48:272.556 b64:272.556 | k15-stock paired: mean -8 sd 8.47 t -2.83 (+2/-7) rel -2.935% | spread over blocks 263.444..272.556
   gemm1    .rms_ulp_err            means b8:0.453078 b16:0.4532 b32:0.453167 b48:0.453167 b64:0.453167 | k15-stock paired: mean -8.889e-05 sd 0.000145 t -1.84 (+1/-4) rel -0.020% | spread over blocks 0.453078..0.4532
   gemm1    .mean_ulp_err           means b8:0.348433 b16:0.348433 b32:0.348444 b48:0.348444 b64:0.348444 | k15-stock paired: mean -1.111e-05 sd 3.33e-05 t -1.00 (+0/-1) rel -0.003% | spread over blocks 0.348433..0.348444
   gemm2    .n_not_kernel_model     means b8:368.778 b16:367.889 b32:382.556 b48:382.556 b64:382.556 | k15-stock paired: mean -13.78 sd 15.7 t -2.64 (+1/-8) rel -3.602% | spread over blocks 367.889..382.556
   gemm2    .rms_ulp_err            means b8:0.540789 b16:0.543544 b32:0.607344 b48:0.607344 b64:0.607344 | k15-stock paired: mean -0.06656 sd 0.139 t -1.43 (+4/-5) rel -10.958% | spread over blocks 0.540789..0.607344
   final_vs_.frac_correctly_rounded means b8:0.986878 b16:0.987033 b32:0.986822 b48:0.986822 b64:0.986822 | k15-stock paired: mean +5.556e-05 sd 0.00145 t +0.11 (+5/-4) rel +0.006% | spread over blocks 0.986822..0.987033
   final_vs_.mean_ulp_err           means b8:0.292544 b16:0.292144 b32:0.292144 b48:0.292144 b64:0.292144 | k15-stock paired: mean +0.0004 sd 0.00394 t +0.30 (+5/-4) rel +0.137% | spread over blocks 0.292144..0.292544
   final_vs_.rms_err                means b8:0.00205967 b16:0.00205989 b32:0.00206078 b48:0.00206078 b64:0.00206078 | k15-stock paired: mean -1.111e-06 sd 4.96e-06 t -0.67 (+4/-5) rel -0.054% | spread over blocks 0.00205967..0.00206078
   final_vs_.mean_ulp_err           means b8:9.547 b16:9.54678 b32:9.54711 b48:9.54711 b64:9.54711 | k15-stock paired: mean -0.0001111 sd 0.00136 t -0.24 (+2/-2) rel -0.001% | spread over blocks 9.54678..9.54711
   final_vs_.rms_err                means b8:0.00660711 b16:0.00660733 b32:0.00660756 b48:0.00660756 b64:0.00660756 | k15-stock paired: mean -4.444e-07 sd 7.26e-07 t -1.84 (+0/-3) rel -0.007% | spread over blocks 0.00660711..0.00660756

== marlin_experts 256 tokens: stock block 64, k15 block 16; 9 samples; g1 n=2023424
   repro distinct_in_5 / spanning experts per block (base sample): b8:5/11 b16:1/0 b32:1/0 b48:1/0 b64:1/0
   repro distinct_in_5 max over resamples: b8:5(span max 16) b16:1(span max 0) b32:1(span max 0) b48:1(span max 0) b64:1(span max 0)
   gemm1    .n_not_kernel_model     means b8:475.778 b16:473 b32:483.222 b48:483.222 b64:483.222 | k15-stock paired: mean -10.22 sd 7.93 t -3.87 (+1/-7) rel -2.115% | spread over blocks 473..483.222
   gemm1    .rms_ulp_err            means b8:0.495122 b16:0.499567 b32:0.499489 b48:0.499489 b64:0.499489 | k15-stock paired: mean +7.778e-05 sd 8.33e-05 t +2.80 (+5/-0) rel +0.016% | spread over blocks 0.495122..0.499567
   gemm1    .mean_ulp_err           means b8:0.348367 b16:0.348378 b32:0.348378 b48:0.348378 b64:0.348378 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.348367..0.348378
   gemm2    .n_not_kernel_model     means b8:690.111 b16:670.111 b32:692.889 b48:692.889 b64:692.889 | k15-stock paired: mean -22.78 sd 18.7 t -3.66 (+1/-8) rel -3.287% | spread over blocks 670.111..692.889
   gemm2    .rms_ulp_err            means b8:0.5046 b16:0.601111 b32:0.597822 b48:0.597822 b64:0.597822 | k15-stock paired: mean +0.003289 sd 0.0565 t +0.17 (+2/-6) rel +0.550% | spread over blocks 0.5046..0.601111
   final_vs_.frac_correctly_rounded means b8:0.988378 b16:0.9882 b32:0.988256 b48:0.988256 b64:0.988256 | k15-stock paired: mean -5.556e-05 sd 0.000598 t -0.28 (+4/-5) rel -0.006% | spread over blocks 0.9882..0.988378
   final_vs_.mean_ulp_err           means b8:0.315622 b16:0.316333 b32:0.316144 b48:0.316144 b64:0.316144 | k15-stock paired: mean +0.0001889 sd 0.0018 t +0.32 (+5/-4) rel +0.060% | spread over blocks 0.315622..0.316333
   final_vs_.rms_err                means b8:0.002008 b16:0.00200889 b32:0.00200867 b48:0.00200867 b64:0.00200867 | k15-stock paired: mean +2.222e-07 sd 1.92e-06 t +0.35 (+4/-5) rel +0.011% | spread over blocks 0.002008..0.00200889
   final_vs_.mean_ulp_err           means b8:10.6009 b16:10.6 b32:10.6007 b48:10.6007 b64:10.6007 | k15-stock paired: mean -0.0006667 sd 0.00122 t -1.63 (+1/-4) rel -0.006% | spread over blocks 10.6..10.6009
   final_vs_.rms_err                means b8:0.00643767 b16:0.00643778 b32:0.00643767 b48:0.00643767 b64:0.00643767 | k15-stock paired: mean +1.111e-07 sd 3.33e-07 t +1.00 (+1/-0) rel +0.002% | spread over blocks 0.00643767..0.00643778

== marlin_experts_midbatch 64 tokens: stock block 32, k15 block 8; 9 samples; g1 n=532480
   repro distinct_in_5 / spanning experts per block (base sample): b8:1/0 b16:1/0 b32:1/0 b48:1/0 b64:1/0
   repro distinct_in_5 max over resamples: b8:1(span max 0) b16:1(span max 0) b32:1(span max 0) b48:1(span max 0) b64:1(span max 0)
   gemm1    .n_not_kernel_model     means b8:126.778 b16:126.778 b32:128.444 b48:128.444 b64:128.444 | k15-stock paired: mean -1.667 sd 4.53 t -1.10 (+4/-5) rel -1.298% | spread over blocks 126.778..128.444
   gemm1    .rms_ulp_err            means b8:0.436189 b16:0.436189 b32:0.434589 b48:0.434589 b64:0.434589 | k15-stock paired: mean +0.0016 sd 0.00476 t +1.01 (+2/-0) rel +0.368% | spread over blocks 0.434589..0.436189
   gemm1    .mean_ulp_err           means b8:0.348256 b16:0.348256 b32:0.348244 b48:0.348244 b64:0.348244 | k15-stock paired: mean +1.111e-05 sd 3.33e-05 t +1.00 (+1/-0) rel +0.003% | spread over blocks 0.348244..0.348256
   gemm2    .n_not_kernel_model     means b8:170.333 b16:170.333 b32:181.333 b48:181.333 b64:181.333 | k15-stock paired: mean -11 sd 13.4 t -2.46 (+2/-6) rel -6.066% | spread over blocks 170.333..181.333
   gemm2    .rms_ulp_err            means b8:0.452389 b16:0.452389 b32:0.445822 b48:0.445822 b64:0.445822 | k15-stock paired: mean +0.006567 sd 0.0168 t +1.17 (+5/-3) rel +1.473% | spread over blocks 0.445822..0.452389
   final_vs_.frac_correctly_rounded means b8:0.988689 b16:0.988689 b32:0.988178 b48:0.988178 b64:0.988178 | k15-stock paired: mean +0.0005111 sd 0.00154 t +1.00 (+6/-3) rel +0.052% | spread over blocks 0.988178..0.988689
   final_vs_.mean_ulp_err           means b8:0.303711 b16:0.303711 b32:0.312689 b48:0.312689 b64:0.312689 | k15-stock paired: mean -0.008978 sd 0.0301 t -0.90 (+3/-6) rel -2.871% | spread over blocks 0.303711..0.312689
   final_vs_.rms_err                means b8:0.00203956 b16:0.00203956 b32:0.002041 b48:0.002041 b64:0.002041 | k15-stock paired: mean -1.444e-06 sd 5.22e-06 t -0.83 (+3/-5) rel -0.071% | spread over blocks 0.00203956..0.002041
   final_vs_.mean_ulp_err           means b8:11.9326 b16:11.9326 b32:11.9323 b48:11.9323 b64:11.9323 | k15-stock paired: mean +0.0002222 sd 0.00179 t +0.37 (+2/-3) rel +0.002% | spread over blocks 11.9323..11.9326
   final_vs_.rms_err                means b8:0.00654611 b16:0.00654611 b32:0.00654611 b48:0.00654611 b64:0.00654611 | k15-stock paired: mean -9.637e-20 sd 7.07e-07 t -0.00 (+2/-2) rel -0.000% | spread over blocks 0.00654611..0.00654611

== marlin_experts_midbatch 80 tokens: stock block 32, k15 block 8; 9 samples; g1 n=679936
   repro distinct_in_5 / spanning experts per block (base sample): b8:1/0 b16:1/0 b32:1/0 b48:1/0 b64:1/0
   repro distinct_in_5 max over resamples: b8:1(span max 0) b16:1(span max 0) b32:1(span max 0) b48:1(span max 0) b64:1(span max 0)
   gemm1    .n_not_kernel_model     means b8:159.667 b16:159.667 b32:162.889 b48:162.889 b64:162.889 | k15-stock paired: mean -3.222 sd 4.97 t -1.95 (+2/-6) rel -1.978% | spread over blocks 159.667..162.889
   gemm1    .rms_ulp_err            means b8:0.431222 b16:0.431222 b32:0.4311 b48:0.4311 b64:0.4311 | k15-stock paired: mean +0.0001222 sd 0.000349 t +1.05 (+3/-2) rel +0.028% | spread over blocks 0.4311..0.431222
   gemm1    .mean_ulp_err           means b8:0.348156 b16:0.348156 b32:0.348144 b48:0.348144 b64:0.348144 | k15-stock paired: mean +1.111e-05 sd 3.33e-05 t +1.00 (+1/-0) rel +0.003% | spread over blocks 0.348144..0.348156
   gemm2    .n_not_kernel_model     means b8:225.222 b16:225.222 b32:236 b48:236 b64:236 | k15-stock paired: mean -10.78 sd 12.8 t -2.53 (+2/-7) rel -4.567% | spread over blocks 225.222..236
   gemm2    .rms_ulp_err            means b8:0.473989 b16:0.473989 b32:0.457022 b48:0.457022 b64:0.457022 | k15-stock paired: mean +0.01697 sd 0.0439 t +1.16 (+6/-3) rel +3.712% | spread over blocks 0.457022..0.473989
   final_vs_.frac_correctly_rounded means b8:0.989689 b16:0.989689 b32:0.9891 b48:0.9891 b64:0.9891 | k15-stock paired: mean +0.0005889 sd 0.00107 t +1.64 (+7/-2) rel +0.060% | spread over blocks 0.9891..0.989689
   final_vs_.mean_ulp_err           means b8:0.286456 b16:0.286456 b32:0.290767 b48:0.290767 b64:0.290767 | k15-stock paired: mean -0.004311 sd 0.00728 t -1.78 (+3/-6) rel -1.483% | spread over blocks 0.286456..0.290767
   final_vs_.rms_err                means b8:0.00203022 b16:0.00203022 b32:0.00203244 b48:0.00203244 b64:0.00203244 | k15-stock paired: mean -2.222e-06 sd 4.18e-06 t -1.60 (+1/-7) rel -0.109% | spread over blocks 0.00203022..0.00203244
   final_vs_.mean_ulp_err           means b8:10.7766 b16:10.7766 b32:10.7793 b48:10.7793 b64:10.7793 | k15-stock paired: mean -0.002778 sd 0.00578 t -1.44 (+2/-4) rel -0.026% | spread over blocks 10.7766..10.7793
   final_vs_.rms_err                means b8:0.00654989 b16:0.00654989 b32:0.00654944 b48:0.00654944 b64:0.00654944 | k15-stock paired: mean +4.444e-07 sd 8.82e-07 t +1.51 (+4/-1) rel +0.007% | spread over blocks 0.00654944..0.00654989

== marlin_experts_midbatch 96 tokens: stock block 32, k15 block 8; 9 samples; g1 n=729088
   repro distinct_in_5 / spanning experts per block (base sample): b8:1/0 b16:1/0 b32:1/0 b48:1/0 b64:1/0
   repro distinct_in_5 max over resamples: b8:2(span max 1) b16:1(span max 0) b32:1(span max 0) b48:1(span max 0) b64:1(span max 0)
   gemm1    .n_not_kernel_model     means b8:208.333 b16:208.111 b32:211 b48:211 b64:211 | k15-stock paired: mean -2.667 sd 7.38 t -1.08 (+3/-6) rel -1.264% | spread over blocks 208.111..211
   gemm1    .rms_ulp_err            means b8:0.44 b16:0.439933 b32:0.439967 b48:0.439967 b64:0.439967 | k15-stock paired: mean +3.333e-05 sd 0.000158 t +0.63 (+2/-1) rel +0.008% | spread over blocks 0.439933..0.44
   gemm1    .mean_ulp_err           means b8:0.348267 b16:0.348256 b32:0.348256 b48:0.348256 b64:0.348256 | k15-stock paired: mean +1.111e-05 sd 3.33e-05 t +1.00 (+1/-0) rel +0.003% | spread over blocks 0.348256..0.348267
   gemm2    .n_not_kernel_model     means b8:266.111 b16:265.778 b32:275.667 b48:275.667 b64:275.667 | k15-stock paired: mean -9.556 sd 8.73 t -3.28 (+1/-8) rel -3.466% | spread over blocks 265.778..275.667
   gemm2    .rms_ulp_err            means b8:0.531911 b16:0.531867 b32:0.545033 b48:0.545033 b64:0.545033 | k15-stock paired: mean -0.01312 sd 0.0736 t -0.53 (+7/-2) rel -2.408% | spread over blocks 0.531867..0.545033
   final_vs_.frac_correctly_rounded means b8:0.9884 b16:0.9887 b32:0.988444 b48:0.988444 b64:0.988444 | k15-stock paired: mean -4.444e-05 sd 0.000883 t -0.15 (+4/-4) rel -0.004% | spread over blocks 0.9884..0.9887
   final_vs_.mean_ulp_err           means b8:0.303211 b16:0.301911 b32:0.305311 b48:0.305311 b64:0.305311 | k15-stock paired: mean -0.0021 sd 0.0074 t -0.85 (+5/-4) rel -0.688% | spread over blocks 0.301911..0.305311
   final_vs_.rms_err                means b8:0.00205322 b16:0.00205256 b32:0.00205333 b48:0.00205333 b64:0.00205333 | k15-stock paired: mean -1.111e-07 sd 3.55e-06 t -0.09 (+4/-3) rel -0.005% | spread over blocks 0.00205256..0.00205333
   final_vs_.mean_ulp_err           means b8:7.49522 b16:7.49533 b32:7.49522 b48:7.49522 b64:7.49522 | k15-stock paired: mean +0 sd 0.00112 t +0.00 (+2/-2) rel +0.000% | spread over blocks 7.49522..7.49533
   final_vs_.rms_err                means b8:0.00659033 b16:0.00659033 b32:0.00659022 b48:0.00659022 b64:0.00659022 | k15-stock paired: mean +1.111e-07 sd 3.33e-07 t +1.00 (+1/-0) rel +0.002% | spread over blocks 0.00659022..0.00659033

== marlin_experts_midbatch 112 tokens: stock block 32, k15 block 8; 9 samples; g1 n=835584
   repro distinct_in_5 / spanning experts per block (base sample): b8:1/0 b16:1/0 b32:1/0 b48:1/0 b64:1/0
   repro distinct_in_5 max over resamples: b8:3(span max 2) b16:1(span max 0) b32:1(span max 0) b48:1(span max 0) b64:1(span max 0)
   gemm1    .n_not_kernel_model     means b8:228.444 b16:226.222 b32:233.111 b48:233.111 b64:233.111 | k15-stock paired: mean -4.667 sd 9.62 t -1.46 (+3/-6) rel -2.002% | spread over blocks 226.222..233.111
   gemm1    .rms_ulp_err            means b8:0.444511 b16:0.444444 b32:0.444778 b48:0.444778 b64:0.444778 | k15-stock paired: mean -0.0002667 sd 0.000953 t -0.84 (+3/-1) rel -0.060% | spread over blocks 0.444444..0.444778
   gemm1    .mean_ulp_err           means b8:0.348367 b16:0.348356 b32:0.348367 b48:0.348367 b64:0.348367 | k15-stock paired: mean +0 sd 0 t +nan (+0/-0) rel +0.000% | spread over blocks 0.348356..0.348367
   gemm2    .n_not_kernel_model     means b8:306.778 b16:312.667 b32:319.556 b48:319.556 b64:319.556 | k15-stock paired: mean -12.78 sd 13.4 t -2.85 (+2/-7) rel -3.999% | spread over blocks 306.778..319.556
   gemm2    .rms_ulp_err            means b8:0.559633 b16:0.558722 b32:0.578656 b48:0.578656 b64:0.578656 | k15-stock paired: mean -0.01902 sd 0.0521 t -1.09 (+3/-4) rel -3.287% | spread over blocks 0.558722..0.578656
   final_vs_.frac_correctly_rounded means b8:0.988211 b16:0.988544 b32:0.988544 b48:0.988544 b64:0.988544 | k15-stock paired: mean -0.0003333 sd 0.00159 t -0.63 (+5/-4) rel -0.034% | spread over blocks 0.988211..0.988544
   final_vs_.mean_ulp_err           means b8:0.299733 b16:0.297644 b32:0.292533 b48:0.292533 b64:0.292533 | k15-stock paired: mean +0.0072 sd 0.0142 t +1.52 (+4/-5) rel +2.461% | spread over blocks 0.292533..0.299733
   final_vs_.rms_err                means b8:0.00204267 b16:0.00204056 b32:0.00204144 b48:0.00204144 b64:0.00204144 | k15-stock paired: mean +1.222e-06 sd 7.73e-06 t +0.47 (+4/-5) rel +0.060% | spread over blocks 0.00204056..0.00204267
   final_vs_.mean_ulp_err           means b8:6.724 b16:6.72444 b32:6.71267 b48:6.71267 b64:6.71267 | k15-stock paired: mean +0.01133 sd 0.0256 t +1.33 (+4/-1) rel +0.169% | spread over blocks 6.71267..6.72444
   final_vs_.rms_err                means b8:0.00655567 b16:0.00655544 b32:0.00655556 b48:0.00655556 b64:0.00655556 | k15-stock paired: mean +1.111e-07 sd 9.28e-07 t +0.36 (+2/-2) rel +0.002% | spread over blocks 0.00655544..0.00655567
```
