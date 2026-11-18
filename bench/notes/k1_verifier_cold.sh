#!/usr/bin/env bash
# Cold/warm JIT build timing for the Marlin module, in a private cache dir inside the container.
# Same command bench/run runs, plus SGLANG_JIT_CACHE_DIR; bench.py takes /tmp/gpu.lock itself.
cd /home/blythboy/serving || exit 1
log=bench/notes/k1_verifier_cold.log
for t in k1 integration; do
  d=/tmp/k1v_jit_$t
  docker exec okc bash -lc "rm -rf $d && mkdir -p $d && cp -a /root/.cache/sglang/jit/. $d/ && rm -rf $d/sm90a/sgl_kernel_jit_moe_wna16_marlin_* && ls $d/sm90a"  >> $log 2>&1
  for phase in cold warm; do
    s=$(date +%s.%N)
    out=$(docker exec -e PYTHONDONTWRITEBYTECODE=1 -e SGLANG_JIT_CACHE_DIR=$d okc python /work/bench/bench.py marlin_experts --users 16 --tree wt/$t --check --no-time --json 2>&1 | tail -1)
    e=$(date +%s.%N)
    echo "$(date -u +%H:%M:%S) tree=$t phase=$phase wall_s=$(echo "$e - $s" | bc) out=$out" >> $log
  done
  docker exec okc bash -lc "cd $d/sm90a; for f in sgl_kernel_jit_moe_wna16_marlin_*/build-*/deps-*/; do echo \$f; cat \$f/.ninja_log; ls -la --time-style=full-iso \$f/..; done" >> $log 2>&1
done
echo COLD_DONE >> $log
