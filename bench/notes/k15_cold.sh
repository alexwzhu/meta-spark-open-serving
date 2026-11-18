#!/usr/bin/env bash
# Cold/warm JIT build of the Marlin module in private cache dirs inside the container (method of k1_verifier_cold.sh).
# bench.py takes /tmp/gpu.lock itself. Dir A: k15 cold, k15 warm, integration (expect cache hit = same build key).
# Dir B: integration cold.
cd /home/blythboy/serving || exit 1
log=bench/notes/k15_cold.log
run() { # dir tree phase
  s=$(date +%s.%N)
  out=$(docker exec -e PYTHONDONTWRITEBYTECODE=1 -e SGLANG_JIT_CACHE_DIR=$1 okc python /work/bench/bench.py marlin_experts --users 1 --tree wt/$2 --check --no-time --json 2>&1 | tail -1)
  e=$(date +%s.%N)
  echo "$(date -u +%H:%M:%S) dir=$1 tree=$2 phase=$3 wall_s=$(echo "$e - $s" | bc) out=$out" >> $log
}
dump() { docker exec okc bash -lc "cd $1/sm90a; for f in sgl_kernel_jit_moe_wna16_marlin_*/build-*/deps-*/; do echo \$f; cat \$f/.ninja_log; ls -la --time-style=full-iso \$f \$f/..; done" >> $log 2>&1; }
for d in /tmp/k15_jit_a /tmp/k15_jit_b; do
  docker exec okc bash -lc "rm -rf $d && mkdir -p $d && cp -a /root/.cache/sglang/jit/. $d/ && rm -rf $d/sm90a/sgl_kernel_jit_moe_wna16_marlin_* && ls $d/sm90a | wc -l" >> $log 2>&1
done
run /tmp/k15_jit_a k15 cold
run /tmp/k15_jit_a k15 warm
run /tmp/k15_jit_a integration same-dir-after-k15
dump /tmp/k15_jit_a
run /tmp/k15_jit_b integration cold
dump /tmp/k15_jit_b
echo COLD_DONE >> $log
