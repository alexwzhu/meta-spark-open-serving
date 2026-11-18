# CPU-only: compile the fused QK-norm kernel to TTGIR for several BLOCK_M / HAS_KV_STORE and print the layouts
# feeding the RMS reduction. No GPU is touched (CUDA_VISIBLE_DEVICES is empty, explicit GPUTarget).
import os, sys, re
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, sys.argv[1] + "/python")
import torch, triton
from triton.compiler import ASTSource, compile as tcompile
from triton.backends.compiler import GPUTarget
import sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store as m
fn = m._qk_rms_norm_fwd_kernel
outdir = sys.argv[2]
names = fn.arg_names
def build(block_m, has_kv, fp8, qheads, kvheads):
    sig = {"QKV": "*bf16", "Q_OUT": "*fp8e4nv" if fp8 else "*bf16", "K_OUT": "*bf16", "POS": "*i64", "COS_SIN": "*fp32",
           "K_CACHE": "*fp8e4nv" if fp8 else "*bf16", "V_CACHE": "*fp8e4nv" if fp8 else "*bf16", "CACHE_LOC": "*i64",
           "eps": "fp32", "stride_qkv": "i32", "n_rows": "i32", "kv_capacity": "i32"}
    if not has_kv:
        sig["K_CACHE"] = sig["V_CACHE"] = sig["CACHE_LOC"] = "*bf16"
    consts = {"NUM_Q_HEADS": qheads, "NUM_KV_HEADS": kvheads, "D": 64, "BD": 64, "BLOCK_M": block_m, "HAS_ROPE": True,
              "HAS_KV_STORE": has_kv, "FP8_KV_STORE": fp8, "USE_PDL": False, "FP8_MAX": 448.0}
    src = ASTSource(fn, signature=sig, constexprs=consts)
    k = tcompile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4})
    return k
for qh, kvh in ((16, 2), (128, 16)):
    for block_m in (4, 8, 16):
        for has_kv, fp8 in ((False, False), (True, True)):
            tag = f"q{qh}_m{block_m}_kv{int(has_kv)}"
            try:
                k = build(block_m, has_kv, fp8, qh, kvh)
            except Exception as e:
                print(tag, "COMPILE ERROR", repr(e)[:400]); continue
            for ext in ("ttgir", "ptx", "llir"):
                open(f"{outdir}/{tag}.{ext}", "w").write(k.asm[ext])
            g = k.asm["ttgir"]
            lays = dict(re.findall(r"(#\w+) = (#ttg\.\w+<\{[^\n]*\}>)", g))
            red = [l.strip() for l in g.splitlines() if "tt.reduce" in l or "reduce.generic" in l]
            print(tag, "layouts:", lays)
            for r in red: print("   ", r[:300])
