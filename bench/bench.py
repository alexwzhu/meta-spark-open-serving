#!/usr/bin/env python
"""Time one SGLang component at Muse Spark shapes and compare its output bytes with stock.

Runs inside the judge's container. Use the host wrapper `bench/run`, which calls this.

    bench.py <component> --users 16                      # time the integration tree
    bench.py <component> --users 16 --tree wt/k4         # time a worktree
    bench.py <component> --users 16 --tree wt/stock --save-golden
    bench.py <component> --users 16 --tree wt/k4 --check # bytes must equal stock's golden
    bench.py --list
"""

import argparse
import fcntl
import hashlib
import importlib
import json
import os
import statistics
import sys
import time

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.path.dirname(BENCH_DIR)
GOLDEN_DIR = os.path.join(BENCH_DIR, "golden")
COMPONENTS = ("marlin_experts", "moe_routed_experts", "marlin_moe_routed")
COMPONENTS += ("attn_decode_metadata", "attn_decode_metadata_short", "attn_decode_metadata_long")
COMPONENTS += ("verify_input_load",)
COMPONENTS += ("marlin_experts_prefill",)
COMPONENTS += ("attn_decode_metadata_reuse",)
COMPONENTS += ("attn_qk_kv_store", "attn_qk_kv_store_exhaustive")
COMPONENTS += ("marlin_experts_midbatch",)
COMPONENTS += ("marlin_experts_fp64", "marlin_experts_midbatch_fp64")
COMPONENTS += ("marlin_experts_sweep_fp64", "marlin_experts_midbatch_sweep_fp64")
COMPONENTS += ("marlin_experts_bigbatch", "marlin_experts_bigbatch_canon", "marlin_experts_prefill_canon", "marlin_moe_routed_canon", "moe_routed_experts_canon")
LOADS = (1, 4, 16, 32)
GPU_LOCK_PATH = "/tmp/gpu.lock"


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("component", nargs="?", choices=COMPONENTS)
    parser.add_argument("--list", action="store_true", help="list components and exit")
    parser.add_argument("--users", type=int, choices=LOADS, default=16)
    parser.add_argument(
        "--tree", default="sglang", help="sglang checkout, relative to the serving dir"
    )
    parser.add_argument("--save-golden", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--no-time", action="store_true", help="skip timing")
    parser.add_argument("--json", action="store_true", help="print one JSON line")
    parser.add_argument(
        "--compare", action="store_true", help="numeric stats vs the stock golden (see README)"
    )
    return parser.parse_args()


def _use_tree(tree: str) -> str:
    root = tree if os.path.isabs(tree) else os.path.join(WORK_DIR, tree)
    python_dir = os.path.join(root, "python")
    if not os.path.isdir(os.path.join(python_dir, "sglang")):
        sys.exit(f"no sglang checkout at {root}")
    sys.path.insert(0, python_dir)
    import sglang

    loaded_from = os.path.dirname(os.path.dirname(os.path.abspath(sglang.__file__)))
    if os.path.realpath(loaded_from) != os.path.realpath(python_dir):
        sys.exit(f"sglang imported from {loaded_from}, expected {python_dir}")
    return root


def _output_bytes(outputs) -> bytes:
    import torch

    tensors = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
    chunks = []
    for tensor in tensors:
        tensor = tensor.detach().contiguous().cpu()
        header = f"{tensor.dtype}:{tuple(tensor.shape)};".encode()
        chunks.append(header + tensor.view(torch.uint8).numpy().tobytes())
    return b"".join(chunks)


def _time_callable(fn, warmup: int, repeats: int) -> dict:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples_us = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples_us.append((time.perf_counter() - start) * 1e6)
    quartiles = statistics.quantiles(samples_us, n=4)
    return {
        "median_us": round(statistics.median(samples_us), 2),
        "p25_us": round(quartiles[0], 2),
        "p75_us": round(quartiles[2], 2),
        "min_us": round(min(samples_us), 2),
    }


def _capture_graph(run):
    """Capture `run` as a CUDA graph, the way decode and verify execute in the server."""
    import torch

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    return graph, outputs


def main():
    args = _parse_args()
    if args.list or args.component is None:
        print("components:", ", ".join(COMPONENTS))
        print("loads (users):", ", ".join(str(load) for load in LOADS))
        return

    lock = open(GPU_LOCK_PATH, "w")
    fcntl.flock(lock, fcntl.LOCK_EX)

    tree_root = _use_tree(args.tree)
    import torch

    torch.set_grad_enabled(False)
    sys.path.insert(0, BENCH_DIR)
    component = importlib.import_module(f"components.{args.component}")
    state = component.build(users=args.users)

    def run():
        return component.run(state)

    result = {
        "component": args.component,
        "users": args.users,
        "tree": os.path.relpath(tree_root, WORK_DIR),
        "gpu": torch.cuda.get_device_name(0),
    }

    eager_outputs = run()
    first = eager_outputs[0] if isinstance(eager_outputs, (tuple, list)) else eager_outputs
    first = first.float()
    result["finite"] = bool(torch.isfinite(first).all())
    result["nonzero_frac"] = round(float((first != 0).float().mean()), 4)
    result["abs_mean"] = float(f"{float(first.abs().mean()):.4g}")
    if not result["finite"] or result["nonzero_frac"] < 0.5:
        sys.exit(f"degenerate output, refusing to continue: {result}")
    eager_bytes = _output_bytes(eager_outputs)
    graph, graph_outputs = _capture_graph(run)
    graph.replay()
    torch.cuda.synchronize()
    graph_bytes = _output_bytes(graph_outputs)
    result["sha256_eager"] = hashlib.sha256(eager_bytes).hexdigest()[:16]
    result["sha256_graph"] = hashlib.sha256(graph_bytes).hexdigest()[:16]
    result["eager_equals_graph"] = eager_bytes == graph_bytes

    golden_path = os.path.join(GOLDEN_DIR, f"{args.component}_u{args.users}.bin")
    if args.save_golden:
        os.makedirs(GOLDEN_DIR, exist_ok=True)
        with open(golden_path, "wb") as handle:
            handle.write(eager_bytes)
        result["golden"] = "saved"
    if args.check:
        if not os.path.exists(golden_path):
            sys.exit(f"no golden at {golden_path}; run --save-golden on wt/stock first")
        with open(golden_path, "rb") as handle:
            golden = handle.read()
        result["bit_exact_eager"] = eager_bytes == golden
        result["bit_exact_graph"] = graph_bytes == golden

    if args.compare:
        import precision

        if not os.path.exists(golden_path):
            sys.exit(f"no golden at {golden_path}; run --save-golden on wt/stock first")
        with open(golden_path, "rb") as handle:
            golden = handle.read()
        result["compare"] = {
            "eager": precision.compare_outputs(eager_outputs, golden),
            "graph": precision.compare_outputs(graph_outputs, golden),
        }
    if hasattr(component, "reference_report"):
        result["reference"] = component.reference_report(state, eager_outputs, graph_outputs)

    if not args.no_time:
        result["graph"] = _time_callable(graph.replay, args.warmup, args.repeats)
        result["eager"] = _time_callable(run, args.warmup, args.repeats)

    if args.json:
        print(json.dumps(result))
    else:
        for key, value in result.items():
            print(f"{key}: {value}")

    if args.check and not (result["bit_exact_eager"] and result["bit_exact_graph"]):
        sys.exit("BIT CHECK FAILED")
    if args.compare and not all(precision.compare_ok(v) for v in result["compare"].values()):
        sys.exit("COMPARE FAILED: shape/dtype mismatch or non-finite where stock is finite")


if __name__ == "__main__":
    main()
