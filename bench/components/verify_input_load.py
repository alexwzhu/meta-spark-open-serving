"""Input-buffer load of a pre-planned speculative verify replay (DFlash target runner).

Runs the tree's real `DecodeCudaGraphRunner.load_batch` twice per verify step, the way the
DFlash worker does: once at plan time (`DFlashVerifyInput.prepare_for_verify`, the full
`CudaGraphBufferRegistry.fill_from` path) and once inside `execute` after the batch is marked
pre-planned (the `_copy_replay_inputs` path). Buffers are the real `DecodeInputBuffers`
(shared through the process-wide pool) adopted by the real `build_decode_registry`; batches
are real `ForwardBatch` objects. Whether the runner skips prefilled inputs is decided by the
tree's own `_resolve_skips_prefilled_inputs` for a DFlash target-verify runner.

The output is what the verify graph would read after each step's second load: input_ids
over the live tokens, and positions / out_cache_loc / req_pool_indices / seq_lens over the
padded graph size. Six consecutive steps with fresh inputs and changing batch sizes (padded
and unpadded buckets) share the buffers, so stale or wrongly padded contents change the bytes.
Step REBOUND_STEP rebinds input_ids and positions between the two loads (new tensors, new
values): there the second copy is NOT redundant and must still happen.

Not covered: the runner's `__init__` and graph capture (the runner is assembled without
them), the attention backend's metadata prep (stubbed out), and the verify forward itself.
There is no model here, so `graph` / `eager` time only the six input loads, not a verify step.
"""

from types import SimpleNamespace

import torch

SEED = 20260817
TOKENS_PER_USER = 8
VOCAB = 202048
MAX_BS = 32
EP_SIZE = 8
CAPTURE_BS = list(range(1, 9)) + list(range(10, MAX_BS + 1, 2))
# Raw batch sizes per step, by load. Off-bucket sizes (3 at 4 users is on-bucket; 15, 9, 31,
# 17 are not) exercise the padded tail.
STEP_BATCH_SIZES = {
    1: (1, 1, 1, 1, 1, 1),
    4: (4, 3, 4, 2, 1, 4),
    16: (16, 15, 16, 9, 5, 16),
    32: (32, 31, 32, 17, 9, 32),
}
REBOUND_STEP = 3


class _NoMetadataBackend:
    def init_forward_metadata_out_graph(self, forward_batch):
        pass


def _make_step(bs: int, generator: torch.Generator, device) -> dict:
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
    )

    num_tokens = bs * TOKENS_PER_USER
    seq_lens = torch.randint(64, 100000, (bs,), generator=generator)

    def ids():
        return torch.randint(1, VOCAB, (num_tokens,), generator=generator).to(device)

    def positions():
        offset = torch.randint(1, 1000, (1,), generator=generator)
        base = (seq_lens + offset)[:, None] + torch.arange(TOKENS_PER_USER)[None, :]
        return base.reshape(-1).to(device)

    step = {
        "input_ids": ids(),
        "positions": positions(),
        "rebound_input_ids": ids(),
        "rebound_positions": positions(),
    }
    step["forward_batch"] = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=bs,
        input_ids=step["input_ids"],
        req_pool_indices=torch.randint(1, 4096, (bs,), generator=generator).to(device),
        seq_lens=seq_lens.to(device),
        out_cache_loc=torch.randint(1, 1 << 24, (num_tokens,), generator=generator).to(
            device
        ),
        seq_lens_sum=int(seq_lens.sum()),
        positions=step["positions"],
        seq_lens_cpu=seq_lens.clone(),
        capture_hidden_mode=CaptureHiddenMode.FULL,
        can_run_decode_cuda_graph=True,
        # LOCAL count, carried through by the registry's post-fill hook (EP only).
        num_token_non_padded=torch.tensor(num_tokens, dtype=torch.int32, device=device),
    )
    return step


def build(users: int) -> dict:
    from sglang.srt.model_executor.cuda_graph_buffer_registry import (
        build_decode_registry,
    )
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
        enable_num_token_non_padded,
    )
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner_utils.buffers import DecodeInputBuffers
    from sglang.srt.model_executor.runner_utils.deepep_adapter import (
        DeepEPCudaGraphRunnerAdapter,
    )
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    # One rank of the served layout's MoE side (EP 8); no DP or TP gather on one GPU.
    get_parallel().override_permanently(
        tp_size=1,
        moe_tp_size=1,
        moe_ep_size=EP_SIZE,
        moe_ep_rank=0,
        enable_megamoe_for_layernorm_sp=False,
    )
    device = torch.device("cuda")
    generator = torch.Generator().manual_seed(SEED + users)
    max_num_token = MAX_BS * TOKENS_PER_USER
    seq_len_fill_value = 1

    runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
    runner.model_runner = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
        is_draft_worker=False,
        lora_manager=None,
        hisparse_coordinator=None,
    )
    runner.device = device
    runner.attn_backend = _NoMetadataBackend()
    runner.capture_forward_mode = ForwardMode.TARGET_VERIFY
    runner.capture_hidden_mode = CaptureHiddenMode.FULL
    runner.captured_req_width = TOKENS_PER_USER
    runner.capture_bs = CAPTURE_BS
    runner.max_bs = MAX_BS
    runner.max_num_token = max_num_token
    runner.seq_len_fill_value = seq_len_fill_value
    runner.ragged_verify_mode = False
    runner.dllm_uses_input_embeds = False
    runner.is_encoder_decoder = False
    runner.require_mlp_tp_gather = False
    runner.require_attn_tp_gather = False
    runner.enable_two_batch_overlap = False
    runner.enable_pdmux = False
    runner.record_nolora_graph = False
    runner.attention_graph_variants = None
    runner._metadata_glue = None
    runner.deepep_adapter = DeepEPCudaGraphRunnerAdapter()
    runner._prefilled_inputs = None
    runner.num_prefilled_input_skips = 0

    runner.buffers = DecodeInputBuffers.create(
        device=device,
        max_bs=MAX_BS,
        max_num_token=max_num_token,
        hidden_size=8,
        next_token_logits_buffer=torch.zeros((1, 8), device=device),
        dtype=torch.bfloat16,
        num_dp_ranks=1,
        pp_size=1,
        is_encoder_decoder=False,
        require_mlp_tp_gather=False,
        seq_len_fill_value=seq_len_fill_value,
        encoder_len_fill_value=0,
        num_tokens_per_req=TOKENS_PER_USER,
        cache_loc_dtype=runner._cache_loc_dtype(),
        enable_mamba_track=False,
    )
    runner.buffers.share_buffers()
    runner.buffer_registry = build_decode_registry(
        device=device,
        max_bs=MAX_BS,
        max_num_token=max_num_token,
        seq_len_fill_value=seq_len_fill_value,
        cache_loc_dtype=runner._cache_loc_dtype(),
        enable_num_token_non_padded=enable_num_token_non_padded(),
        source=runner.buffers,
    )
    # The tree under test decides, as DecodeCudaGraphRunner.__init__ does.
    runner._skips_prefilled_inputs = runner._resolve_skips_prefilled_inputs()

    steps = [_make_step(bs, generator, device) for bs in STEP_BATCH_SIZES[users]]
    return {"runner": runner, "steps": steps}


def run(state: dict) -> torch.Tensor:
    runner = state["runner"]
    buffers = runner.buffers
    seen = []
    for index, step in enumerate(state["steps"]):
        forward_batch = step["forward_batch"]
        forward_batch.input_ids = step["input_ids"]
        forward_batch.positions = step["positions"]
        forward_batch.forward_metadata_ready = False

        # DFlashVerifyInput.prepare_for_verify: plan-time load.
        runner.load_batch(forward_batch)
        if index == REBOUND_STEP:
            forward_batch.input_ids = step["rebound_input_ids"]
            forward_batch.positions = step["rebound_positions"]
        # TpModelWorker.forward_batch_generation(skip_attn_backend_init=True), then
        # DecodeCudaGraphRunner.execute: pre-planned load.
        forward_batch.mark_forward_metadata_ready()
        runner.load_batch(forward_batch)

        padded_tokens = runner.bs * TOKENS_PER_USER
        views = [
            buffers.input_ids[: runner.raw_num_token],
            buffers.positions[:padded_tokens],
            buffers.out_cache_loc[:padded_tokens],
            buffers.req_pool_indices[: runner.bs],
            buffers.seq_lens[: runner.bs],
        ]
        if buffers.num_token_non_padded is not None:
            views.append(buffers.num_token_non_padded)
        # Copy now: the next step overwrites the shared buffers.
        seen.extend(view.to(torch.int64, copy=True) for view in views)
    return torch.cat(seen)
