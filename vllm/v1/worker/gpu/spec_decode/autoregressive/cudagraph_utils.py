# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict
from collections.abc import Callable

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.gpu.cudagraph_utils import (
    AttentionState,
    AttentionStatePair,
    BatchExecutionDescriptor,
    CudaGraphManager,
)

logger = init_logger(__name__)


class PrefillSpeculatorCudaGraphManager(CudaGraphManager):
    """CudaGraphManager for draft prefill, using pre-built attention states
    from the target model's capture."""

    def capture(
        self,
        forward_fn: Callable,
        attn_states: dict[BatchExecutionDescriptor, AttentionStatePair],
        progress_bar_desc: str = "Capturing CUDA graphs",
    ) -> None:
        def create_forward_fn(
            desc: BatchExecutionDescriptor,
            warmup: bool,
        ) -> tuple[Callable[[CUDAGraphMode], None], AttentionState]:
            num_tokens = desc.num_tokens
            num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
            num_tokens_across_dp = (
                torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                if self.dp_size > 1
                else None
            )
            attn_state_pair = attn_states[desc]
            attn_state = attn_state_pair.warmup if warmup else attn_state_pair.captured
            attn_metadata, slot_mappings = attn_state
            fwd = lambda cg_mode: forward_fn(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cg_mode,
            )
            return fwd, attn_state

        super().capture(create_forward_fn, progress_bar_desc)


class DecodeSpeculatorCudaGraphManager(CudaGraphManager):
    """CudaGraphManager for draft decode.

    For autoregressive speculators each decode step is uniform (query_len=1).
    We only support PIECEWISE decode graphs here; FULL decode graphs for the
    draft model are not used because a single N-step FULL graph was found to be
    slower than the eager fallback on the tested config.
    """

    def _init_candidates(self) -> None:
        """Generate exact decode-sized descriptors.

        The shared ``CompilationConfig.cudagraph_capture_sizes`` is already
        rounded for the prefill manager's ``num_speculative_tokens + 1``
        stride, so we cannot rely on it for query_len=1 decode graphs.  Capture
        one descriptor per possible number of decode requests instead.
        """
        if (
            not self.cudagraph_mode
            or self.cudagraph_mode == CUDAGraphMode.NONE
        ):
            return

        # Only PIECEWISE decode graphs are supported.  For any other mode fall
        # back to the generic parent implementation (which will likely result
        # in no valid descriptors and therefore eager execution).
        if self.cudagraph_mode != CUDAGraphMode.PIECEWISE:
            super()._init_candidates()
            return

        descs_by_token_count: dict[
            int, list[BatchExecutionDescriptor]
        ] = defaultdict(list)
        descs_by_mode: dict[
            CUDAGraphMode, list[BatchExecutionDescriptor]
        ] = defaultdict(list)

        for num_reqs in range(1, self.max_num_reqs + 1):
            num_tokens = num_reqs * self.decode_query_len
            desc = BatchExecutionDescriptor(
                cg_mode=self.cudagraph_mode,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                uniform_token_count=self.decode_query_len,
            )
            descs_by_mode[self.cudagraph_mode].append(desc)
            descs_by_token_count[num_tokens].append(desc)

        if not descs_by_token_count:
            return

        max_tokens = max(descs_by_token_count.keys())
        self._candidates = [[] for _ in range(max_tokens + 1)]
        for num_tokens, descs in descs_by_token_count.items():
            self._candidates[num_tokens] = descs

        for mode, descs in descs_by_mode.items():
            descs.sort(key=lambda d: d.num_tokens, reverse=True)
            self._capture_descs[mode] = descs
