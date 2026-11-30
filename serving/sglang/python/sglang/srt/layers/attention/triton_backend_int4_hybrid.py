from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.merge_state import merge_flashinfer_state
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend, logit_capping_mod
from sglang.srt.layers.attention.triton_ops.gather_dequant_int4 import (
    gather_dequant_int4_packed_fp16,
)
from sglang.srt.layers.dp_attention import get_attention_tp_size
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.utils import is_flashinfer_available, is_sm100_supported

if is_flashinfer_available():
    from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


class TritonAttnBackendINT4Hybrid(TritonAttnBackend):
    """
    Hybrid INT4 attention backend.
    Prefill uses FlashInfer.
    Decode uses Triton INT4 kernel.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
    ):
        super().__init__(model_runner, skip_prefill, kv_indptr_buf)

        self.v_head_dim = model_runner.model_config.v_head_dim

        from sglang.srt.layers.attention.triton_ops.decode_attention_int4 import (
            decode_attention_fwd_int4,
        )

        self.decode_attention_fwd_int4 = torch.compiler.disable(
            decode_attention_fwd_int4
        )

        assert is_flashinfer_available(), (
            "TritonAttnBackendINT4Hybrid requires flashinfer to be installed."
        )

        assert (
            model_runner.server_args.kv_cache_dtype == "int4"
        ), "TritonAttnBackendINT4Hybrid requires INT4 KV cache dtype."

        # Reuse the same global workspace buffer that FlashInferAttnBackend
        # uses, so we don't double-allocate (typically 512 MB on Qwen).
        from sglang.srt.layers.attention import flashinfer_backend as _fib

        if _fib.global_workspace_buffer is None:
            _fib.global_workspace_buffer = torch.empty(
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                dtype=torch.uint8,
                device=model_runner.device,
            )
        self._flashinfer_workspace_buffer = _fib.global_workspace_buffer

        # Match FlashInferAttnBackend's fmha backend selection logic.
        # Flashinfer's cutlass SM100 FMHA dispatch only supports
        # head_dim (64,64), (128,128), (192,128) — e.g. Qwen3.5's 256 must
        # fall back to "auto".
        cutlass_supported_head_dims = {64, 128, 192}
        fmha_backend = "auto"
        if (
            is_sm100_supported()
            and not check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
            and model_runner.model_config.head_dim in cutlass_supported_head_dims
        ):
            fmha_backend = "cutlass"

        # Ragged wrapper for new-tokens self-attention (causal).
        self.prefill_wrapper_ragged_new = BatchPrefillWithRaggedKVCacheWrapper(
            self._flashinfer_workspace_buffer, "NHD", backend=fmha_backend
        )
        # Ragged wrapper for the dequanted prefix (non-causal, queries vs prefix).
        self.prefill_wrapper_ragged_prefix = BatchPrefillWithRaggedKVCacheWrapper(
            self._flashinfer_workspace_buffer, "NHD", backend=fmha_backend
        )

        # Cached model dims used to plan the wrappers each step.
        self.num_qo_heads = (
            model_runner.model_config.num_attention_heads // get_attention_tp_size()
        )
        self.num_kv_heads = model_runner.model_config.get_num_kv_heads(
            get_attention_tp_size()
        )
        self.qk_head_dim = model_runner.model_config.head_dim
        self.q_data_type = model_runner.dtype

        # FlashInfer wants int32 indptrs. The inherited TritonAttnBackend
        # qo_indptr is int64 (kv_indptr is already int32), so we keep separate
        # int32 scratch buffers and convert into them each step.
        max_bs = model_runner.req_to_token_pool.size
        self._flashinfer_qo_indptr = torch.zeros(
            (max_bs + 1,), dtype=torch.int32, device=model_runner.device
        )
        self._flashinfer_kv_indptr = torch.zeros(
            (max_bs + 1,), dtype=torch.int32, device=model_runner.device
        )

        # Set per-step in init_forward_metadata. False means this step is an
        # extend mode the hybrid path cannot serve (sliding window, or anything
        # that is not is_extend_without_speculative). There is no valid
        # fallback: the parent TritonAttnBackend.forward_extend runs the FP16
        # extend kernel, which cannot read the int4-packed pool, and the INT4
        # extend kernel has been removed. So forward_extend raises rather than
        # silently corrupting or crashing inside FlashInfer on an unplanned
        # wrapper.
        self._hybrid_extend_planned = False
        # Whether this step has any non-empty prefix to attend to. Set in
        # init_forward_metadata.
        self._hybrid_prefix_planned = False

    def _can_plan_hybrid(self, forward_batch: "ForwardBatch") -> bool:
        if not forward_batch.forward_mode.is_extend_without_speculative():
            return False
        if self.sliding_window_size is not None and self.sliding_window_size > 0:
            return False
        return True

    def init_forward_metadata(self, forward_batch: "ForwardBatch"):
        super().init_forward_metadata(forward_batch)

        self._hybrid_extend_planned = False
        self._hybrid_prefix_planned = False
        if not self._can_plan_hybrid(forward_batch):
            return

        bs = forward_batch.batch_size
        parent_qo_indptr = self.forward_metadata.qo_indptr  # int64, len bs+1
        parent_kv_indptr = self.forward_metadata.kv_indptr  # int32, len bs+1
        if parent_qo_indptr is None:
            return
        self._flashinfer_qo_indptr[: bs + 1] = parent_qo_indptr.to(torch.int32)
        qo_indptr = self._flashinfer_qo_indptr[: bs + 1]

        # New-tokens self-attention is q-vs-q on the same ragged layout, so
        # qo_indptr and kv_indptr are the same buffer.
        self.prefill_wrapper_ragged_new.begin_forward(
            qo_indptr,
            qo_indptr,
            self.num_qo_heads,
            self.num_kv_heads,
            self.qk_head_dim,
            q_data_type=self.q_data_type,
        )
        self._hybrid_extend_planned = True

        # Plan the prefix wrapper only if there is any prefix to attend to.
        # When the entire batch is extend_no_prefix, kv_indices is empty and
        # we skip the prefix path entirely in forward_extend.
        kv_indices = self.forward_metadata.kv_indices
        if (
            parent_kv_indptr is not None
            and kv_indices is not None
            and kv_indices.numel() > 0
        ):
            self._flashinfer_kv_indptr[: bs + 1] = parent_kv_indptr.to(torch.int32)
            prefix_kv_indptr = self._flashinfer_kv_indptr[: bs + 1]
            self.prefill_wrapper_ragged_prefix.begin_forward(
                qo_indptr,
                prefix_kv_indptr,
                self.num_qo_heads,
                self.num_kv_heads,
                self.qk_head_dim,
                q_data_type=self.q_data_type,
            )
            self._hybrid_prefix_planned = True

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: "ForwardBatch",
        save_kv_cache=True,
    ):
        # The hybrid extend wrappers are only planned for plain prefill (see
        # _can_plan_hybrid). For any other extend mode they are unplanned, and
        # there is no valid fallback (FP16 parent kernel can't read the int4
        # pool; the INT4 extend kernel was removed), so fail loudly here.
        if not self._hybrid_extend_planned:
            raise NotImplementedError(
                "TritonAttnBackendINT4Hybrid only supports plain prefill in "
                "forward_extend; sliding-window and speculative extend modes "
                "are not supported (no INT4 extend kernel available)."
            )

        h_q = layer.tp_q_head_num
        h_k = layer.tp_k_head_num
        head_dim = layer.qk_head_dim
        v_head_dim = layer.v_head_dim
        logits_soft_cap = logit_capping_mod(
            layer.logit_capping_method, layer.logit_cap
        )

        # 1. Persist new K/V into the int4 cache via the parent pool so that
        #    future decode/extend steps and radix-cache reuse can attend to
        #    these tokens. Unlike decode (where the kernel reads K/V solely
        #    from the cache, including the just-written slots) and unlike the
        #    parent's unified extend kernel (which reads prefix + new tokens
        #    from the buffer), the hybrid extend never reads the new slots this
        #    pass: self-attention below uses the raw k/v args, and the prefix
        #    gather reads only the (disjoint) prefix slots. So ordering vs. the
        #    attention math is immaterial here; we write first to match the
        #    parent backend's convention.
        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer, forward_batch.out_cache_loc, k, v
            )

        # 2. New-tokens self-attention via FlashInfer ragged.
        q_view = q.view(-1, h_q, head_dim)
        k_view = k.contiguous().view(-1, h_k, head_dim)
        v_view = v.contiguous().view(-1, h_k, v_head_dim)

        o_new, lse_new = self.prefill_wrapper_ragged_new.forward_return_lse(
            q_view,
            k_view,
            v_view,
            causal=True,
            sm_scale=layer.scaling,
            logits_soft_cap=logits_soft_cap,
        )

        # 3. If there's no matched prefix anywhere in the batch, we're done.
        if not self._hybrid_prefix_planned:
            return o_new.view(-1, h_q * v_head_dim)

        kv_indices = self.forward_metadata.kv_indices

        # 4. Fused gather+dequant of the int4 prefix slots for this layer into
        #    a contiguous bf16 scratch buffer. The pool stores each row as a
        #    single packed uint8 buffer of shape (m, num_kv_heads, row_bytes)
        #    where row_bytes = num_groups * (group_size // 2 + 4) (interleaved
        #    nibbles followed by per-group (scale, zp) fp16 pairs — see
        #    KVINT4QuantizeUtil.batched_quantize_fp16_packed). The torch
        #    fallback `_dequant_int4_packed_fp16` is too slow at OSWorld
        #    scale (~570 ms/fwd-pass at 300k prefix tokens), so we route
        #    through a fused Triton gather+dequant kernel.
        #    Go through the pool's kv-buffer accessor (not direct k_buffer
        #    indexing): on hybrid GDN models the pool is a HybridLinearKVPool
        #    that remaps global layer ids to its compressed full-attention
        #    indices before delegating to the packed int4 pool.
        k_packed, v_packed = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        k_prefix = gather_dequant_int4_packed_fp16(
            k_packed,
            kv_indices,
            head_dim=head_dim,
            out_dtype=self.q_data_type,
        )
        v_prefix = gather_dequant_int4_packed_fp16(
            v_packed,
            kv_indices,
            head_dim=v_head_dim,
            out_dtype=self.q_data_type,
        )

        # 5. Prefix attention via the second FlashInfer ragged wrapper. Queries
        #    are the new extend tokens; keys/values are the dequanted prefix.
        #    Non-causal because the prefix is fully visible to every query.
        o_prefix, lse_prefix = self.prefill_wrapper_ragged_prefix.forward_return_lse(
            q_view,
            k_prefix,
            v_prefix,
            causal=False,
            sm_scale=layer.scaling,
            logits_soft_cap=logits_soft_cap,
        )

        # 6. Merge prefix + new contributions into a single attention output.
        #    merge_flashinfer_state converts the log2-unit FlashInfer LSEs to
        #    the natural-log units merge_state expects.
        o, _ = merge_flashinfer_state(o_prefix, lse_prefix, o_new, lse_new)
        return o.view(-1, h_q * v_head_dim)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        sinks=None,
    ):
        # During torch.compile, there is a bug in rotary_emb that causes the
        # output value to have a 3D tensor shape. This reshapes the output correctly.
        q = q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim)

        # TODO: reuse the buffer across layers
        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)

        logits_soft_cap = logit_capping_mod(layer.logit_capping_method, layer.logit_cap)

        if save_kv_cache:
            self.token_to_kv_pool.set_kv_buffer(
                layer, forward_batch.out_cache_loc, k, v
            )

        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            kv_indptr = self.forward_metadata.window_kv_indptr
            kv_indices = self.forward_metadata.window_kv_indices
        else:
            kv_indptr = self.forward_metadata.kv_indptr
            kv_indices = self.forward_metadata.kv_indices

        k_packed, v_packed = self.token_to_kv_pool.get_kv_buffer(
            layer.layer_id
        )

        self.decode_attention_fwd_int4(
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            k_packed,
            k_packed.view(torch.int32),
            v_packed,
            v_packed.view(torch.int32),
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            kv_indptr,
            kv_indices,
            self.forward_metadata.attn_logits,
            self.forward_metadata.attn_lse,
            self.forward_metadata.num_kv_splits,
            self.max_kv_splits,
            layer.scaling,
            logit_cap=logits_soft_cap,
            sinks=sinks,
            xai_temperature_len=layer.xai_temperature_len,
        )

        return o