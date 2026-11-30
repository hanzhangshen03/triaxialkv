from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import triton

from sglang.srt.environ import envs
from sglang.srt.layers.attention.merge_state import merge_flashinfer_state
from sglang.srt.layers.attention.triton_backend import (
    ForwardMetadata,
    TritonAttnBackend,
    logit_capping_mod,
)
from sglang.srt.layers.attention.triton_ops.partition_kv_indices_mixed_bw import (
    _create_partitioned_kv_indices,
    _partition_kv_indices_by_bitwidth,
)
from sglang.srt.layers.attention.triton_ops.gather_dequant_mixed_bw import (
    gather_dequant_int2_kv,
    gather_dequant_int4_kv,
)
from sglang.srt.layers.attention.triton_ops.decode_attention_mixed_bw import (
    compute_mixed_bw_splits,
)
from sglang.srt.layers.dp_attention import get_attention_tp_size
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.mem_cache.mixed_bitwidth_memory_pool import (
    MixedBitwidthKVPool,
    MixedBWSetKVRouting,
)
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


class TritonAttnBackendMixedBWHybrid(TritonAttnBackend):
    """
    Hybrid mixed-bitwidth attention backend.
    """

    def __init__(
        self,
        model_runner: "ModelRunner",
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
    ):
        super().__init__(model_runner, skip_prefill, kv_indptr_buf)

        self.v_head_dim = model_runner.model_config.v_head_dim

        from sglang.srt.layers.attention.triton_ops.decode_attention_mixed_bw import (
            decode_attention_fwd_mixed_bw,
        )

        self.decode_attention_fwd_mixed_bw = decode_attention_fwd_mixed_bw

        # On hybrid GDN models (e.g. Qwen3.5) the mixed-bw pool is wrapped by a
        # HybridLinearKVPool that remaps global layer ids to the compressed
        # full-attention indices; its virt_offset property reads the inner pool.
        pool = model_runner.token_to_kv_pool
        if isinstance(pool, HybridLinearKVPool):
            assert isinstance(pool.full_kv_pool, MixedBitwidthKVPool), (
                "TritonAttnBackendMixedBWHybrid requires --mixed-bitwidth-kv-cache."
            )
        else:
            assert isinstance(pool, MixedBitwidthKVPool), (
                "TritonAttnBackendMixedBWHybrid requires --mixed-bitwidth-kv-cache."
            )
        self.virt_offset = pool.virt_offset

        # The mixed-bw decode kernel picks split counts adaptively per request
        # (~512 tokens/split, thinner on small grids — see
        # _alloc_bitwidth_splits), so max_kv_splits is only a ceiling. Raise
        # the default server ceiling (16) so small-batch long-context requests
        # aren't forced into huge under-parallelized splits; large batches
        # still use few splits per request, so stage2 skips the unused tail.
        from sglang.srt.utils import next_power_of_2 as _np2

        self.max_kv_splits = max(
            self.max_kv_splits,
            min(64, _np2(triton.cdiv(self.max_context_len, 512))),
        )
        # batch * head_groups per split — the stage1 grid rows; used by the
        # adaptive split heuristic. Head-group math mirrors _fused_stage1_fwd.
        kv_group_num = max(self.num_head // self.num_kv_head, 1)
        self._split_head_groups = triton.cdiv(
            self.num_head, min(8, kv_group_num)
        )

        # Sliding-window attention is not supported by the mixed-bitwidth
        # backend yet. Fail loudly rather than silently mis-attending: the
        # decode/extend paths below assume full attention only.
        assert self.sliding_window_size is None or self.sliding_window_size <= 0, (
            "TritonAttnBackendMixedBWHybrid does not support sliding-window attention."
        )

        # Per-bitwidth split counts (set during init_forward_metadata*),
        # consumed by the decode kernel.
        self.num_kv_splits_2bit = None
        self.num_kv_splits_4bit = None
        # Persistent reference to the n_2bit_per_req buffer (set during CUDA
        # graph capture); shared with forward_batch.
        self.cuda_graph_n_2bit_per_req = None

        assert is_flashinfer_available(), (
            "TritonAttnBackendMixedBWHybrid requires flashinfer to be installed."
        )

        # Reuse the same global workspace buffer that FlashInferAttnBackend
        # uses, so we don't double-allocate.
        from sglang.srt.layers.attention import flashinfer_backend as _fib

        if _fib.global_workspace_buffer is None:
            _fib.global_workspace_buffer = torch.empty(
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                dtype=torch.uint8,
                device=model_runner.device,
            )
        self._flashinfer_workspace_buffer = _fib.global_workspace_buffer

        # Flashinfer's cutlass SM100 FMHA dispatch only supports
        # head_dim (64,64), (128,128), (192,128)
        head_dim_qk = model_runner.model_config.head_dim
        cutlass_supported_head_dims = {64, 128, 192}
        fmha_backend = "auto"
        if (
            is_sm100_supported()
            and not check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
            and head_dim_qk in cutlass_supported_head_dims
        ):
            fmha_backend = "cutlass"

        # Ragged wrapper for new-tokens self-attention (causal).
        self.prefill_wrapper_ragged_new = BatchPrefillWithRaggedKVCacheWrapper(
            self._flashinfer_workspace_buffer, "NHD", backend=fmha_backend
        )
        # Ragged wrapper for the dequanted prefix (non-causal).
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
        self.page_size_kv = pool.page_size

        # FlashInfer wants int32 indptrs; the mixed-bw qo_indptr / kv_indptr are
        # int64, so we keep separate int32 scratch buffers.
        max_bs = model_runner.req_to_token_pool.size
        self._flashinfer_qo_indptr = torch.zeros(
            (max_bs + 1,), dtype=torch.int32, device=model_runner.device
        )
        self._flashinfer_kv_indptr = torch.zeros(
            (max_bs + 1,), dtype=torch.int32, device=model_runner.device
        )

        # Persistent placeholder for ForwardMetadata.num_kv_splits. The mixed-bw
        # decode kernel never reads this field (it consumes
        # num_kv_splits_2bit/4bit), but it's part of the ForwardMetadata
        # contract, so the decode fast path hands it a slice of this shared
        # buffer instead of allocating one per step.
        self._num_kv_splits_dummy = torch.empty(
            (max_bs,), dtype=torch.int32, device=model_runner.device
        )

        # Per-step state populated in init_forward_metadata. False means
        # forward_extend has no plan for this step (e.g. target_verify, draft
        # extend) and must not run the hybrid prefill.
        self._hybrid_extend_planned = False
        # Whether this step has any non-empty prefix to attend to.
        self._hybrid_prefix_planned = False
        # Number of prefix tokens this forward (host-known token count for the
        # self-filtering gather kernels; no per-bitwidth routing lists needed).
        self._num_prefix_tokens = 0
        # Per-forward prefix gather scratch (allocated once per extend step in
        # init_forward_metadata, reused across all layers within that pass).
        self._k_prefix_scratch: Optional[torch.Tensor] = None
        self._v_prefix_scratch: Optional[torch.Tensor] = None

    def _mixed_bw_pool(self) -> MixedBitwidthKVPool:
        """The MixedBitwidthKVPool, unwrapping the HybridLinearKVPool on
        hybrid GDN models. Use ONLY for layout facts (virt_offset, sub-pool
        page size, per_channel_keys); layer-mapped ops must go through
        self.token_to_kv_pool so the wrapper can remap global layer ids."""
        pool = self.token_to_kv_pool
        if isinstance(pool, HybridLinearKVPool):
            return pool.full_kv_pool
        return pool

    def _split_budget(self, bs: int, max_seq_len: Optional[int]) -> int:
        """Host-side upper bound on per-request adaptive split counts — the
        exact mirror of _alloc_bitwidth_splits' total formula evaluated at the
        batch-max sequence length. Sizing the stage1 grid / attn_logits with
        this (instead of the static max_kv_splits ceiling) removes the idle
        tail programs and shrinks the logits buffer, which otherwise pollutes
        L2 (~20% decode latency at large batch)."""
        if max_seq_len is None:
            return self.max_kv_splits
        grid_rows = bs * self._split_head_groups
        s_chunk = triton.cdiv(max_seq_len, 512)
        s_thin = triton.cdiv(max_seq_len, 256)
        s_grid = triton.cdiv(4096, grid_rows)
        # Floor of 2: a request mixing both bitwidths needs one split each
        # (mirrors the has2+has4 floor in _alloc_bitwidth_splits).
        return max(2, min(max(s_chunk, min(s_thin, s_grid)), self.max_kv_splits))

    def _init_mixed_bw_metadata(self, forward_batch: "ForwardBatch"):
        """Build mixed-bitwidth ForwardMetadata (partitioned kv_indices + split
        counts). Decode/idle uses a fused fast path; extend/speculative fall
        through to the parent metadata plus a bitwidth-ordering partition."""
        # Fast path: eager decode with known n_2bit_per_req and no speculative.
        # Skips the parent's create_flashinfer_kv_indices (would be overwritten
        # by the bitwidth-partitioned rebuild) and get_num_kv_splits_triton
        # (whose output the mixed-bw decode kernel doesn't consume — it reads
        # num_kv_splits_2bit/4bit instead). Mirrors
        # init_forward_metadata_replay_cuda_graph's fast path.
        use_fast_path = (
            forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.spec_info is None
            and forward_batch.n_2bit_per_req is not None
        )
        if use_fast_path:
            self._init_forward_metadata_decode_fast(forward_batch)
            return

        super().init_forward_metadata(forward_batch)
        fm = self.forward_metadata
        bs = forward_batch.batch_size
        # Decode/idle (full kv) also needs per-bitwidth split counts; fuse their
        # computation into the partition kernel below so no extra launch is
        # needed. Extend / speculative paths only need the bitwidth ordering.
        want_splits = (
            forward_batch.forward_mode.is_decode_or_idle()
            and forward_batch.n_2bit_per_req is not None
        )
        if want_splits:
            self.num_kv_splits_2bit = torch.empty(
                bs, dtype=torch.int32, device=self.device
            )
            self.num_kv_splits_4bit = torch.empty(
                bs, dtype=torch.int32, device=self.device
            )
        else:
            self.num_kv_splits_2bit = None
            self.num_kv_splits_4bit = None
        if fm.kv_indices is not None and fm.kv_indptr is not None:
            # Fallback partition for extend / draft-extend / target-verify /
            # speculative paths that still need bitwidth ordering. Writes
            # the authoritative full-kv 2-bit count into forward_batch.n_2bit_per_req
            # (and, for decode, the fused split counts) so consumers see counts
            # that match the partitioned kv_indices.
            _partition_kv_indices_by_bitwidth(
                fm.kv_indices,
                fm.kv_indptr,
                forward_batch.n_2bit_per_req,
                self.virt_offset,
                bs,
                out_2bit=self.num_kv_splits_2bit,
                out_4bit=self.num_kv_splits_4bit,
                max_kv_splits=self.max_kv_splits,
                grid_rows=bs * self._split_head_groups,
            )
        elif want_splits:
            # No kv_indices to partition but splits were requested (rare) — fall
            # back to the standalone split computation to keep behavior safe.
            self.num_kv_splits_2bit, self.num_kv_splits_4bit = compute_mixed_bw_splits(
                forward_batch.n_2bit_per_req,
                fm.kv_indptr,
                bs,
                self.max_kv_splits,
                grid_rows=bs * self._split_head_groups,
            )

    def _init_forward_metadata_decode_fast(self, forward_batch: "ForwardBatch"):
        """Build decode ForwardMetadata without the parent's redundant kernels.

        Equivalent to TritonAttnBackend.init_forward_metadata for decode followed
        by _create_partitioned_kv_indices, but avoids two launches:
          * create_flashinfer_kv_indices_triton (immediately overwritten)
          * get_num_kv_splits_triton            (output unused by mixed-bw decode)
        """
        bs = forward_batch.batch_size
        device = self.device
        seq_lens = forward_batch.seq_lens

        # Eager path: size the split budget (stage1 grid z / attn_logits) by
        # the batch-max sequence length instead of the static ceiling. The
        # per-request adaptive counts are always <= this bound.
        seq_lens_cpu = forward_batch.seq_lens_cpu
        max_seq_len = (
            int(seq_lens_cpu[:bs].max().item()) if seq_lens_cpu is not None else None
        )
        split_budget = self._split_budget(bs, max_seq_len)

        # kv_indptr in the persistent int64 scratch; kv_indices filled once by
        # the bitwidth-partitioned rebuild.
        kv_indptr = self.kv_indptr
        kv_indptr[1 : bs + 1] = torch.cumsum(seq_lens, dim=0)
        kv_indptr = kv_indptr[: bs + 1]
        # int32: virtual slot ids always fit, and the decode kernel's index
        # loads + address math get measurably cheaper (~2-4%).
        kv_indices = torch.empty(
            forward_batch.seq_lens_sum, dtype=torch.int32, device=device,
        )
        # Split counts are emitted by the partition kernel in the same pass
        # (fused) — no separate compute_mixed_bw_splits launch.
        num_kv_splits_2bit = torch.empty((bs,), dtype=torch.int32, device=device)
        num_kv_splits_4bit = torch.empty((bs,), dtype=torch.int32, device=device)
        _create_partitioned_kv_indices(
            self.req_to_token,
            forward_batch.req_pool_indices,
            seq_lens,
            kv_indptr,
            forward_batch.n_2bit_per_req,
            kv_indices,
            self.virt_offset,
            bs,
            out_2bit=num_kv_splits_2bit,
            out_4bit=num_kv_splits_4bit,
            max_kv_splits=split_budget,
            grid_rows=bs * self._split_head_groups,
        )

        attn_logits = torch.empty(
            (bs, self.num_head, split_budget, self.v_head_dim),
            dtype=torch.float32, device=device,
        )
        attn_lse = torch.empty(
            (bs, self.num_head, split_budget),
            dtype=torch.float32, device=device,
        )
        # Placeholder: decode_attention_fwd_mixed_bw doesn't read this field,
        # but ForwardMetadata.num_kv_splits is part of the public contract — hand
        # it a slice of the shared persistent buffer instead of allocating one
        # per decode step.
        num_kv_splits = self._num_kv_splits_dummy[:bs]

        self.num_kv_splits_2bit = num_kv_splits_2bit
        self.num_kv_splits_4bit = num_kv_splits_4bit

        self.forward_metadata = ForwardMetadata(
            attn_logits=attn_logits,
            attn_lse=attn_lse,
            max_extend_len=None,
            num_kv_splits=num_kv_splits,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            qo_indptr=None,
            custom_mask=None,
            mask_indptr=None,
            window_kv_indptr=None,
            window_kv_indices=None,
            window_num_kv_splits=None,
            window_kv_offsets=None,
        )

    def init_cuda_graph_state(self, max_bs, max_num_tokens, **kwargs):
        super().init_cuda_graph_state(max_bs, max_num_tokens, **kwargs)
        self.cuda_graph_num_kv_splits_2bit = torch.zeros(
            (max_bs,), dtype=torch.int32, device=self.device,
        )
        self.cuda_graph_num_kv_splits_4bit = torch.zeros(
            (max_bs,), dtype=torch.int32, device=self.device,
        )
        # int32 partitioned kv_indices for the decode kernel (virtual slot ids
        # always fit; halves the kernel's index traffic + address math). The
        # decode graphs capture this buffer's address; every replay path below
        # writes the partitioned indices into it. Pre-filled with virt_offset,
        # NOT zeros: the capture-time dummy pass reads this buffer as-is, and
        # index 0 would make the INT4 branch compute phys4 = -virt_offset →
        # OOB → sticky CUDA fault (surfacing as a cublas error in the next
        # GEMM). virt_offset maps to physical slot 0, which is the pools'
        # padded dummy row.
        self.cuda_graph_kv_indices_i32 = torch.full(
            self.cuda_graph_kv_indices.shape,
            self.virt_offset,
            dtype=torch.int32,
            device=self.device,
        )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        # Since v0.5.15, SGLang calls this single hook for both CUDA-graph
        # capture and replay (in_capture selects the phase); the older
        # init_forward_metadata_{capture,replay}_cuda_graph methods are no
        # longer called, so per-batch split counts must be set here.
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens
        forward_mode = forward_batch.forward_mode
        spec_info = forward_batch.spec_info

        if in_capture:
            super().init_forward_metadata_out_graph(forward_batch, in_capture=True)
            if forward_mode.is_decode_or_idle():
                # Point to persistent buffers so CUDA graph captures their
                # addresses. Dummy values are fine for capture; real values are
                # set during replay.
                self.num_kv_splits_2bit = self.cuda_graph_num_kv_splits_2bit
                self.num_kv_splits_4bit = self.cuda_graph_num_kv_splits_4bit
                self.cuda_graph_num_kv_splits_2bit[:bs].zero_()
                self.cuda_graph_num_kv_splits_4bit[:bs].fill_(1)
                # Decode graphs read the int32 partitioned indices buffer;
                # every replay path fills it.
                self.forward_metadata.kv_indices = self.cuda_graph_kv_indices_i32
            return

        # Fast path for the hot decode-with-CUDA-graph case. Skips the parent's
        # create_flashinfer_kv_indices_triton (whose output the fused partition
        # kernel would immediately overwrite) and the parent's get_num_kv_splits
        # (whose output the mixed-bw decode kernel doesn't consume — it reads
        # num_kv_splits_2bit/4bit instead). Saves ~25-30us/decode step.
        # Safe to bypass the parent's replay body: its two side effects are
        # v2p translation (no-op — the mixed-bw allocator has no
        # translate_kv_loc) and the SWA refill (no-op — not an SWAKVPool).
        use_fast_path = (
            forward_mode.is_decode_or_idle()
            and spec_info is None
            and self.cuda_graph_n_2bit_per_req is not None
        )
        if use_fast_path:
            kv_indptr = self.kv_indptr
            kv_indptr[1 : bs + 1] = torch.cumsum(seq_lens[:bs], dim=0)
            # Fused: partition kv_indices AND emit the split counts straight into
            # the persistent CUDA-graph buffers in one launch — no separate
            # compute_mixed_bw_splits launch and no follow-up copy.
            _create_partitioned_kv_indices(
                self.req_to_token,
                req_pool_indices[:bs],
                seq_lens[:bs],
                kv_indptr[: bs + 1],
                self.cuda_graph_n_2bit_per_req,
                self.cuda_graph_kv_indices_i32,
                self.virt_offset,
                bs,
                out_2bit=self.cuda_graph_num_kv_splits_2bit[:bs],
                out_4bit=self.cuda_graph_num_kv_splits_4bit[:bs],
                max_kv_splits=self.max_kv_splits,
                grid_rows=bs * self._split_head_groups,
            )
            return

        super().init_forward_metadata_out_graph(forward_batch, in_capture=False)
        if forward_mode.is_decode_or_idle():
            # Partition the full kv into the int32 buffer the decode graph
            # captured. n_2bit_per_req can be None during the flashinfer
            # autotune dummy run; the wrapper handles that by allocating a
            # throwaway buffer.
            _partition_kv_indices_by_bitwidth(
                self.cuda_graph_kv_indices,
                self.kv_indptr,
                self.cuda_graph_n_2bit_per_req,
                self.virt_offset,
                bs,
                dst=self.cuda_graph_kv_indices_i32,
            )

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: "ForwardBatch",
        save_kv_cache=True,
        sinks=None,
    ):
        q = q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim)

        if layer.qk_head_dim != layer.v_head_dim:
            o = q.new_empty((q.shape[0], layer.tp_q_head_num * layer.v_head_dim))
        else:
            o = torch.empty_like(q)

        pool = self.token_to_kv_pool

        logits_soft_cap = logit_capping_mod(layer.logit_capping_method, layer.logit_cap)

        if save_kv_cache:
            pool.set_kv_buffer(layer, forward_batch.out_cache_loc, k, v)

        kv_indptr = self.forward_metadata.kv_indptr
        kv_indices = self.forward_metadata.kv_indices
        n_2bit_per_req = forward_batch.n_2bit_per_req
        num_kv_splits_2bit = self.num_kv_splits_2bit
        num_kv_splits_4bit = self.num_kv_splits_4bit

        (
            k2_buf,
            k2_scale_zp,
            _,
            _,
            k4_buf,
            k4_scale_zp,
            v4_buf,
            v4_scale_zp,
        ) = pool.get_raw_kv_buffers(layer.layer_id)
        # Decode wrapper takes the fused uint8 V2 buffer; it derives the
        # packed-data uint8 ptr and the int32 scale/zp ptr internally.
        v2_combined = pool.get_v2_combined_buffer(layer.layer_id)

        # n_2bit_per_req and the kv_splits pair are populated by the
        # partition kernel pass in init_forward_metadata, matching whichever
        # kv_indices view this layer reads.
        self.decode_attention_fwd_mixed_bw(
            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
            k2_buf,
            k2_scale_zp,
            v2_combined,
            k4_buf,
            k4_scale_zp,
            v4_buf,
            v4_scale_zp,
            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
            kv_indptr,
            kv_indices,
            self.forward_metadata.attn_logits,
            self.forward_metadata.attn_lse,
            self.forward_metadata.num_kv_splits,
            # The split budget this step's metadata was sized with (the eager
            # fast path shrinks it below self.max_kv_splits).
            self.forward_metadata.attn_logits.shape[2],
            layer.scaling,
            pool.virt_offset,
            pool.page_size,
            logit_cap=logits_soft_cap,
            sinks=sinks,
            xai_temperature_len=layer.xai_temperature_len,
            n_2bit_per_req=n_2bit_per_req,
            num_kv_splits_2bit=num_kv_splits_2bit,
            num_kv_splits_4bit=num_kv_splits_4bit,
        )

        return o

    # ==================================================================
    # Metadata: mixed-bw metadata, then plan the FlashInfer wrappers and
    # pre-compute prefix routing tensors for the hybrid extend path.
    # ==================================================================

    def _can_plan_hybrid(self, forward_batch: "ForwardBatch") -> bool:
        if not forward_batch.forward_mode.is_extend_without_speculative():
            return False
        return True

    def init_forward_metadata(self, forward_batch: "ForwardBatch"):
        self._init_mixed_bw_metadata(forward_batch)

        self._hybrid_extend_planned = False
        self._hybrid_prefix_planned = False
        self._num_prefix_tokens = 0
        self._k_prefix_scratch = None
        self._v_prefix_scratch = None
        self._set_kv_routing: Optional[MixedBWSetKVRouting] = None

        if not self._can_plan_hybrid(forward_batch):
            return

        # Build set_kv routing once per forward (instead of per-layer in
        # MixedBitwidthKVPool.set_kv_buffer). Cuts ~31% of per-layer
        # set_kv_buffer cost in mixed prefill (two nonzero() syncs +
        # indexing). Only valid when out_cache_loc + token_bitwidth_mask
        # are both available; falls back to per-layer routing otherwise.
        out_cache_loc = forward_batch.out_cache_loc
        bitwidth_mask = forward_batch.token_bitwidth_mask
        mixed_pool = self._mixed_bw_pool()
        if (
            out_cache_loc is not None
            and bitwidth_mask is not None
            and isinstance(mixed_pool, MixedBitwidthKVPool)
        ):
            self._set_kv_routing = MixedBWSetKVRouting.build(
                out_cache_loc,
                mixed_pool.virt_offset,
                mixed_pool.pool_2bit.page_size,
                mixed_pool.per_channel_keys,
            )

        bs = forward_batch.batch_size
        parent_qo_indptr = self.forward_metadata.qo_indptr  # int64, len bs+1
        parent_kv_indptr = self.forward_metadata.kv_indptr  # int64, len bs+1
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
        kv_indices = self.forward_metadata.kv_indices
        if (
            parent_kv_indptr is None
            or kv_indices is None
            or kv_indices.numel() == 0
        ):
            return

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

        # The per-layer gather kernels read `kv_indices` directly and self-filter
        # by bitwidth (slot < virt_offset → INT2, else INT4), writing each token
        # to output row == its position in `kv_indices`. No nonzero()/compaction
        # is needed here — which keeps init_forward_metadata sync-free. We only
        # need the token count (host-known from the tensor shape, no sync).
        num_prefix = int(kv_indices.shape[0])
        self._num_prefix_tokens = num_prefix

        # Prefix gather scratch. Shape is layer-invariant for the supported
        # extend path (qk_head_dim == v_head_dim, constant across layers), so we
        # allocate it once here and every layer's forward_extend overwrites and
        # reuses it — instead of allocating a fresh pair per layer.
        self._k_prefix_scratch = torch.empty(
            (num_prefix, self.num_kv_heads, self.qk_head_dim),
            dtype=self.q_data_type,
            device=self.device,
        )
        self._v_prefix_scratch = torch.empty(
            (num_prefix, self.num_kv_heads, self.v_head_dim),
            dtype=self.q_data_type,
            device=self.device,
        )

    # ==================================================================
    # forward_extend: hybrid FlashInfer prefill. Unsupported cases raise.
    # ==================================================================

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: "RadixAttention",
        forward_batch: "ForwardBatch",
        save_kv_cache=True,
        sinks=None,
    ):
        # There is no correct fused mixed-bw extend kernel; the hybrid prefill is
        # the only supported extend path. Anything it can't handle fails loudly
        # rather than silently mis-attending against the mixed-bw KV pool.
        if (
            not self._hybrid_extend_planned
            or sinks is not None
            or layer.is_cross_attention
            or layer.attn_type == AttentionType.ENCODER_ONLY
            or layer.qk_head_dim != layer.v_head_dim
        ):
            raise NotImplementedError(
                "TritonAttnBackendMixedBWHybrid.forward_extend only supports "
                "non-speculative extend with causal self-attention and "
                "qk_head_dim == v_head_dim (no sinks, cross-attention, or "
                "encoder-only attention). Got "
                f"hybrid_planned={self._hybrid_extend_planned}, "
                f"sinks={sinks is not None}, "
                f"cross_attention={layer.is_cross_attention}, "
                f"attn_type={layer.attn_type}, "
                f"qk_head_dim={layer.qk_head_dim}, v_head_dim={layer.v_head_dim}."
            )

        h_q = layer.tp_q_head_num
        h_k = layer.tp_k_head_num
        head_dim = layer.qk_head_dim
        v_head_dim = layer.v_head_dim
        logits_soft_cap = logit_capping_mod(
            layer.logit_capping_method, layer.logit_cap
        )

        pool = self.token_to_kv_pool
        assert isinstance(self._mixed_bw_pool(), MixedBitwidthKVPool)

        # 1. Persist new K/V into the mixed-bw cache via the pool. Routing to
        #    the INT2 vs INT4 sub-pool is driven by `token_bitwidth_mask` (set
        #    by the scheduler for image vs text tokens).
        if save_kv_cache:
            pool.set_kv_buffer(
                layer,
                forward_batch.out_cache_loc,
                k,
                v,
                bitwidth_mask=forward_batch.token_bitwidth_mask,
                routing=self._set_kv_routing,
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

        # 4. Fused gather + dequant of the prefix slots into a contiguous
        #    bf16/fp16 scratch buffer. Each row of (k_prefix, v_prefix) maps
        #    to one entry in the per-request prefix segment of `kv_indices`.
        #    The two kernels read `kv_indices` directly and self-filter by
        #    bitwidth, each writing only its own rows (output row == position
        #    in kv_indices). No precomputed slot/out_pos lists, so no nonzero
        #    sync was needed in init_forward_metadata.
        num_prefix = self._num_prefix_tokens
        kv_indices = self.forward_metadata.kv_indices
        # Reuse the per-forward scratch allocated in init_forward_metadata; every
        # layer fully overwrites it via the gather kernels below before use.
        k_prefix = self._k_prefix_scratch
        v_prefix = self._v_prefix_scratch

        (
            k2_buf,
            k2_scale_zp,
            v2_buf,
            v2_scale_zp,
            k4_buf,
            k4_scale_zp,
            v4_buf,
            v4_scale_zp,
        ) = pool.get_raw_kv_buffers(layer.layer_id)

        gather_dequant_int2_kv(
            kv_indices,
            self.virt_offset,
            num_prefix,
            k2_buf,
            k2_scale_zp,
            v2_buf,
            v2_scale_zp,
            k_prefix,
            v_prefix,
            page_size=self.page_size_kv,
            head_dim=head_dim,
        )
        gather_dequant_int4_kv(
            kv_indices,
            self.virt_offset,
            num_prefix,
            k4_buf,
            k4_scale_zp,
            v4_buf,
            v4_scale_zp,
            k_prefix,
            v_prefix,
            head_dim=head_dim,
        )

        # 5. Prefix attention via the second FlashInfer ragged wrapper.
        #    Queries are the new extend tokens; keys/values are the dequanted
        #    prefix. Non-causal because the prefix is fully visible to every
        #    query.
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
