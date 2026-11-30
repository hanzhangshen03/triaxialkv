"""
Mixed-bitwidth KV cache memory pool.

Manages two independent quantized KV cache pools (INT2 and INT4) with separate
memory management. Both pools use page_size=32. Tokens are routed to pools based
on modality (e.g., image → 2-bit, text → 4-bit).

Virtual index space:
  - 2-bit: [0, virt_offset)          → physical = loc
  - 4-bit: [virt_offset, ...)        → physical = loc - virt_offset
  where virt_offset = size_2bit + page_size (= size_2bit + 32)

Only full 32-token pages of image tokens get INT2 per-channel key quantization.
Residual image tokens and all text tokens use INT4 per-token quantization.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.allocator import (
    BaseTokenToKVPoolAllocator,
    PagedTokenToKVPoolAllocator,
)
from sglang.srt.utils import get_num_new_pages, next_power_of_2
from sglang.srt.layers.quantization.kvint2_utils import KVINT2QuantizeUtil
from sglang.srt.layers.quantization.kvint4_utils import KVINT4QuantizeUtil
from sglang.srt.mem_cache.memory_pool import (
    KVCache,
    MHATokenToKVPoolINT2,
    MHATokenToKVPoolINT4,
    unwrap_write_loc,
)

logger = logging.getLogger(__name__)
GB = 1024 * 1024 * 1024


@dataclass
class MixedBWSetKVRouting:
    """Per-forward routing tensors for the mixed-bw set_kv_buffer fast path.

    Built once per forward (not per layer) by the backend's
    init_forward_metadata. Eliminates two ``nonzero()`` syncs and the
    per-layer indexing/page-id math from every set_kv_buffer call.

    All tensors live on GPU.

    Fields use ``None`` to signal "this bitwidth has no tokens this step",
    so the per-layer call can skip the corresponding launches without any
    host-side ``.numel()`` check.
    """
    idx_2: Optional[torch.Tensor]       # int64 indices of 2-bit tokens in the input batch
    loc_2: Optional[torch.Tensor]       # int64 destination slots in INT2 pool
    page_ids_2: Optional[torch.Tensor]  # int64 page ids for K2 per-channel scatter
    idx_4: Optional[torch.Tensor]
    loc_4: Optional[torch.Tensor]
    per_channel_keys: bool              # mirrors pool.per_channel_keys

    @classmethod
    def build(
        cls,
        loc: torch.Tensor,
        virt_offset: int,
        page_size: int,
        per_channel_keys: bool,
    ) -> "MixedBWSetKVRouting":
        """Build routing once per forward from the full ``loc`` tensor. Pays
        two ``nonzero()`` syncs here so per-layer set_kv_buffer doesn't need
        to do it for every layer.
        """
        mask_2bit = loc < virt_offset
        idx_2 = mask_2bit.nonzero(as_tuple=True)[0]
        idx_4 = (~mask_2bit).nonzero(as_tuple=True)[0]
        n2 = idx_2.numel()
        n4 = idx_4.numel()

        loc_2 = loc[idx_2] if n2 > 0 else None
        loc_4 = loc[idx_4] - virt_offset if n4 > 0 else None
        page_ids_2 = (
            loc_2.reshape(-1, page_size)[:, 0] // page_size
            if (n2 > 0 and per_channel_keys)
            else None
        )
        return cls(
            idx_2=idx_2 if n2 > 0 else None,
            loc_2=loc_2,
            page_ids_2=page_ids_2,
            idx_4=idx_4 if n4 > 0 else None,
            loc_4=loc_4,
            per_channel_keys=per_channel_keys,
        )


# Block width for the fused alloc-extend mask scan. Two opposing costs: the
# per-block ``seen_2`` dependency makes latency scale with ceil(extend_len/BLOCK)
# iterations (favors larger), while a wider block means a deeper per-block cumsum
# and more registers / lower occupancy (favors smaller). A B200 sweep over
# {128,256,512,1024,2048,4096} x bs in {1,8,64} x ext in {512,2048,8192} found a
# clean optimum at 1024 — both smaller and larger regress (2048 was ~25% slower).
# Keep at 1024; re-sweep (don't guess) before changing.
_ALLOC_EXTEND_BLOCK = 1024


@triton.jit
def fused_mixed_alloc_extend_kernel(
    pre_lens_ptr,           # [bs] prefix lengths
    seq_lens_ptr,           # [bs] total lengths after extend
    last_loc_ptr,           # [bs] last virtual slot of each request's prefix
    n_2bit_ptr,             # [bs] number of 2-bit tokens in each request's extend
    free_pages_2bit_ptr,    # free page list for INT2 allocator
    free_pages_4bit_ptr,    # free page list for INT4 allocator
    bitmask_ptr,            # per-token bitwidth mask (2 or 4) for the extend tokens
    out_indices_ptr,        # output virtual indices for the extend tokens
    virt_offset,
    bs_upper: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)

    # ── Prefix sums across requests <= pid ──
    load_offset = tl.arange(0, bs_upper)
    sel = load_offset <= pid

    pre_all = tl.load(pre_lens_ptr + load_offset, mask=sel, other=0)
    seq_all = tl.load(seq_lens_ptr + load_offset, mask=sel, other=0)
    n2_all = tl.load(n_2bit_ptr + load_offset, mask=sel, other=0)

    ext_all = seq_all - pre_all
    n4_all = ext_all - n2_all
    seq4_all = pre_all + n4_all  # synthetic 4-bit seq_len per request

    # Per-request 4-bit new-page counts (matches alloc_extend_kernel math,
    # valid because 2-bit allocations are full pages so prefix % ps preserved).
    npa = (seq4_all + page_size - 1) // page_size
    npb = (pre_all + page_size - 1) // page_size
    nnp_all = npa - npb

    # ── Per-program scalars ──
    pre_len = tl.load(pre_lens_ptr + pid)
    seq_len = tl.load(seq_lens_ptr + pid)
    n_2bit_self = tl.load(n_2bit_ptr + pid)
    extend_len = seq_len - pre_len
    n_4bit_self = extend_len - n_2bit_self
    seq_len_4 = pre_len + n_4bit_self

    out_start = tl.sum(ext_all) - extend_len
    sum_n2 = tl.sum(n2_all)
    n2_page_start = (sum_n2 - n_2bit_self) // page_size

    nnp_self = (seq_len_4 + page_size - 1) // page_size - (
        pre_len + page_size - 1
    ) // page_size
    sum_nnp = tl.sum(nnp_all)
    new_page_start_loc = sum_nnp - nnp_self

    # 4-bit part boundaries (same formulas as alloc_extend_kernel).
    ceil_pre = ((pre_len + page_size - 1) // page_size) * page_size
    # tokens that fill the remainder of the last 4-bit page of the prefix
    num_part1 = tl.minimum(seq_len_4, ceil_pre) - pre_len
    # tokens that fill the new full 4-bit pages of the extend
    num_part2 = (seq_len_4 // page_size) * page_size - ceil_pre

    # Virtual -> physical last_loc for part 1.
    raw_ll = tl.load(last_loc_ptr + pid)
    last_loc_phys = tl.where(raw_ll >= virt_offset, raw_ll - virt_offset, -1)

    # Part 3: the trailing partial page of the 4-bit extend
    # Scalar part-3 page index (clamped for requests where nnp_self == 0
    # so the hoisted load targets a valid address even when unused).
    p3_idx = tl.maximum(new_page_start_loc + nnp_self - 1, 0)
    page_4_p3_scalar = tl.load(free_pages_4bit_ptr + p3_idx)

    seen_2 = 0  # running count of mask==2 candidates seen in prior blocks

    num_blocks = (extend_len + BLOCK - 1) // BLOCK
    for block_id in range(num_blocks):
        local = tl.arange(0, BLOCK)
        idx = block_id * BLOCK + local
        in_bounds = idx < extend_len

        bw = tl.load(bitmask_ptr + out_start + idx, mask=in_bounds, other=4)
        is_2_cand = (bw == 2) & in_bounds

        # The single cumsum: inclusive 2-bit-candidate count within the block.
        c = tl.cumsum(is_2_cand.to(tl.int32), axis=0)

        # Cap at n_2bit_self (safety net if mask has more 2s than CPU expected).
        is_2 = is_2_cand & (seen_2 + c <= n_2bit_self)
        is_4 = in_bounds & (~is_2)

        # Candidates are admitted in order until the 2-bit budget runs out, so
        # the slots already written before this block are exactly:
        used_2_before = tl.minimum(seen_2, n_2bit_self)
        budget = tl.maximum(n_2bit_self - seen_2, 0)
        # Every prior block is full, so block_id*BLOCK tokens precede this one.
        used_4_before = block_id * BLOCK - used_2_before

        blk_r2 = tl.minimum(c, budget)
        blk_r4 = (local + 1) - blk_r2

        # 0-indexed ranks within this request's 2-bit / 4-bit slices.
        k2 = used_2_before + blk_r2 - 1
        k4 = used_4_before + blk_r4 - 1

        # ── 2-bit slot: free_pages_2bit[n2_page_start + k2/ps] * ps + k2 % ps ──
        page_idx_2 = tl.maximum(n2_page_start + k2 // page_size, 0)
        page_2 = tl.load(free_pages_2bit_ptr + page_idx_2, mask=is_2, other=0)
        slot_2 = page_2 * page_size + (k2 % page_size)

        # ── 4-bit slot: 3-part select (part1 = old partial page, part2 = new
        # full pages, part3 = new trailing partial page is the implicit else).
        # in_part2 keeps the is_4 guard so the free_pages_4bit gather is only
        # issued for genuine 4-bit lanes (whose k4 indexes a valid page). ──
        in_part1 = is_4 & (k4 < num_part1)
        in_part2 = is_4 & (k4 >= num_part1) & (k4 < num_part1 + num_part2)

        slot_4_p1 = last_loc_phys + 1 + k4

        k4_rel2 = k4 - num_part1
        page_idx_4_p2 = tl.maximum(new_page_start_loc + k4_rel2 // page_size, 0)
        page_4_p2 = tl.load(free_pages_4bit_ptr + page_idx_4_p2, mask=in_part2, other=0)
        slot_4_p2 = page_4_p2 * page_size + (k4_rel2 % page_size)

        k4_rel3 = k4 - num_part1 - num_part2
        slot_4_p3 = page_4_p3_scalar * page_size + k4_rel3

        slot_4 = tl.where(
            in_part1, slot_4_p1, tl.where(in_part2, slot_4_p2, slot_4_p3)
        )

        out = tl.where(is_2, slot_2, slot_4 + virt_offset)
        tl.store(out_indices_ptr + out_start + idx, out, mask=in_bounds)

        seen_2 += tl.sum(is_2_cand.to(tl.int32))


class MixedBitwidthKVPool(KVCache):
    """KV cache with separate pools for 2-bit and 4-bit quantized tokens.

    Both pools use page_size=32. Uses a virtual index space with a gap:
      - 2-bit indices: [0, virt_offset)
      - 4-bit indices: [virt_offset, virt_offset + size_4bit + page_size)
      where virt_offset = size_2bit + page_size

    Attention kernels read the packed sub-pools directly; get_key_buffer /
    get_value_buffer return a freshly dequantized FP16 copy (tests/debug only).
    """

    def __init__(
        self,
        size_2bit: int,
        size_4bit: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        layer_num: int,
        device: str,
        enable_memory_saver: bool = False,
        per_channel_keys: bool = True,
        **kwargs,
    ):
        assert page_size == 32, f"Mixed-bitwidth KV cache requires page_size=32, got {page_size}"
        self.virt_offset = size_2bit + page_size

        # Initialize base with total virtual size
        super().__init__(
            size=size_2bit + size_4bit,
            page_size=page_size,
            dtype=dtype,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
        )
        self.size_2bit = size_2bit
        self.size_4bit = size_4bit
        self.head_num = head_num
        self.head_dim = head_dim
        self.per_channel_keys = per_channel_keys

        common_kwargs = dict(
            dtype=dtype,
            head_num=head_num,
            head_dim=head_dim,
            layer_num=layer_num,
            device=device,
            enable_memory_saver=enable_memory_saver,
        )

        self.pool_2bit = MHATokenToKVPoolINT2(
            size=size_2bit,
            page_size=page_size,
            per_channel_keys=per_channel_keys,
            **common_kwargs,
        )
        self.pool_4bit = MHATokenToKVPoolINT4(
            size=size_4bit, page_size=page_size, **common_kwargs
        )

        k_size_2, v_size_2 = self.pool_2bit.get_kv_size_bytes()
        k_size_4, v_size_4 = self.pool_4bit.get_kv_size_bytes()
        total_gb = (k_size_2 + v_size_2 + k_size_4 + v_size_4) / GB
        self.mem_usage = total_gb
        logger.info(
            f"MixedBitwidthKVPool allocated: "
            f"2-bit pool={size_2bit} tokens, 4-bit pool={size_4bit} tokens, "
            f"virt_offset={self.virt_offset}, page_size={page_size}, "
            f"total mem={total_gb:.2f} GB"
        )

    def get_kv_size_bytes(self):
        k2, v2 = self.pool_2bit.get_kv_size_bytes()
        k4, v4 = self.pool_4bit.get_kv_size_bytes()
        return k2 + k4, v2 + v4

    def _dequant_pool_into(self, pool, buf_slice, layer_id: int, is_key: bool):
        """Dequantize a sub-pool and copy the result into buf_slice."""
        sl = layer_id - pool.start_layer
        if is_key:
            # Per-channel INT2 keys use _get_key_buffer which already dequantizes
            if isinstance(pool, MHATokenToKVPoolINT2) and pool.per_channel_keys:
                dequant = pool._get_key_buffer(layer_id)
                buf_slice.copy_(dequant)
                return
            packed, scale_zp = pool.k_buffer[sl], pool.k_scale_zp_buffer[sl]
        else:
            packed, scale_zp = pool.v_buffer[sl], pool.v_scale_zp_buffer[sl]

        if isinstance(pool, MHATokenToKVPoolINT2):
            dequant = KVINT2QuantizeUtil.batched_dequantize(packed, scale_zp, group_size=32)
        else:
            dequant = KVINT4QuantizeUtil.batched_dequantize(packed, scale_zp, group_size=32)

        buf_slice.copy_(dequant)

    def _dequant_all(self, layer_id: int, is_key: bool) -> torch.Tensor:
        """Dequantize both sub-pools into a fresh FP16 tensor in virtual index
        space. Allocates per call; for tests/debugging only — the attention
        kernels read the packed sub-pools directly."""
        n4 = self.size_4bit + self.pool_4bit.page_size
        out = torch.empty(
            (self.virt_offset + n4, self.head_num, self.head_dim),
            dtype=torch.float16,
            device=self.device,
        )
        self._dequant_pool_into(self.pool_2bit, out[: self.virt_offset], layer_id, is_key)
        self._dequant_pool_into(self.pool_4bit, out[self.virt_offset :], layer_id, is_key)
        return out

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self._dequant_all(layer_id, is_key=True)

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self._dequant_all(layer_id, is_key=False)

    def get_kv_buffer(self, layer_id: int):
        return self.get_key_buffer(layer_id), self.get_value_buffer(layer_id)

    def get_v_head_dim(self) -> int:
        return self.head_dim

    def get_raw_kv_buffers(self, layer_id: int):
        k2, k2_scale_zp = self.pool_2bit.get_raw_keys_packed(layer_id)
        v2, v2_scale_zp = self.pool_2bit.get_raw_values_packed(layer_id)
        k4, k4_scale_zp = self.pool_4bit.get_raw_keys_packed(layer_id)
        v4, v4_scale_zp = self.pool_4bit.get_raw_values_packed(layer_id)

        return (
            k2,
            k2_scale_zp,
            v2,
            v2_scale_zp,
            k4,
            k4_scale_zp,
            v4,
            v4_scale_zp,
        )

    def get_v2_combined_buffer(self, layer_id: int):
        """Fused V2 buffer (uint8) — packed bytes + int32 scale/zp packs in
        one allocation. Used by the decode kernel wrapper which derives the
        uint8 packed pointer + int32 scale/zp pointer from this single tensor.
        """
        return self.pool_2bit.get_v2_combined_buffer(layer_id)

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        bitwidth_mask: Optional[torch.Tensor] = None,
        routing: Optional["MixedBWSetKVRouting"] = None,
        layer_id_override: Optional[int] = None,
        dcp_kv_mask: Optional[torch.Tensor] = None,
    ):
        """Route tokens to the correct pool based on virtual index.

        ``layer_id_override`` replaces ``layer.layer_id`` when the caller is a
        wrapping pool (HybridLinearKVPool) that already remapped the global
        layer id to this pool's compressed index; ``layer`` may then be None.

        ``loc_info`` is a ``KVWriteLoc`` or a bare loc tensor. The swa/full
        sub-pool locs are always None here: mixed-bitwidth is neither a hybrid
        SWA pool nor the unified pool, so only the generic ``loc`` applies.

        Uses fused Triton quantise+scatter kernels that accept fp16/bf16
        directly, fold the optional 1/scale multiply, and write results
        straight into pool buffers — zero temp allocation.

        Three modes:
        - ``routing`` is provided (prefill fast path): use precomputed
          per-forward routing tensors and skip the per-layer mask/nonzero.
          The hybrid backend builds these once in ``init_forward_metadata``.
        - ``bitwidth_mask`` is not None and ``routing`` is None
          (extend/prefill fallback): build routing from the mask via
          ``nonzero()``. Used by callers that don't precompute.
        - ``bitwidth_mask`` is None (decode): all tokens are 4-bit, single
          fused K+V scatter (CUDA-graph safe, no host syncs).
        """
        from sglang.srt.layers.attention.triton_ops.quantize_mixed_bw import (
            triton_quantize_int2_fused_kv_scatter,
            triton_quantize_int2_scatter,
            triton_quantize_int4_scatter_kv,
        )

        assert dcp_kv_mask is None, "DCP is not supported with the mixed-bw KV pool"
        if layer_id_override is not None:
            layer_id = layer_id_override
        else:
            layer_id = layer.layer_id

        loc, _, _ = unwrap_write_loc(loc_info)

        inv_k = (1.0 / k_scale) if k_scale is not None else 1.0
        inv_v = (1.0 / v_scale) if v_scale is not None else 1.0

        if routing is not None:
            # Prefill fast path: routing tensors precomputed once per forward
            # by the backend's init_forward_metadata. Skips both nonzero()
            # syncs and the per-layer indexing/page-id math.
            self._set_kv_buffer_with_routing(
                layer_id, cache_k, cache_v, routing, inv_k, inv_v,
                triton_quantize_int2_scatter,
                triton_quantize_int4_scatter_kv,
                triton_quantize_int2_fused_kv_scatter,
            )
            return

        if bitwidth_mask is not None:
            # Extend path fallback: build routing inline. Pays two
            # nonzero() syncs — acceptable for callers (e.g. unit tests)
            # that don't precompute.
            routing = MixedBWSetKVRouting.build(
                loc, self.virt_offset, self.pool_2bit.page_size,
                self.per_channel_keys,
            )
            self._set_kv_buffer_with_routing(
                layer_id, cache_k, cache_v, routing, inv_k, inv_v,
                triton_quantize_int2_scatter,
                triton_quantize_int4_scatter_kv,
                triton_quantize_int2_fused_kv_scatter,
            )
            return

        # Decode path: all tokens are 4-bit, CUDA-graph safe.
        loc_4 = loc - self.virt_offset
        sl = layer_id - self.pool_4bit.start_layer
        triton_quantize_int4_scatter_kv(
            cache_k, cache_v, loc_4,
            self.pool_4bit.k_buffer[sl],
            self.pool_4bit.k_scale_zp_buffer[sl],
            self.pool_4bit.v_buffer[sl],
            self.pool_4bit.v_scale_zp_buffer[sl],
            group_size=32,
            inv_k_scale=inv_k,
            inv_v_scale=inv_v,
        )

    def _set_kv_buffer_with_routing(
        self, layer_id, cache_k, cache_v, routing, inv_k, inv_v,
        triton_quantize_int2_scatter,
        triton_quantize_int4_scatter_kv,
        triton_quantize_int2_fused_kv_scatter,
    ):
        # ── 2-bit tokens ─────────────────────────────────────────
        if routing.idx_2 is not None:
            sl = layer_id - self.pool_2bit.start_layer
            if routing.per_channel_keys:
                # Fused single launch: per-token-group V + per-channel K, sharing
                # the per-(page,head) token tile. Halves the int2 launch count.
                triton_quantize_int2_fused_kv_scatter(
                    cache_k, cache_v,
                    routing.idx_2, routing.page_ids_2, routing.loc_2,
                    self.pool_2bit.k_buffer[sl],
                    self.pool_2bit.k_scale_zp_buffer[sl],
                    self.pool_2bit.v_buffer[sl],
                    self.pool_2bit.v_scale_zp_buffer[sl],
                    page_size=self.pool_2bit.page_size, group_size=32,
                    inv_k_scale=inv_k, inv_v_scale=inv_v,
                )
            else:
                triton_quantize_int2_scatter(
                    cache_v, routing.loc_2,
                    self.pool_2bit.v_buffer[sl],
                    self.pool_2bit.v_scale_zp_buffer[sl],
                    group_size=32, inv_scale=inv_v,
                    tok_idx=routing.idx_2,
                )
                triton_quantize_int2_scatter(
                    cache_k, routing.loc_2,
                    self.pool_2bit.k_buffer[sl],
                    self.pool_2bit.k_scale_zp_buffer[sl],
                    group_size=32, inv_scale=inv_k,
                    tok_idx=routing.idx_2,
                )

        # ── 4-bit tokens (single fused K+V scatter) ──────────────
        if routing.idx_4 is not None:
            sl = layer_id - self.pool_4bit.start_layer
            triton_quantize_int4_scatter_kv(
                cache_k, cache_v, routing.loc_4,
                self.pool_4bit.k_buffer[sl],
                self.pool_4bit.k_scale_zp_buffer[sl],
                self.pool_4bit.v_buffer[sl],
                self.pool_4bit.v_scale_zp_buffer[sl],
                group_size=32,
                inv_k_scale=inv_k,
                inv_v_scale=inv_v,
                tok_idx=routing.idx_4,
            )


class MixedBitwidthAllocator(BaseTokenToKVPoolAllocator):
    """Allocator for mixed-bitwidth KV cache with two paged sub-allocators.

    Both pools use page_size=32. Routes allocation to INT2 or INT4 pool
    based on per-request img_page_counts. Returns virtual indices.
    """

    def __init__(
        self,
        size_2bit: int,
        size_4bit: int,
        page_size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: MixedBitwidthKVPool,
        need_sort: bool,
    ):
        assert page_size == 32
        # Don't call super().__init__ directly since we manage sub-allocators
        self.size = size_2bit + size_4bit
        self.page_size = page_size
        self.dtype = dtype
        self.device = device
        self._kvcache = kvcache
        self.need_sort = need_sort
        self.size_2bit = size_2bit
        self.size_4bit = size_4bit
        self.virt_offset = kvcache.virt_offset

        self.alloc_2bit = PagedTokenToKVPoolAllocator(
            size_2bit, page_size, dtype, device,
            kvcache.pool_2bit, need_sort,
        )
        self.alloc_4bit = PagedTokenToKVPoolAllocator(
            size_4bit, page_size, dtype, device,
            kvcache.pool_4bit, need_sort,
        )

        self.free_pages = None
        self.release_pages = None
        self.is_not_in_free_group = True
        self.free_group = []

    def available_size(self):
        return min(self.alloc_2bit.available_size(), self.alloc_4bit.available_size())

    def available_size_2bit(self):
        return self.alloc_2bit.available_size()

    def available_size_4bit(self):
        return self.alloc_4bit.available_size()

    def debug_print(self) -> str:
        return (
            f"#2bit-available: {self.alloc_2bit.available_size()}, "
            f"#4bit-available: {self.alloc_4bit.available_size()}"
        )

    def get_kvcache(self):
        return self._kvcache

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        img_page_counts: Optional[list[int]] = None,
        token_bitwidth_mask: Optional[torch.Tensor] = None,
    ):
        """Allocate paged KV cache for extend, routing to 2-bit and 4-bit pools.

        last_loc is always in 4-bit space (>= virt_offset) or -1 for fresh
        requests, since 2-bit allocations are full pages and 4-bit tokens
        always occupy the tail of each extend.

        Because 2-bit allocations are always page-aligned (multiples of
        page_size), the actual prefix_lens / seq_lens produce identical
        page-boundary arithmetic in the Triton kernel and get_num_new_pages
        as the synthetic per-page values.  This lets us pass the tensors that
        already exist on each device and avoid all CPU↔GPU transfers.
        """
        ps = self.page_size

        # Fast path: all tokens go to 4-bit pool — zero CPU↔GPU syncs.
        if img_page_counts is None or all(c == 0 for c in img_page_counts):
            phys_ll = torch.where(
                last_loc >= self.virt_offset,
                last_loc - self.virt_offset,
                torch.full_like(last_loc, -1),
            )
            out = self.alloc_4bit.alloc_extend(
                prefix_lens, prefix_lens_cpu,
                seq_lens, seq_lens_cpu,
                phys_ll, extend_num_tokens,
            )
            if out is None:
                return None
            return out + self.virt_offset

        # Mixed allocation: split each request's extend tokens into 2-bit and 4-bit.
        extend_lens = seq_lens_cpu - prefix_lens_cpu
        bs = len(prefix_lens_cpu)

        # Per-request 2-bit / 4-bit token counts, entirely on CPU.
        #
        # `img_page_counts[i]` is produced by the scheduler as
        # `n_img_in_chunk_i // page_size` after `_page_align_bitwidths`,
        # so `img_page_counts[i] * page_size` already equals the exact
        # number of mask==2 tokens in request i's page-aligned extend.
        # The `torch.minimum(..., (extend_lens // ps) * ps)` clamp is a
        # cheap CPU safety net for callers (notably unit tests) that
        # over-specify `img_page_counts`.
        n_2bit = torch.tensor(img_page_counts, dtype=torch.int64) * ps
        n_2bit = torch.minimum(n_2bit, (extend_lens // ps) * ps)
        n_4bit = extend_lens - n_2bit

        assert token_bitwidth_mask is not None, (
            "mixed-bitwidth extend requires token_bitwidth_mask"
        )
        total_2bit = int(n_2bit.sum().item())
        total_4bit = int(n_4bit.sum().item())
        num_pages_2 = total_2bit // ps

        # CPU-side availability checks (mirrors alloc + alloc_extend).
        a2 = self.alloc_2bit
        a4 = self.alloc_4bit
        if a2.need_sort and num_pages_2 > len(a2.free_pages):
            a2.merge_and_sort_free()
        if num_pages_2 > len(a2.free_pages):
            return None

        if total_4bit > 0:
            synthetic_seq4_cpu = prefix_lens_cpu + n_4bit
            if a4.need_sort and (
                total_4bit // ps + bs + 1 > len(a4.free_pages)
            ):
                a4.merge_and_sort_free()
            num_new_pages_4 = get_num_new_pages(
                seq_lens=synthetic_seq4_cpu,
                page_size=ps,
                prefix_lens=prefix_lens_cpu,
            )
            if num_new_pages_4 > len(a4.free_pages):
                return None
        else:
            num_new_pages_4 = 0

        n_2bit_dev = n_2bit.to(self.device, non_blocking=True)
        out_indices = torch.empty(
            extend_num_tokens, dtype=torch.int64, device=self.device
        )

        fused_mixed_alloc_extend_kernel[(bs,)](
            prefix_lens,
            seq_lens,
            last_loc,
            n_2bit_dev,
            a2.free_pages,
            a4.free_pages,
            token_bitwidth_mask,
            out_indices,
            self.virt_offset,
            next_power_of_2(bs),
            ps,
            _ALLOC_EXTEND_BLOCK,
        )

        a2.free_pages = a2.free_pages[num_pages_2:]
        a4.free_pages = a4.free_pages[num_new_pages_4:]
        return out_indices

    def alloc_decode(
        self,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
    ):
        """Allocate one token per request for decode. All decode tokens are 4-bit.

        2-bit allocations are always full pages, so last_loc is either a valid
        4-bit virtual index (>= virt_offset) or the -1 sentinel for fresh
        requests.  sub + clamp maps both correctly: valid indices become
        physical offsets, -1 stays -1.
        """
        phys_last = (last_loc - self.virt_offset).clamp_(min=-1)
        out = self.alloc_4bit.alloc_decode(seq_lens, seq_lens_cpu, phys_last)
        if out is None:
            return None
        return out.add_(self.virt_offset)

    def alloc(self, need_size: int):
        """Default allocation: all tokens go to 4-bit pool."""
        idx_4bit = self.alloc_4bit.alloc(need_size)
        if idx_4bit is None:
            return None
        return idx_4bit + self.virt_offset

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        if not self.is_not_in_free_group:
            self.free_group.append(free_index)
            return

        mask_2bit = free_index < self.virt_offset
        mask_4bit = ~mask_2bit

        if mask_2bit.any():
            self.alloc_2bit.free(free_index[mask_2bit])
        if mask_4bit.any():
            self.alloc_4bit.free(free_index[mask_4bit] - self.virt_offset)

    def free_group_begin(self):
        self.is_not_in_free_group = False
        self.free_group = []

    def free_group_end(self):
        self.is_not_in_free_group = True
        if self.free_group:
            self.free(torch.cat(self.free_group))

    def clear(self):
        self.alloc_2bit.clear()
        self.alloc_4bit.clear()
        self.is_not_in_free_group = True
        self.free_group = []

    def backup_state(self):
        return [
            self.alloc_2bit.backup_state(),
            self.alloc_4bit.backup_state(),
        ]

    def restore_state(self, state):
        assert len(state) == 2
        self.alloc_2bit.restore_state(state[0])
        self.alloc_4bit.restore_state(state[1])

    def merge_and_sort_free(self):
        self.alloc_2bit.merge_and_sort_free()
        self.alloc_4bit.merge_and_sort_free()
