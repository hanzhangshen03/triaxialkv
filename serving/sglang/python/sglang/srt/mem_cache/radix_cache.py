from __future__ import annotations

from sglang.srt.mem_cache.cache_init_params import CacheInitParams

"""
Copyright 2023-2024 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
The radix tree data structure for managing the KV cache.
"""

import heapq
import logging
import sys
import time
from array import array
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Iterator, List, Optional, Tuple, Union

import torch

logger = logging.getLogger(__name__)

from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefParams,
    DecLockRefResult,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.events import KVCacheEventMixin
from sglang.srt.mem_cache.session_radix_cache import SessionRadixCacheMixin
from sglang.srt.mem_cache.utils import (
    get_eviction_strategy,
    get_hash_str,
    split_node_hash_value,
)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


class RadixKey:
    """is_bigram=True: token_ids holds raw tokens (N+1 for N bigrams); slices share one boundary token."""

    __slots__ = ("token_ids", "extra_key", "is_bigram", "bitwidths", "limit")

    def __init__(
        self,
        token_ids: array[int],
        extra_key: Optional[str] = None,
        is_bigram: bool = False,
        bitwidths: Optional[List[int]] = None,
        limit: Optional[int] = None,
    ):
        # token ids sequence (raw ints in both modes)
        self.token_ids = token_ids
        # extra key (e.g. lora_id, cache_salt)
        self.extra_key = extra_key
        # bigram view over token_ids: length = max(0, len(token_ids) - 1)
        self.is_bigram = is_bigram
        # Optional per-token bitwidth (mixed-bw only). When set, prefix
        # matching compares (token_id, bitwidth) at each position — a
        # cached entry whose tokens were allocated under a stale
        # bitwidth assignment cannot be reused at a different one.
        # Same length as token_ids when set.
        self.bitwidths = bitwidths
        # Optional cap on raw tokens: behave as if token_ids were sliced to
        # token_ids[:limit], without the O(n) copy. None = use all tokens.
        self.limit = limit

    def _raw_len(self) -> int:
        n = len(self.token_ids)
        if self.limit is not None and self.limit < n:
            return self.limit
        return n

    def raw_token_ids(self) -> array:
        """token_ids honoring `limit` (copies only when capped)."""
        n = self._raw_len()
        t = self.token_ids
        return t if n == len(t) else t[:n]

    def __len__(self) -> int:
        n = self._raw_len()
        if self.is_bigram:
            return n - 1 if n > 0 else 0
        return n

    # TODO(Jialin): vectorize with numpy without PyLong boxing
    def __iter__(self) -> Iterator:
        t = self.token_ids
        n = self._raw_len()
        if self.is_bigram:
            for i in range(n - 1 if n > 0 else 0):
                yield (t[i], t[i + 1])
        elif n == len(t):
            yield from t
        else:
            for i in range(n):
                yield t[i]

    def __getitem__(self, idx: Union[int, slice]) -> RadixKey:
        # Normalize int -> 1-element slice so the rest handles one shape.
        if isinstance(idx, int):
            if idx < 0:
                idx += len(self)
            if idx < 0 or idx >= len(self):
                raise IndexError(f"RadixKey index out of range: {idx}")
            idx = slice(idx, idx + 1)
        start, stop, step = idx.indices(len(self))
        if step != 1:
            raise ValueError("RadixKey slice step must be 1")

        bw = self.bitwidths
        if self.is_bigram:
            # bigrams [start, stop) span raw tokens [start, stop + 1);
            # empty slice -> empty raw tokens (not a dangling boundary token).
            if stop > start:
                raw = self.token_ids[start : stop + 1]
                sliced_bw = bw[start : stop + 1] if bw is not None else None
            else:
                raw = array("q")
                sliced_bw = [] if bw is not None else None
            return RadixKey(raw, self.extra_key, is_bigram=True, bitwidths=sliced_bw)
        return RadixKey(
            self.token_ids[start:stop],
            self.extra_key,
            bitwidths=bw[start:stop] if bw is not None else None,
        )

    def __repr__(self) -> str:
        preview = self.token_ids[:10]
        return f"RadixKey(extra_key={self.extra_key!r}, token_ids={preview}{'...' if len(self.token_ids) > 10 else ''}, is_bigram={self.is_bigram})"

    def page_aligned(self, page_size: int) -> RadixKey:
        if page_size == 1:
            return self
        aligned_len = len(self) // page_size * page_size
        return self[:aligned_len]

    def maybe_to_bigram_view(
        self,
        is_eagle: bool,
        value: Optional[torch.Tensor] = None,
    ) -> Tuple[RadixKey, Optional[torch.Tensor]]:
        # O(1): flip the bigram flag instead of materializing a tuple list.
        # value is paired with raw tokens and gets truncated to the bigram count.
        if is_eagle and not self.is_bigram:
            self.is_bigram = True
            if value is not None:
                value = value[: len(self)]
        return self, value

    def _check_compatible(self, other: RadixKey) -> None:
        if self.extra_key != other.extra_key:
            raise ValueError(
                f"RadixKey operations require matching extra_key, but got "
                f"{self.extra_key=} != {other.extra_key=}"
            )

    def _compare_bitwidths(self, other: RadixKey) -> bool:
        """Whether to compare bitwidths during prefix matching.

        Both sides must opt in (have bitwidths set). One-sided bitwidths fall
        back to token-only matching to keep non-mixed-bw and legacy callers
        transparent.
        """
        return self.bitwidths is not None and other.bitwidths is not None

    def match(
        self,
        other: RadixKey,
        page_size: int = 1,
        alloc_page_size: Optional[int] = None,
    ) -> int:
        """Logical-unit prefix length shared with ``other``. Result is rounded down to ``page_size``.

        When both sides carry ``bitwidths``, positions must agree on
        (token_id, bitwidth): a cached entry allocated under a stale bitwidth
        assignment cannot be reused at a different one.

        ``alloc_page_size`` (mixed-bw only) additionally walks the result back
        to the last position whose running 2-bit count is a multiple of it, so
        any partial match exposed via ``_split_node`` lands on a 4-bit page
        boundary in the request's slot allocation and the two halves never
        share a physical page — which is what makes page-id-based ``free()``
        safe without a refcount. By induction every tree node starts at an
        aligned position, so the per-node count restarted from 0 here stays
        consistent with the chain-cumulative count.
        """
        self._check_compatible(other)
        t0, t1 = self.token_ids, other.token_ids
        assert type(t0) is type(t1), (type(t0), type(t1))
        n = min(len(t0), len(t1))

        # Exponential search for the first diverging token: gallop in doubling
        # windows (one C-level slice compare each), then binary-search the window
        # holding the divergence -- no per-token Python loop on long shared prefixes.
        matched_tokens = n
        lo = 0
        step = 1
        while lo < n:
            hi = lo + step if lo + step < n else n
            if t0[lo:hi] != t1[lo:hi]:
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if t0[lo:mid] == t1[lo:mid]:
                        lo = mid
                    else:
                        hi = mid
                matched_tokens = lo
                break
            lo = hi
            step *= 2

        compare_bw = self._compare_bitwidths(other)
        if compare_bw:
            # Tokens can agree where bitwidths diverge; cap the match at the
            # first differing bitwidth. Slice compare first so the common
            # all-equal case stays at C speed.
            b0, b1 = self.bitwidths, other.bitwidths
            m = min(matched_tokens, len(b0), len(b1))
            matched_tokens = min(matched_tokens, m)
            if b0[:m] != b1[:m]:
                for i in range(m):
                    if b0[i] != b1[i]:
                        matched_tokens = i
                        break

        if self.is_bigram:
            matched = max(0, min(matched_tokens - 1, len(self), len(other)))
        else:
            matched = min(matched_tokens, len(self), len(other))
        if page_size > 1:
            matched = (matched // page_size) * page_size

        if compare_bw and alloc_page_size is not None and alloc_page_size > 1:
            matched = self._align_to_alloc_page(matched, page_size, alloc_page_size)
        return matched

    def _align_to_alloc_page(
        self, matched: int, page_size: int, alloc_page_size: int
    ) -> int:
        """Largest prefix of ``matched`` whose 2-bit token count is alloc-page aligned."""
        bw = self.bitwidths
        step = page_size if page_size > 1 else 1
        cum_2bit = 0
        last_aligned = 0
        for i in range(0, matched, step):
            cum_2bit += sum(1 for b in bw[i : i + step] if b == 2)
            if cum_2bit % alloc_page_size == 0:
                last_aligned = i + step
        return min(last_aligned, matched)

    def child_key(self, page_size: int = 1):
        """Hashable dict-key for the first ``page_size`` logical units, namespaced by ``extra_key``."""
        t = self.token_ids
        if self.is_bigram:
            if page_size == 1:
                plain = (t[0], t[1])
            else:
                plain = tuple((t[j], t[j + 1]) for j in range(page_size))
        else:
            plain = t[0] if page_size == 1 else tuple(t[:page_size])
        # Include bitwidths in the trie child-key when set, so different
        # bitwidth patterns over the same token prefix get disjoint subtrees.
        # Avoids always-partial matches that would otherwise force a split on
        # every cross-turn lookup with a different calibrator assignment.
        if self.bitwidths is not None:
            bw = self.bitwidths
            bw_key = bw[0] if page_size == 1 else tuple(bw[:page_size])
            plain = (plain, bw_key)
        return plain if self.extra_key is None else (self.extra_key, plain)

    def hash_page(self, start: int, end: int, prior_hash: Optional[str] = None) -> str:
        """SHA256 for logical units [start, end); bigram mode feeds overlapping (t_i, t_{i+1}) byte pairs."""
        hash_value = get_hash_str(self[start:end], prior_hash)
        assert isinstance(hash_value, str)
        return hash_value


class TreeNode:

    counter = 0

    def __init__(self, id: Optional[int] = None, priority: int = 0):
        self.children = defaultdict(TreeNode)
        self.parent: TreeNode = None
        self.key: RadixKey = None
        self.value: Optional[torch.Tensor] = None
        self.lock_ref = 0
        self.last_access_time = time.monotonic()
        self.creation_time = time.monotonic()

        self.hit_count = 0
        # indicating the node is locked to protect from eviction
        # incremented when the node is referenced by a storage operation
        self.host_ref_counter = 0
        # store the host indices of KV cache
        self.host_value: Optional[torch.Tensor] = None
        self.write_through_pending_id: Optional[int] = None
        # store hash values of each pages
        self.hash_value: Optional[List[str]] = None
        # priority for priority-aware eviction
        self.priority = priority

        self.id = TreeNode.counter if id is None else id
        TreeNode.counter += 1

    @property
    def evicted(self):
        return self.value is None

    @property
    def backuped(self):
        return self.host_value is not None

    def protect_host(self):
        """Protect the host value from eviction."""
        self.host_ref_counter += 1

    def release_host(self):
        """Release the host value, allowing it to be evicted."""
        if self.host_ref_counter > 0:
            self.host_ref_counter -= 1
        else:
            raise RuntimeError("Host reference counter is already zero.")

    def get_last_hash_value(self) -> Optional[str]:
        """Returns the hash value of the last page in this node."""
        if self.hash_value is None or len(self.hash_value) == 0:
            return None
        return self.hash_value[-1]

    def get_prefix_hash_values(self, node: TreeNode) -> List[str]:
        if node is None or node.hash_value is None:
            return []

        return node.get_prefix_hash_values(node.parent) + node.hash_value

    def __lt__(self, other: TreeNode):
        return self.last_access_time < other.last_access_time


class RadixCache(SessionRadixCacheMixin, KVCacheEventMixin, BasePrefixCache):
    def __init__(self, params: CacheInitParams):
        self.disable = params.disable
        self.req_to_token_pool = params.req_to_token_pool
        self.token_to_kv_pool_allocator = params.token_to_kv_pool_allocator
        self.page_size = params.page_size
        self.enable_kv_cache_events = params.enable_kv_cache_events
        self.enable_session_radix_cache = params.enable_session_radix_cache
        self.is_eagle = params.is_eagle
        self.disable_finished_insert = params.disable_finished_insert
        self.eviction_policy = params.eviction_policy.lower()

        self.kv_event_queue = []

        if params.enable_metrics:
            self.init_metrics_collector()

        if self.token_to_kv_pool_allocator:
            dev = self.token_to_kv_pool_allocator.device
            if isinstance(dev, (str, torch.device)):
                self.device = torch.device(dev)
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device("cpu")

        # The allocator's page_size may differ from the radix tree page_size
        # (e.g., mixed-bitwidth allocator uses 32 but triton backend forces
        # tree page_size=1).  We round prefix matches to the coarser of the
        # two so that shared prefix nodes never split a physical KV page.
        alloc_ps = self.token_to_kv_pool_allocator.page_size if self.token_to_kv_pool_allocator else self.page_size
        self.sharing_page_size = max(self.page_size, alloc_ps)

        from sglang.srt.mem_cache.mixed_bitwidth_memory_pool import (
            MixedBitwidthAllocator,
        )

        if isinstance(self.token_to_kv_pool_allocator, MixedBitwidthAllocator):
            self._mixed_pool_virt_offset = (
                self.token_to_kv_pool_allocator.virt_offset
            )
        else:
            self._mixed_pool_virt_offset = None
        self._evictable_2bit = 0
        self._evictable_4bit = 0
        # Mixed-bw: alignment-aware match so any future split lands at a 4-bit
        # page boundary (no partial-page sharing across tree nodes → vanilla
        # page-id-based free is safe). None disables the extra walk-back.
        self.alloc_page_size = (
            alloc_ps if self._mixed_pool_virt_offset is not None else None
        )

        self.eviction_strategy = get_eviction_strategy(self.eviction_policy)

        self.evictable_leaves = set()

        self.reset()

    @classmethod
    def create_simulated(
        self,
        disable: bool = False,
        mock_allocator: Optional[Any] = None,
        page_size: int = 1,
        enable_kv_cache_events: bool = False,
    ) -> RadixCache:
        """Init a radix cache without memory pools for simulation purpose."""
        params = CacheInitParams(
            disable=disable,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=mock_allocator,
            page_size=page_size,
            enable_kv_cache_events=enable_kv_cache_events,
        )
        return RadixCache(params)

    ##### Public API #####

    def reset(self):
        # Initialize root with minimum priority so any real priority overrides it
        self.root_node = TreeNode(priority=-sys.maxsize)
        self.root_node.key = RadixKey(token_ids=array("q"), extra_key=None)
        self.root_node.value = []
        self.root_node.host_value = []
        self.root_node.lock_ref = 1
        self.root_node.hash_value = []
        self.evictable_size_ = 0
        self.protected_size_ = 0
        self._evictable_2bit = 0
        self._evictable_4bit = 0
        self.evictable_leaves.clear()
        self._reset_session_radix_state()
        self._empty_match_result = MatchResult(
            device_indices=torch.empty(
                (0,),
                dtype=torch.int64,
                device=self.device,
            ),
            last_device_node=self.root_node,
            last_host_node=self.root_node,
            best_match_node=self.root_node,
        )
        self._record_all_cleared_event()

    def _derive_bitwidths_from_values(
        self, values: torch.Tensor
    ) -> Optional[List[int]]:
        """Compute per-token bitwidth (2 or 4) from slot indices.

        Mixed-bw only — slots below ``virt_offset`` live in the 2-bit pool,
        the rest in the 4-bit pool. Returns None for non-mixed-bw caches so
        the caller can pass it straight through to RadixKey without
        accidentally enabling bitwidth-aware matching elsewhere.

        Costs one GPU→CPU sync per call. Acceptable on the
        cache_*_req paths since they run once per request boundary.
        """
        if self._mixed_pool_virt_offset is None:
            return None
        is_2bit = (values < self._mixed_pool_virt_offset).to(torch.int8)
        # 2 for 2-bit slots, 4 for 4-bit slots.
        return (is_2bit * (-2) + 4).tolist()

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        """Find the longest cached prefix of ``key`` in the radix tree.

        The logical namespace for prefix matching is determined by both the
        token id sequence and the optional ``extra_key`` carried by ``RadixKey``.
        Entries that share identical leading token ids but have *different*
        ``extra_key`` values are intentionally kept disjoint and never share
        prefix nodes. This is useful to:

        * Isolate KV cache lines for different LoRA / adapter IDs.
        * Separate requests that intentionally should not share state (e.g.,
          different sampling salt, cache version, or retrieval augmentation
          context) by supplying a distinct ``extra_key``.

        Args:
            params (MatchPrefixParams): Parameters containing the lookup key
                with a list of token ids and an optional ``extra_key`` namespace tag.
                If ``page_size > 1`` the length is internally truncated to a multiple
                of ``page_size`` before matching. Passing an empty key returns an
                empty result with the root as the last node.

        Returns:
            MatchResult: ``device_indices`` is a 1-D ``torch.int64`` tensor of
            the concatenated KV cache indices corresponding to the longest
            cached prefix (may be length 0).
            ``last_device_node`` and ``last_host_node`` (currently the same) are the tree node objects
            representing the terminal node of the matched prefix. This method
            may mutate internal structure by splitting an existing node if the
            match ends inside a stored segment.

        Internal updates:
            * Refreshes access metadata (timestamps) used by the
                configured eviction strategy.
            * If the lookup ends inside a stored segment the node is split once
                to expose a precise boundary; this structural refinement improves
                subsequent match efficiency and does not duplicate data.
        """
        key = params.key
        key, _ = key.maybe_to_bigram_view(self.is_eagle)

        if self.disable or len(key) == 0:
            return self._empty_match_result

        # Truncate input to the coarser of tree and allocator page sizes
        # so prefix sharing never splits a physical KV page.
        key = key.page_aligned(self.sharing_page_size)

        if len(key) == 0:
            return self._empty_match_result

        value, last_node = self._match_prefix_helper(self.root_node, key)
        if value:
            value = torch.cat(value)
        else:
            value = self._empty_match_result.device_indices

        # Mixed-bw alignment is enforced at INSERT time (the tree only ever
        # stores aligned content) and at MATCH time via the alloc_page_size
        # walk-back in RadixKey.match (which only walks to aligned
        # positions). No post-match truncation needed.

        return MatchResult(
            device_indices=value,
            last_device_node=last_node,
            last_host_node=last_node,
            best_match_node=last_node,
        )

    def insert(self, params: InsertParams) -> InsertResult:
        if self.disable:
            return InsertResult(prefix_len=0)

        key = params.key
        value = params.value
        priority = params.priority
        chunked = params.chunked

        key, value = key.maybe_to_bigram_view(self.is_eagle, value)
        key = key.page_aligned(self.page_size)
        if value is not None:
            value = value[: len(key)]
        else:
            # Debug/test fallback: use token ids themselves as values.
            value = torch.tensor(key.token_ids[: len(key)], dtype=torch.int64)

        prefix_len, last_node, bailed = self._insert_helper(
            self.root_node, key, value, priority, chunked
        )
        return InsertResult(
            prefix_len=prefix_len, last_device_node=last_node, bailed=bailed
        )

    def _aligned_insert_len(self, values: torch.Tensor) -> int:
        """Largest K (in tokens) for which inserting ``values[:K]`` into the
        tree preserves whole-page ownership in both the 2-bit and 4-bit
        pools.

        Required: K is a multiple of ``sharing_page_size``, and (for
        mixed-bw) the running 2-bit count at K is a multiple of the
        allocator's ``page_size``. Both conditions together ensure the
        4-bit count at K is also page-aligned (= K minus a multiple of
        page_size = multiple of page_size). Combined with the inductive
        invariant that every previously inserted node ended on aligned
        boundaries, the request's slots for ``[0:K)`` cover whole physical
        pages, and so does any future split at an sps boundary inside the
        new node — no partial-page sharing across tree nodes.

        For non-mixed-bw allocators this falls back to the standard
        ``len // sps * sps`` truncation.
        """
        n = values.numel() if isinstance(values, torch.Tensor) else len(values)
        sps = self.sharing_page_size
        n_sps = (n // sps) * sps
        if n_sps == 0:
            return 0
        if self._mixed_pool_virt_offset is None:
            return n_sps

        alloc_ps = self.token_to_kv_pool_allocator.page_size
        virt = self._mixed_pool_virt_offset
        chunks = values[:n_sps].view(-1, sps)
        n_2bit_per_chunk = (chunks < virt).sum(dim=1)
        cum_2bit = torch.cumsum(n_2bit_per_chunk, dim=0)
        aligned = cum_2bit % alloc_ps == 0
        if not aligned.any():
            return 0
        last_aligned_chunk = int(aligned.nonzero(as_tuple=True)[0][-1].item())
        return (last_aligned_chunk + 1) * sps

    def _aligned_insert(
        self, token_ids: list, kv_indices: torch.Tensor, extra_key: Optional[str]
    ) -> Tuple[RadixKey, torch.Tensor]:
        """Truncate key/slots to the longest whole-page-aligned prefix and
        build the matching ``RadixKey``.

        Aligns to whole pages in BOTH the 2-bit and 4-bit pools for mixed-bw
        (the longest prefix where every sps chunk-boundary's cum_n_2bit is a
        multiple of the allocator's page_size), or to the ``sharing_page_size``
        boundary otherwise. The caller is responsible for freeing the tail past
        ``len(radix_key)``.
        """
        sps_aligned = RadixKey(
            token_ids, extra_key, is_bigram=self.is_eagle
        ).page_aligned(self.sharing_page_size)
        sps_aligned_values = kv_indices[: len(sps_aligned)].to(
            dtype=torch.int64, copy=True
        )
        aligned_len = self._aligned_insert_len(sps_aligned_values)
        radix_key = sps_aligned[:aligned_len]
        values = sps_aligned_values[:aligned_len]
        # Mixed-bw only; None for every other allocator (and for eagle, where
        # bigram keys are never paired with a mixed-bw pool).
        radix_key.bitwidths = self._derive_bitwidths_from_values(values)
        return radix_key, values

    def _walk_chain_for_key(self, key: RadixKey):
        """Walk the tree chain along ``key`` and return (slot indices,
        last_node). Same semantics as the public ``match_prefix`` but
        lighter (no MatchPrefixParams wrapper). Used by ``cache_unfinished_req``
        to recover the slot chain after insert.
        """
        key, _ = key.maybe_to_bigram_view(self.is_eagle)
        key = key.page_aligned(self.sharing_page_size)
        if len(key) == 0:
            return (
                torch.empty((0,), dtype=torch.int64, device=self.device),
                self.root_node,
            )
        value, last_node = self._match_prefix_helper(self.root_node, key)
        if value:
            value = torch.cat(value)
        else:
            value = torch.empty((0,), dtype=torch.int64, device=self.device)
        return value, last_node

    def cache_finished_req(self, req: Req, is_insert: bool = True):
        """Cache request when it finishes."""
        # In deterministic mode, disable finished request insertion to radix cache
        if self.disable_finished_insert:
            is_insert = False

        kv_committed_len = req.pop_committed_kv_cache()
        if self.disable:
            kv_indices = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, :kv_committed_len
            ]
            self.token_to_kv_pool_allocator.free(kv_indices)
            return

        token_ids = (req.origin_input_ids + req.output_ids)[:kv_committed_len]
        kv_indices = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, : len(token_ids)
        ]

        # Align to whole pages in BOTH 2-bit and 4-bit pools for mixed-bw,
        # or to sps boundary otherwise. Tail beyond key_len is freed below.
        radix_key, values = self._aligned_insert(
            token_ids, kv_indices, req.extra_key
        )
        key_len = len(radix_key)

        # Radix Cache takes one ref in memory pool
        if is_insert:
            priority = getattr(req, "priority", 0) or 0
            result = self.insert(
                InsertParams(key=radix_key, value=values, priority=priority)
            )
            session_leaf = result.last_device_node
            new_prefix_len = result.prefix_len
            # Free the duplicates that were already in the tree
            self.token_to_kv_pool_allocator.free(
                kv_indices[req.cache_protected_len : result.prefix_len]
            )
            # If insert bailed (alignment-aware match returned 0 inside an
            # existing branch), the residual [new_prefix_len:len(keys)] is
            # still request-exclusive — not in any tree node — and would
            # leak unless freed here.
            if result.bailed:
                self.token_to_kv_pool_allocator.free(
                    kv_indices[new_prefix_len:key_len]
                )
        else:
            session_leaf = None
            self.token_to_kv_pool_allocator.free(
                kv_indices[req.cache_protected_len : key_len]
            )

        # Free the unaligned tail (tokens beyond the aligned-insert
        # boundary). For mixed-bw this is the portion past the largest
        # cum_n_2bit-aligned chunk; for vanilla it's the partial-page tail.
        self.token_to_kv_pool_allocator.free(kv_indices[key_len:])

        self._tag_session_leaf(req, radix_key, node=session_leaf)

        # Remove req slot release the cache lock
        if req.last_node is not None:
            self.dec_lock_ref(req.last_node)

    def cache_unfinished_req(self, req: Req, chunked=False):
        """Cache request when it is unfinished."""
        if self.disable:
            return

        token_ids = req.get_fill_ids()
        kv_indices = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, : len(token_ids)
        ]

        # Mixed-bw alignment: only insert the longest prefix where every sps
        # chunk-boundary's cum_n_2bit is a multiple of the allocator's
        # page_size. Tail past this stays in req_to_token/prefix_indices and
        # is reprocessed in the next chunked round (or freed at finish).
        radix_key, values = self._aligned_insert(
            token_ids, kv_indices, req.extra_key
        )

        # Radix Cache takes one ref in memory pool
        result = self.insert(
            InsertParams(
                key=radix_key,
                value=values,
                chunked=chunked,
                priority=getattr(req, "priority", 0) or 0,
            )
        )
        new_prefix_len = result.prefix_len

        self.token_to_kv_pool_allocator.free(
            kv_indices[req.cache_protected_len : new_prefix_len]
        )

        # Walk the chain back so we can update req_to_token to point at the
        # tree-shared slots. ``len(new_indices)`` equals ``len(radix_key)`` in
        # the normal case (insert created a new leaf for the residual). It
        # can be shorter when insert bailed mid-walk (alignment-aware match
        # returned 0 inside an existing tree branch); the residual stays
        # request-exclusive in req_to_token and rolls forward via
        # prefix_indices, exactly as for the unaligned tail. That possibility
        # is why theirs' exact-length assert is not reinstated here.
        new_indices, new_last_node = self._walk_chain_for_key(radix_key)

        self.req_to_token_pool.write(
            (req.req_pool_idx, slice(req.cache_protected_len, len(new_indices))),
            new_indices[req.cache_protected_len :],
        )

        # The cache_protected_len is not always equal to len(req.prefix_indices)
        # since for page_size > 1, the partial part is added to req.prefix_indices, but that part of kv indices is not added to the tree.
        # It should be freed in the next cache_unfinished_req and final cache_finished_req to avoid memory leak.
        # So we introduce this `cache_protected_len` field to make sure the partial part can be freed correctly.
        req.cache_protected_len = len(new_indices)

        self.dec_lock_ref(req.last_node)
        self.inc_lock_ref(new_last_node)

        # `req.prefix_indices` will be used in `PrefillAdder::add_chunked_req` later
        # - page_size != 1: there is a partial page at the end, keep the full kv_indices
        # - eagle case: bigram keys will only cache len - 1 kv indices
        if len(new_indices) < len(kv_indices):
            req.prefix_indices = torch.cat(
                [new_indices, kv_indices[len(new_indices) :]]
            )
        else:
            req.prefix_indices = new_indices

        req.last_node = new_last_node

        self._tag_session_leaf(req, radix_key, node=new_last_node)

    def pretty_print(self):
        self._print_helper(self.root_node, 0)
        print(f"#tokens: {self.total_size()}")

    def total_size(self):
        return self._total_size_helper()

    def evict(self, params: EvictParams) -> EvictResult:
        if self.disable:
            return EvictResult()

        start_time = time.perf_counter()

        if self._mixed_pool_virt_offset is not None and (
            params.num_tokens_2bit > 0 or params.num_tokens_4bit > 0
        ):
            return self._evict_mixed(params, start_time)

        num_tokens = params.num_tokens
        leaves = list(self.evictable_leaves)
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        while num_evicted < num_tokens and len(eviction_heap):
            _priority, x = heapq.heappop(eviction_heap)

            if self._mixed_pool_virt_offset is not None:
                n2, n4 = self._node_pool_split(x)
                self._evictable_2bit -= n2
                self._evictable_4bit -= n4

            self.token_to_kv_pool_allocator.free(x.value)
            num_evicted += len(x.value)
            self._delete_leaf(x)

            if len(x.parent.children) == 0 and x.parent.lock_ref == 0:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

            self._record_remove_event(x)

        self.update_eviction_metrics(num_evicted, start_time)
        return EvictResult(num_tokens_evicted=num_evicted)

    def _evict_mixed(self, params: EvictParams, start_time: float) -> EvictResult:
        """Pool-aware eviction for the mixed-bitwidth allocator.

        Each pool (2-bit / 4-bit) has its own target. Leaves are still visited
        in LRU order, but a popped node is *skipped* (left in the tree) when it
        only holds tokens for a pool whose target is already met. This stops a
        deficit in one pool from evicting cache that lives solely in the other.

        Eviction counts grow monotonically, so a node that helps no
        still-constrained pool now will not help later either — skipping it for
        the rest of this call is correct and the loop still terminates (one node
        is popped per iteration).
        """
        need_2bit = params.num_tokens_2bit
        need_4bit = params.num_tokens_4bit

        leaves = list(self.evictable_leaves)
        eviction_heap = [
            (self.eviction_strategy.get_priority(node), node) for node in leaves
        ]
        heapq.heapify(eviction_heap)

        num_evicted = 0
        evicted_2bit = 0
        evicted_4bit = 0
        while (evicted_2bit < need_2bit or evicted_4bit < need_4bit) and len(
            eviction_heap
        ):
            _priority, x = heapq.heappop(eviction_heap)

            n2, n4 = self._node_pool_split(x)
            # Only evict if this node relieves a pool that is still short.
            helps_2bit = evicted_2bit < need_2bit and n2 > 0
            helps_4bit = evicted_4bit < need_4bit and n4 > 0
            if not (helps_2bit or helps_4bit):
                continue

            self._evictable_2bit -= n2
            self._evictable_4bit -= n4

            self.token_to_kv_pool_allocator.free(x.value)
            num_evicted += len(x.value)
            evicted_2bit += n2
            evicted_4bit += n4
            self._delete_leaf(x)

            if len(x.parent.children) == 0 and x.parent.lock_ref == 0:
                new_priority = self.eviction_strategy.get_priority(x.parent)
                heapq.heappush(eviction_heap, (new_priority, x.parent))

            self._record_remove_event(x)

        self.update_eviction_metrics(num_evicted, start_time)
        return EvictResult(
            num_tokens_evicted=num_evicted,
            num_tokens_2bit_evicted=evicted_2bit,
            num_tokens_4bit_evicted=evicted_4bit,
        )

    def _node_pool_split(self, node: TreeNode):
        """Return (n_2bit, n_4bit) token count for a node's value.

        Prefers the per-token ``bitwidths`` carried by ``node.key`` — they are
        already on the CPU and sliced consistently with ``value`` across
        ``_split_node``, so the hot ``inc_lock_ref``/``dec_lock_ref`` chain
        walks and eviction avoid a GPU->CPU sync per node. Falls back to
        scanning the slot tensor only when bitwidths are absent.
        """
        if self._mixed_pool_virt_offset is None:
            return 0, 0
        bw = node.key.bitwidths if node.key is not None else None
        if bw is not None:
            n_2bit = sum(1 for b in bw if b == 2)
            return n_2bit, len(bw) - n_2bit
        v = node.value
        if v is None or (isinstance(v, (list, torch.Tensor)) and len(v) == 0):
            return 0, 0
        if isinstance(v, torch.Tensor):
            n_2bit = int((v < self._mixed_pool_virt_offset).sum().item())
        else:
            n_2bit = sum(1 for x in v if x < self._mixed_pool_virt_offset)
        return n_2bit, len(v) - n_2bit

    def inc_lock_ref(self, node: TreeNode) -> IncLockRefResult:
        if self.disable:
            return IncLockRefResult(delta=0)

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 0:
                self.evictable_size_ -= len(node.key)
                self.protected_size_ += len(node.key)
                delta -= len(node.key)
                if self._mixed_pool_virt_offset is not None:
                    n2, n4 = self._node_pool_split(node)
                    self._evictable_2bit -= n2
                    self._evictable_4bit -= n4
            node.lock_ref += 1
            self._update_leaf_status(node)
            node = node.parent
        return IncLockRefResult(delta=delta)

    def dec_lock_ref(
        self, node: TreeNode, params: Optional[DecLockRefParams] = None
    ) -> DecLockRefResult:
        if self.disable:
            return DecLockRefResult(delta=0)

        delta = 0
        while node != self.root_node:
            if node.lock_ref == 1:
                self.evictable_size_ += len(node.key)
                self.protected_size_ -= len(node.key)
                delta += len(node.key)
                if self._mixed_pool_virt_offset is not None:
                    n2, n4 = self._node_pool_split(node)
                    self._evictable_2bit += n2
                    self._evictable_4bit += n4
            node.lock_ref -= 1
            self._update_leaf_status(node)
            if node.parent is None:
                assert (
                    node is self.root_node
                ), "This request holds the node from another tree"
            node = node.parent
        return DecLockRefResult(delta=delta)

    def evictable_size(self):
        return self.evictable_size_

    def evictable_size_2bit(self):
        return self._evictable_2bit

    def evictable_size_4bit(self):
        return self._evictable_4bit

    def protected_size(self):
        # protected size refers to the size of the cache that is locked
        return self.protected_size_

    def all_values_flatten(self):
        values = []

        def _dfs_helper(node: TreeNode):
            for _, child in node.children.items():
                values.append(child.value)
                _dfs_helper(child)

        _dfs_helper(self.root_node)
        return torch.cat(values)

    ##### Internal Helper Functions #####

    def _match_prefix_helper(self, node: TreeNode, key: RadixKey):
        access_time = time.monotonic()
        node.last_access_time = access_time

        child_key = key.child_key(self.sharing_page_size)

        value = []
        while len(key) > 0 and child_key in node.children.keys():
            child = node.children[child_key]
            child.last_access_time = access_time
            prefix_len = child.key.match(
                key,
                page_size=self.sharing_page_size,
                alloc_page_size=self.alloc_page_size,
            )
            if prefix_len == 0:
                # Alignment-aware match returned 0 within the candidate
                # (tokens + bitwidths agreed at the first chunk so child_key
                # matched, but no aligned position exists in the matched
                # range). A split at 0 would inject an empty intermediate
                # node into the tree; instead, stop walking and return the
                # match accumulated up to this point.
                break
            if prefix_len < len(child.key):
                # Partial match inside this node — split at the match point.
                new_node = self._split_node(child.key, child, prefix_len)
                value.append(new_node.value)
                node = new_node
                break
            else:
                value.append(child.value)
                node = child
                key = key[prefix_len:]

                if len(key):
                    child_key = key.child_key(self.sharing_page_size)

        return value, node

    def _split_node(self, key: RadixKey, child: TreeNode, split_len: int):
        # new_node -> child
        # New node inherits child's priority (represents shared prefix)
        new_node = TreeNode(priority=child.priority)
        new_node.hit_count = child.hit_count
        new_node.children = {key[split_len:].child_key(self.sharing_page_size): child}
        new_node.parent = child.parent
        new_node.lock_ref = child.lock_ref
        new_node.key = child.key[:split_len]
        new_node.value = child.value[:split_len].clone()
        child.parent = new_node
        child.key = child.key[split_len:]
        child.value = child.value[split_len:].clone()
        new_node.parent.children[key.child_key(self.sharing_page_size)] = new_node

        # Split hash_value if it was already computed, otherwise leave as None
        new_node.hash_value, child.hash_value = split_node_hash_value(
            child.hash_value, split_len, self.page_size
        )

        return new_node

    def _inc_hit_count(self, node: TreeNode, chunked: bool = False):
        # Skip the hit count update for chunked requests to avoid self-referencing
        # inflation where a chunked request increments hit_count on nodes it created
        # in previous chunks.
        if chunked:
            return
        node.hit_count += 1

    def _insert_helper(
        self,
        node: TreeNode,
        key: RadixKey,
        value,
        priority: int = 0,
        chunked: bool = False,
    ):
        # Convert None priority to 0
        if priority is None:
            priority = 0
        access_time = time.monotonic()
        node.last_access_time = access_time
        # Update priority along the path (take max to propagate higher priority)
        node.priority = max(node.priority, priority)
        if len(key) == 0:
            return 0, node, False

        child_key = key.child_key(self.sharing_page_size)

        total_prefix_length = 0
        # ``bailed`` flips when alignment-aware key_match returns 0 inside a
        # candidate child: tokens + bitwidths match at the first sps chunk
        # (which is why ``child_key in node.children``), but no aligned
        # position exists within the candidate. Splitting at 0 would create
        # a degenerate empty parent and then loop forever (the split-off
        # child still answers to the same child_key). We refuse to enter
        # the candidate and stop the walk; the residual key/value isn't
        # added to the tree this round.
        bailed = False
        while len(key) > 0 and child_key in node.children.keys():
            candidate = node.children[child_key]
            candidate.last_access_time = access_time
            prefix_len = candidate.key.match(
                key,
                page_size=self.sharing_page_size,
                alloc_page_size=self.alloc_page_size,
            )
            if prefix_len == 0:
                bailed = True
                break
            node = candidate
            total_prefix_length += prefix_len
            key = key[prefix_len:]
            value = value[prefix_len:]

            if prefix_len < len(node.key):
                new_node = self._split_node(node.key, node, prefix_len)
                new_node.priority = max(new_node.priority, priority)
                self._inc_hit_count(new_node, chunked)
                node = new_node
            else:
                node.priority = max(node.priority, priority)
                self._inc_hit_count(node, chunked)
            if len(key):
                child_key = key.child_key(self.sharing_page_size)

        if not bailed and len(key):
            new_node = TreeNode(priority=priority)
            new_node.parent = node
            new_node.key = key
            new_node.value = value.clone()
            self._inc_hit_count(new_node, chunked)
            node.children[child_key] = new_node
            self.evictable_size_ += len(key)
            if self._mixed_pool_virt_offset is not None:
                n2, n4 = self._node_pool_split(new_node)
                self._evictable_2bit += n2
                self._evictable_4bit += n4
            self._update_leaf_status(node)
            self._update_leaf_status(new_node)
            # Hash will be computed lazily during event emission
            self._record_store_event(new_node)
            node = new_node
        return total_prefix_length, node, bailed

    def _print_helper(self, node: TreeNode, indent: int):
        """Prints the radix tree in a human-readable format."""
        stack = [(node, indent)]
        while stack:
            current_node, current_indent = stack.pop()
            print(
                " " * current_indent,
                len(current_node.key),
                current_node.key.token_ids[:10],
                f"r={current_node.lock_ref}",
            )
            for key, child in current_node.children.items():
                stack.append((child, current_indent + 2))

                assert key == child.key.child_key(
                    self.page_size
                ), f"{key=}, {child.key.child_key(self.sharing_page_size)=}"

    def _delete_leaf(self, node):
        key = node.key.child_key(self.sharing_page_size)
        v = node.parent.children.pop(key, None)
        assert v == node, f"parent does not have child key, {key}"

        self._discard_session_leaf(node)
        self.evictable_size_ -= len(node.key)
        if node in self.evictable_leaves:
            self.evictable_leaves.remove(node)
        self._update_leaf_status(node.parent)

    def _update_leaf_status(self, node: TreeNode):
        if node.evicted or node.lock_ref > 0:
            if node in self.evictable_leaves:
                self.evictable_leaves.remove(node)
            return

        for child in node.children.values():
            if not child.evicted:
                if node in self.evictable_leaves:
                    self.evictable_leaves.remove(node)
                return

        if node not in self.evictable_leaves:
            self.evictable_leaves.add(node)

    def _total_size_helper(self):
        total_size = 0
        stack = [self.root_node]
        while stack:
            current_node = stack.pop()
            total_size += len(current_node.value)
            for child in current_node.children.values():
                if child.evicted:
                    continue
                stack.append(child)
        return total_size


if __name__ == "__main__":
    tree = RadixCache.create_simulated()

    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 3]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 3]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 4, 5]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [1, 2, 4, 5, 6, 7]))))
    tree.insert(InsertParams(key=RadixKey(token_ids=array("q", [8, 9, 10, 11, 12]))))
    tree.pretty_print()

    print(
        tree.match_prefix(
            MatchPrefixParams(key=RadixKey(token_ids=array("q", [1, 2, 3, 13, 14])))
        )
    )
