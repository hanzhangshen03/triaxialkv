"""Unit tests for mixed-bitwidth prefix caching in MambaRadixCache.

Covers the bitwidth-aware page alignment ported from the flat RadixCache:

* page-clean match/insert/split boundaries (RadixKey alloc-page walk-back)
* the bail path when no page-clean position exists inside a candidate node
* page-granular free safety, verified with a slot-ownership ledger that fails
  the test if a sub-pool page is ever freed while some of its slots are still
  owned by the tree or a request (double ownership would corrupt the KV
  cache), freed twice, or handed out twice
* per-pool evictable accounting and pool-targeted eviction
* the page-clean mamba track-boundary selection helper in schedule_batch
* the registry gate (--enable-mixed-bw-mamba-radix)
"""

import unittest
from array import array
from typing import List, Optional
from unittest.mock import MagicMock

import torch

from sglang.srt.managers.schedule_batch import (
    ScheduleBatch,
    _mixed_bw_is_page_clean_at,
    _mixed_bw_page_clean_track_len,
    _page_align_bitwidths,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.mamba_radix_cache import MambaRadixCache
from sglang.srt.mem_cache.mixed_bitwidth_memory_pool import MixedBitwidthAllocator
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils.common import Range
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")

PAGE = 32
CHUNK = 64


class LedgerMixedAllocator(MixedBitwidthAllocator):
    """CPU stand-in for MixedBitwidthAllocator with a slot-ownership ledger.

    Subclass so the isinstance() checks in MambaRadixCache fire; the real
    __init__ builds Triton-backed sub-allocators, so it is skipped entirely.

    ``free`` mirrors the production page-granular semantics (the WHOLE page
    containing any freed slot returns to the free list) and asserts the
    invariants whose violation is the silent-KV-corruption bug:
      * no slot is freed twice
      * no page is freed while another live slot still sits on it
      * no page is freed twice
      * no slot is handed out while still live
    """

    def __init__(self, size_2bit=64 * PAGE, size_4bit=64 * PAGE, device="cpu"):
        self.size = size_2bit + size_4bit
        self.page_size = PAGE
        self.device = device
        self.size_2bit = size_2bit
        self.size_4bit = size_4bit
        self.virt_offset = size_2bit + PAGE
        # physical page id pools (page 0 reserved, like the real paged allocator)
        self._free_pages_2 = list(range(1, size_2bit // PAGE + 1))
        self._free_pages_4 = list(range(1, size_4bit // PAGE + 1))
        # ledger: live *virtual* slot ids (handed out, not yet freed)
        self.live = set()

    # --- interface used by MambaRadixCache ---
    def available_size(self):
        return min(self.available_size_2bit(), self.available_size_4bit())

    def available_size_2bit(self):
        return len(self._free_pages_2) * PAGE

    def available_size_4bit(self):
        return len(self._free_pages_4) * PAGE

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return
        idx = [int(i) for i in free_index.reshape(-1).tolist()]
        for i in idx:
            assert i in self.live, f"double free of slot {i}"
            self.live.discard(i)
        pages_2 = sorted({i // PAGE for i in idx if i < self.virt_offset})
        pages_4 = sorted(
            {(i - self.virt_offset) // PAGE for i in idx if i >= self.virt_offset}
        )
        for p in pages_2:
            for s in range(p * PAGE, (p + 1) * PAGE):
                assert s not in self.live, (
                    f"2-bit page {p} freed while slot {s} is still owned "
                    f"(partial-page free -> double ownership)"
                )
            assert p not in self._free_pages_2, f"2-bit page {p} freed twice"
            self._free_pages_2.append(p)
        for p in pages_4:
            base = self.virt_offset + p * PAGE
            for s in range(base, base + PAGE):
                assert s not in self.live, (
                    f"4-bit page {p} freed while slot {s} is still owned "
                    f"(partial-page free -> double ownership)"
                )
            assert p not in self._free_pages_4, f"4-bit page {p} freed twice"
            self._free_pages_4.append(p)

    # --- test helper: allocate one request round for a bitwidth pattern ---
    def alloc_pattern(self, bitwidths: List[int], last_loc_4: Optional[int] = None):
        """Mirror fused alloc_extend semantics: 2-bit tokens fill fresh whole
        2-bit pages in order; 4-bit tokens continue the request's partial
        4-bit page (``last_loc_4``, virtual) then fresh pages. Returns
        (virtual slot tensor, new last 4-bit virtual loc)."""
        n2 = sum(1 for b in bitwidths if b == 2)
        assert n2 % PAGE == 0, "per-round 2-bit count must be page-aligned"
        out = []
        page2, off2 = None, PAGE
        page4, off4 = None, PAGE
        if last_loc_4 is not None:
            phys = last_loc_4 - self.virt_offset
            page4, off4 = phys // PAGE, phys % PAGE + 1
        last4 = last_loc_4
        for b in bitwidths:
            if b == 2:
                if off2 == PAGE:
                    page2, off2 = self._free_pages_2.pop(0), 0
                slot = page2 * PAGE + off2
                off2 += 1
            else:
                if off4 == PAGE:
                    page4, off4 = self._free_pages_4.pop(0), 0
                slot = self.virt_offset + page4 * PAGE + off4
                off4 += 1
                last4 = slot
            assert slot not in self.live, f"slot {slot} handed out twice"
            self.live.add(slot)
            out.append(slot)
        return torch.tensor(out, dtype=torch.int64), last4


class FakeMambaAllocator:
    def __init__(self, size=256):
        self.free_slots = list(range(size))
        self.live = set()

    def alloc(self, n):
        if len(self.free_slots) < n:
            return None
        out = [self.free_slots.pop(0) for _ in range(n)]
        self.live.update(out)
        return torch.tensor(out, dtype=torch.int64)

    def free(self, idx):
        for i in idx.reshape(-1).tolist():
            assert i in self.live, f"mamba double free {i}"
            self.live.discard(i)
            self.free_slots.append(i)

    def available_size(self):
        return len(self.free_slots)


class FakeReqToTokenPool:
    def __init__(self):
        self.mamba_allocator = FakeMambaAllocator()

    def get_mamba_ping_pong_other_idx(self, mamba_next_track_idx: int) -> int:
        return 1 - mamba_next_track_idx


def _build_tree(**alloc_kwargs):
    server_args = ServerArgs(model_path="dummy", page_size=1)
    # MambaRadixCache reads mamba_cache_chunk_size, whose property would load
    # the HF config for model_path — impossible for the dummy model.
    server_args._mamba_cache_chunk_size = CHUNK
    set_global_server_args_for_scheduler(server_args)
    allocator = LedgerMixedAllocator(**alloc_kwargs)
    pool = FakeReqToTokenPool()
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=allocator,
        page_size=PAGE,
        enable_mamba_extra_buffer=True,
    )
    tree = MambaRadixCache(params=params)
    return tree, allocator, pool


_NEXT_TOKEN = [1000]


def _tokens(n):
    """Fresh, globally unique token ids so sequences share only what the test
    explicitly copies."""
    base = _NEXT_TOKEN[0]
    _NEXT_TOKEN[0] += n
    return list(range(base, base + n))


def _key(tokens, bitwidths=None):
    return RadixKey(
        array("q", tokens),
        None,
        bitwidths=list(bitwidths) if bitwidths is not None else None,
    )


def _n2(bitwidths):
    return sum(1 for b in bitwidths if b == 2)


def _assert_tree_page_clean(test, tree):
    """Every node boundary must be page-clean in BOTH sub-pools: position and
    running 2-bit count are multiples of PAGE (4-bit count follows)."""
    stack = [(tree.root_node, 0, 0)]
    while stack:
        node, pos, cum2 = stack.pop()
        for child in node.children.values():
            bw = child.key.bitwidths
            test.assertIsNotNone(bw, "mixed-bw tree node lacks bitwidths")
            test.assertEqual(pos % PAGE, 0, f"unclean node start position {pos}")
            test.assertEqual(cum2 % PAGE, 0, f"unclean 2-bit count {cum2} at {pos}")
            cpos = pos + len(child.key)
            ccum2 = cum2 + _n2(bw)
            test.assertEqual(cpos % PAGE, 0, f"unclean node end position {cpos}")
            test.assertEqual(
                ccum2 % PAGE, 0, f"unclean 2-bit count {ccum2} at end {cpos}"
            )
            # bitwidths must agree with the slot values they describe
            vals = child.value.tolist()
            test.assertEqual(len(vals), len(bw))
            for v, b in zip(vals, bw):
                test.assertEqual(
                    2 if v < tree._mixed_pool_virt_offset else 4,
                    b,
                    f"bitwidth/slot mismatch at node {child.id}",
                )
            stack.append((child, cpos, ccum2))


class TestTrackLenSelection(unittest.TestCase):
    """Pure-function tests for the page-clean mamba track boundary."""

    def test_all_4bit_keeps_default(self):
        bw = [4] * 200
        self.assertEqual(_mixed_bw_page_clean_track_len(bw, 192, CHUNK, PAGE), 192)

    def test_contiguous_2bit_prefix(self):
        bw = [2] * 64 + [4] * 64
        self.assertEqual(_mixed_bw_page_clean_track_len(bw, 128, CHUNK, PAGE), 128)
        self.assertEqual(_mixed_bw_page_clean_track_len(bw, 64, CHUNK, PAGE), 64)

    def test_interleaved_walks_back(self):
        # chunk boundary 64 has cum2=16 (unclean); 128 has cum2=32 (clean)
        bw = [4] * 48 + [2] * 32 + [4] * 48
        self.assertEqual(_mixed_bw_page_clean_track_len(bw, 128, CHUNK, PAGE), 128)
        self.assertEqual(_mixed_bw_page_clean_track_len(bw, 64, CHUNK, PAGE), 0)

    def test_no_clean_boundary(self):
        # per-chunk pattern [4]*56+[2]*8: cum2 at 64/128/192 = 8/16/24 (all
        # unclean), clean only at 256. Total n2=32, page-aligned as the real
        # allocation path guarantees.
        bw = ([4] * 56 + [2] * 8) * 4
        self.assertEqual(_mixed_bw_page_clean_track_len(bw, 192, CHUNK, PAGE), 0)
        self.assertEqual(_mixed_bw_page_clean_track_len(bw, 256, CHUNK, PAGE), 256)

    def test_limit_shorter_than_window(self):
        bw = [4] * 256
        self.assertEqual(_mixed_bw_page_clean_track_len(bw, 63, CHUNK, PAGE), 0)

    def test_is_page_clean_at(self):
        bw = [2] * 32 + [4] * 32 + [2] * 32 + [4] * 32  # as allocated: n2 = 64
        # running 2-bit count: 32 at pos 32..64, 64 at pos 96..128
        for clean in (32, 40, 64, 96, 110, 128):
            self.assertTrue(_mixed_bw_is_page_clean_at(bw, clean, PAGE), clean)
        for unclean in (16, 65, 80, 95):
            self.assertFalse(_mixed_bw_is_page_clean_at(bw, unclean, PAGE), unclean)
        # empty / out-of-range are never valid commit boundaries
        self.assertFalse(_mixed_bw_is_page_clean_at(bw, 0, PAGE))
        self.assertFalse(_mixed_bw_is_page_clean_at(bw, 129, PAGE))

    def test_page_align_bitwidths_demotes_tail(self):
        bw = [4] * 10 + [2] * 40 + [4] * 10
        aligned = _page_align_bitwidths(bw, PAGE)
        self.assertEqual(_n2(aligned), 32)
        # demotion hits the tail of the tagged-2 span
        self.assertEqual(aligned[10:42], [2] * 32)
        self.assertEqual(aligned[42:50], [4] * 8)


class TestRadixKeyWalkBack(unittest.TestCase):
    """Direct RadixKey.match walk-back behavior (shared helper, mamba usage)."""

    def test_walk_back_to_clean_boundary(self):
        toks = _tokens(96)
        bw = [4] * 48 + [2] * 16 + [4] * 32  # cum2: 32->0, 64->16, 96->16
        a = _key(toks, bw)
        diverged = list(toks[:64]) + _tokens(32)
        b = _key(diverged, bw)
        # token match = 64, but cum2(64)=16 unclean -> walk back to 32
        self.assertEqual(a.match(b, page_size=PAGE, alloc_page_size=PAGE), 32)
        # without alloc_page_size the match stays at 64 (page-rounded)
        self.assertEqual(a.match(b, page_size=PAGE), 64)

    def test_walk_back_to_zero(self):
        toks = _tokens(64)
        bw = [2] * 16 + [4] * 48  # cum2(32)=16 unclean
        a = _key(toks, bw)
        diverged = list(toks[:32]) + _tokens(32)
        b = _key(diverged, bw)
        self.assertEqual(a.match(b, page_size=PAGE, alloc_page_size=PAGE), 0)

    def test_bitwidth_mismatch_caps_match(self):
        toks = _tokens(64)
        a = _key(toks, [4] * 64)
        b = _key(list(toks), [4] * 32 + [2] * 32)
        self.assertEqual(a.match(b, page_size=PAGE, alloc_page_size=PAGE), 32)


class TestMixedBwMambaRadixTree(unittest.TestCase):
    def _insert_seq(self, tree, allocator, tokens, bitwidths, mamba_pool,
                    values=None, prev_prefix_len=0):
        if values is None:
            values, _ = allocator.alloc_pattern(bitwidths)
        mamba_value = mamba_pool.mamba_allocator.alloc(1)
        result = tree.insert(
            InsertParams(
                key=_key(tokens, bitwidths),
                value=values,
                mamba_value=mamba_value,
                prev_prefix_len=prev_prefix_len,
            )
        )
        if result.mamba_exist or result.bailed:
            mamba_pool.mamba_allocator.free(mamba_value)
        return result, values, mamba_value

    def test_insert_match_split_page_clean(self):
        tree, allocator, pool = _build_tree()
        bw = [4] * 32 + [2] * 32 + [4] * 64  # n2=32; every 32-boundary clean at 32/64...
        toks1 = _tokens(128)

        result1, vals1, _ = self._insert_seq(tree, allocator, toks1, bw, pool)
        self.assertEqual(result1.prefix_len, 0)
        self.assertFalse(result1.bailed)
        # insert() derived the bitwidths from the slot values
        _assert_tree_page_clean(self, tree)

        # seq2 shares the first 96 tokens (cum2(96)=32, page-clean), diverges after
        toks2 = list(toks1[:96]) + _tokens(32)
        result2, vals2, _ = self._insert_seq(tree, allocator, toks2, bw, pool)
        # dedupe: the shared 96 slots of seq2 were freed (page-clean frees,
        # validated by the ledger); the tree kept seq1's slots
        self.assertEqual(result2.prefix_len, 96)
        self.assertFalse(result2.bailed)
        _assert_tree_page_clean(self, tree)

        # match seq1 fully
        m = tree.match_prefix(MatchPrefixParams(key=_key(toks1, bw)))
        self.assertEqual(len(m.device_indices), 128)
        self.assertTrue(torch.equal(m.device_indices, vals1))

        # match seq2: shared prefix uses seq1 slots, residual uses seq2 slots
        m2 = tree.match_prefix(MatchPrefixParams(key=_key(toks2, bw)))
        self.assertEqual(len(m2.device_indices), 128)
        self.assertTrue(torch.equal(m2.device_indices[:96], vals1[:96]))
        self.assertTrue(torch.equal(m2.device_indices[96:], vals2[96:]))

        # per-pool accounting stays consistent
        self.assertEqual(
            tree.evictable_size_2bit() + tree.evictable_size_4bit(),
            tree.full_evictable_size(),
        )
        # tree holds 128 (seq1) + 32 (seq2 residual) tokens; 2-bit: 32 shared
        self.assertEqual(tree.full_evictable_size(), 160)
        self.assertEqual(tree.evictable_size_2bit(), 32)
        tree.sanity_check()

    def test_match_bails_on_unclean_boundary(self):
        tree, allocator, pool = _build_tree()
        # interior boundary 32 has cum2=16 (unclean); node ends clean at 64
        bw = [2] * 16 + [4] * 16 + [2] * 16 + [4] * 16
        toks1 = _tokens(64)
        self._insert_seq(tree, allocator, toks1, bw, pool)

        # query matches tokens+bitwidths for exactly the first 32 tokens
        toks2 = list(toks1[:32]) + _tokens(32)
        m = tree.match_prefix(MatchPrefixParams(key=_key(toks2, bw)))
        self.assertEqual(len(m.device_indices), 0)
        # no split happened: still exactly one node of length 64
        self.assertEqual(len(tree.root_node.children), 1)
        (child,) = tree.root_node.children.values()
        self.assertEqual(len(child.key), 64)
        _assert_tree_page_clean(self, tree)
        tree.sanity_check()

    def test_insert_bails_on_unclean_boundary(self):
        tree, allocator, pool = _build_tree()
        bw = [2] * 16 + [4] * 16 + [2] * 16 + [4] * 16
        toks1 = _tokens(64)
        self._insert_seq(tree, allocator, toks1, bw, pool)

        toks2 = list(toks1[:32]) + _tokens(32)
        result2, vals2, _ = self._insert_seq(tree, allocator, toks2, bw, pool)
        self.assertTrue(result2.bailed)
        self.assertEqual(result2.prefix_len, 0)
        # tree unchanged; residual stays request-owned — caller frees it
        self.assertEqual(len(tree.root_node.children), 1)
        allocator.free(vals2)
        _assert_tree_page_clean(self, tree)
        tree.sanity_check()

    def test_cache_unfinished_bail_protects_full_prefix(self):
        """Regression for the cache_unfinished_req crash
        `assert new_prefix_len <= len(new_indices)`.

        When the matched tip is a mamba-less split node past the last mamba
        checkpoint and the walk then bails on its child, insert() dedup-frees
        the request's slots up to the tip (``new_prefix_len``) but the default
        match truncates to the last checkpoint (``best_value_len``), stranding
        the tail slots -> use-after-free. ``protect_full_prefix`` (used by
        cache_unfinished_req) must return the full matched prefix so the two
        boundaries agree.
        """
        tree, allocator, pool = _build_tree()
        toks = _tokens(96)
        # A = [0,96): [0,32) all-4bit (clean@32, becomes a mamba-less split
        # upper node); [32,96) has an unclean interior first page (n2=16 over
        # [32,64)) so a child entered there walks back to 0 and bails.
        bwA = [4] * 32 + [4] * 16 + [2] * 16 + [2] * 16 + [4] * 16
        self._insert_seq(tree, allocator, toks, bwA, pool)

        # split A at the page-clean boundary 32 -> U[0,32) mamba=None, L[32,96)
        toks_b = list(toks[:32]) + _tokens(64)
        self._insert_seq(tree, allocator, toks_b, [4] * 32 + [4] * 64, pool)
        (u,) = tree.root_node.children.values()
        self.assertEqual(len(u.key), 32)
        self.assertIsNone(u.mamba_value)  # split upper node carries no checkpoint

        # Z matches U fully, shares L's full first page, diverges at 64 -> bails
        # entering L. Matched tip = 32 (U, mamba-less), last checkpoint = 0.
        toks_z = list(toks[:64]) + _tokens(32)
        result_z, vals_z, _ = self._insert_seq(tree, allocator, toks_z, bwA, pool)
        self.assertTrue(result_z.bailed)
        self.assertEqual(result_z.prefix_len, 32)  # dedup-freed toks_z[:32]

        # default match truncates to the last checkpoint (0) and must not crash
        default = tree.match_prefix(MatchPrefixParams(key=_key(toks_z, bwA)))
        self.assertEqual(len(default.device_indices), 0)
        self.assertGreater(result_z.prefix_len, len(default.device_indices))

        # protect_full_prefix returns the full matched prefix: the invariant
        # cache_unfinished_req asserts now holds, and the indices are U's
        # (tree-owned) slots, so the request's residual [32:] keeps its own.
        full = tree.match_prefix(
            MatchPrefixParams(key=_key(toks_z, bwA), protect_full_prefix=True)
        )
        self.assertEqual(len(full.device_indices), result_z.prefix_len)
        self.assertTrue(torch.equal(full.device_indices, u.value))
        self.assertIs(full.last_device_node, u)
        _assert_tree_page_clean(self, tree)
        tree.sanity_check()

    def test_protect_full_prefix_noop_when_mamba_at_tip(self):
        """In the common (non-bail) case the matched tip carries the freshly
        inserted checkpoint, so walk_tip == best_last_node and
        ``protect_full_prefix`` returns exactly the same result as the default
        match."""
        tree, allocator, pool = _build_tree()
        bw = [4] * 32 + [2] * 32 + [4] * 64  # n2=32
        toks = _tokens(128)
        _, vals, _ = self._insert_seq(tree, allocator, toks, bw, pool)

        default = tree.match_prefix(MatchPrefixParams(key=_key(toks, bw)))
        full = tree.match_prefix(
            MatchPrefixParams(key=_key(toks, bw), protect_full_prefix=True)
        )
        self.assertEqual(len(default.device_indices), 128)
        self.assertTrue(torch.equal(full.device_indices, default.device_indices))
        self.assertIs(full.last_device_node, default.last_device_node)
        tree.sanity_check()

    def test_evict_mixed_bw_with_ledger(self):
        tree, allocator, pool = _build_tree()
        bw = [2] * 32 + [4] * 96  # n2=32
        seqs = []
        for _ in range(4):
            toks = _tokens(128)
            _, vals, _ = self._insert_seq(tree, allocator, toks, bw, pool)
            seqs.append((toks, vals))

        avail2_before = allocator.available_size_2bit()
        avail4_before = allocator.available_size_4bit()
        result = tree.evict(
            EvictParams(num_tokens=0, num_tokens_2bit=PAGE, num_tokens_4bit=0)
        )
        self.assertGreaterEqual(result.num_tokens_evicted, PAGE)
        self.assertGreaterEqual(
            allocator.available_size_2bit(), avail2_before + PAGE
        )
        self.assertGreaterEqual(allocator.available_size_4bit(), avail4_before)
        self.assertEqual(
            tree.evictable_size_2bit() + tree.evictable_size_4bit(),
            tree.full_evictable_size(),
        )
        _assert_tree_page_clean(self, tree)

        # freed pages are re-usable without tripping the ledger
        toks_new = _tokens(128)
        _, vals_new, _ = self._insert_seq(tree, allocator, toks_new, bw, pool)
        _assert_tree_page_clean(self, tree)
        tree.sanity_check()

    def test_match_after_eviction_roundtrip(self):
        tree, allocator, pool = _build_tree()
        bw = [4] * 32 + [2] * 32 + [4] * 32 + [2] * 32  # n2=64
        toks_a = _tokens(128)
        _, vals_a, _ = self._insert_seq(tree, allocator, toks_a, bw, pool)
        toks_b = _tokens(128)
        _, vals_b, _ = self._insert_seq(tree, allocator, toks_b, bw, pool)

        # refresh A so B is the LRU leaf, then evict exactly one leaf's worth
        tree.match_prefix(MatchPrefixParams(key=_key(toks_a, bw)))
        result = tree.evict(EvictParams(num_tokens=1))
        self.assertGreaterEqual(result.num_tokens_evicted, 1)

        # A survives byte-for-byte (same slots; ledger guarantees its pages
        # were never handed back out)
        m = tree.match_prefix(MatchPrefixParams(key=_key(toks_a, bw)))
        self.assertEqual(len(m.device_indices), 128)
        self.assertTrue(torch.equal(m.device_indices, vals_a))
        # B is gone
        mb = tree.match_prefix(MatchPrefixParams(key=_key(toks_b, bw)))
        self.assertEqual(len(mb.device_indices), 0)
        tree.sanity_check()

    def test_chunked_insert_dedupe_prev_prefix(self):
        """Second chunked round re-inserts [0, L2) over the committed [0, L1)
        chain; the overlap free must be page-clean and skip the protected
        prefix."""
        tree, allocator, pool = _build_tree()
        bw1 = [2] * 32 + [4] * 32  # round 1: 64 tokens, n2=32
        toks1 = _tokens(64)
        vals1, last4 = allocator.alloc_pattern(bw1)
        r1 = tree.insert(
            InsertParams(
                key=_key(toks1, bw1),
                value=vals1,
                mamba_value=pool.mamba_allocator.alloc(1),
            )
        )
        self.assertEqual(r1.prefix_len, 0)

        # round 2: full sequence [0, 128); tokens [64, 128) freshly allocated,
        # tokens [0, 64) are the tree-owned slots (prev_prefix_len protects them)
        bw2 = [4] * 64
        vals2_new, _ = allocator.alloc_pattern(bw2, last_loc_4=last4)
        full_vals = torch.cat([vals1, vals2_new])
        full_bw = bw1 + bw2
        toks_full = toks1 + _tokens(64)
        r2 = tree.insert(
            InsertParams(
                key=_key(toks_full, full_bw),
                value=full_vals,
                mamba_value=pool.mamba_allocator.alloc(1),
                prev_prefix_len=64,
            )
        )
        self.assertEqual(r2.prefix_len, 64)
        self.assertFalse(r2.bailed)
        m = tree.match_prefix(MatchPrefixParams(key=_key(toks_full, full_bw)))
        self.assertEqual(len(m.device_indices), 128)
        self.assertTrue(torch.equal(m.device_indices, full_vals))
        _assert_tree_page_clean(self, tree)
        tree.sanity_check()

    def test_page_clean_branching_len(self):
        tree, allocator, pool = _build_tree()
        # chunk boundaries: 64 clean (cum2=0), 128 unclean (8), 192 unclean
        # (16), 256 clean (32)
        bw = [4] * 64 + ([4] * 56 + [2] * 8) * 2 + [2] * 16 + [4] * 48
        self.assertEqual(_n2(bw), 32)
        toks = _tokens(256)
        self._insert_seq(tree, allocator, toks, bw, pool)

        _, _, _, tip = tree._match_prefix_helper(_key(toks, bw))
        self.assertEqual(tree._page_clean_branching_len(tip, 256), 256)
        self.assertEqual(tree._page_clean_branching_len(tip, 192), 64)
        self.assertEqual(tree._page_clean_branching_len(tip, 63), 0)


class TestMambaLockAcrossFill(unittest.TestCase):
    """Regression for the scheduler crash
    `AssertionError: dec_lock_ref on node with node.mamba_lock_ref=0`.

    ``protect_full_prefix`` (cache_unfinished_req) hands back the walk tip,
    which after a mixed-bw bail is a mamba-less split node. Locking it and
    then letting another insert land exactly on its depth must not attach a
    checkpoint without lock accounting; otherwise the holder's dec_lock_ref
    finds mamba_lock_ref == 0 and kills the scheduler.
    """

    # same sequence-insert helper as the tree tests above, without inheriting
    # (and re-running) their cases
    _insert_seq = TestMixedBwMambaRadixTree._insert_seq

    def _lock_mamba_less_tip(self, tree, allocator, pool):
        """Build the tree from test_cache_unfinished_bail_protects_full_prefix
        and return the mamba-less split node U, locked as a request would."""
        toks = _tokens(96)
        bwA = [4] * 32 + [4] * 16 + [2] * 16 + [2] * 16 + [4] * 16
        self._insert_seq(tree, allocator, toks, bwA, pool)

        toks_b = list(toks[:32]) + _tokens(64)
        self._insert_seq(tree, allocator, toks_b, [4] * 32 + [4] * 64, pool)
        (u,) = tree.root_node.children.values()
        self.assertIsNone(u.mamba_value)

        # request Z bails and keeps U as its last_node (cache_unfinished_req)
        toks_z = list(toks[:64]) + _tokens(32)
        result_z, vals_z, _ = self._insert_seq(tree, allocator, toks_z, bwA, pool)
        self.assertTrue(result_z.bailed)
        match = tree.match_prefix(
            MatchPrefixParams(key=_key(toks_z, bwA), protect_full_prefix=True)
        )
        self.assertIs(match.last_device_node, u)
        tree.inc_lock_ref(u)
        allocator.free(vals_z[result_z.prefix_len :])  # residual stays request-owned
        return u, toks

    def test_dec_lock_ref_after_tombstone_fill(self):
        tree, allocator, pool = _build_tree()
        u, toks = self._lock_mamba_less_tip(tree, allocator, pool)
        # the mamba lock is counted even though the node carries no checkpoint
        self.assertEqual(u.mamba_lock_ref, 1)
        self.assertEqual(u.full_lock_ref, 1)

        # another request's cached length ends exactly at U's depth -> the
        # tombstone-fill branch attaches a checkpoint to the locked node
        result, _, _ = self._insert_seq(
            tree, allocator, list(toks[:32]), [4] * 32, pool
        )
        self.assertFalse(result.mamba_exist)
        self.assertIsNotNone(u.mamba_value)

        # while locked, the freshly attached checkpoint is protected, not evictable
        self.assertEqual(tree.mamba_protected_size(), len(u.mamba_value))
        self.assertEqual(u.mamba_lock_ref, 1)

        # the holder releases without an AssertionError
        tree.dec_lock_ref(u)
        self.assertEqual(u.mamba_lock_ref, 0)
        self.assertEqual(tree.mamba_protected_size(), 0)
        tree.sanity_check()

    def test_locked_fill_is_not_evictable(self):
        """A checkpoint attached to a locked node must survive evict_mamba
        until the holder releases it."""
        tree, allocator, pool = _build_tree()
        u, toks = self._lock_mamba_less_tip(tree, allocator, pool)
        self._insert_seq(tree, allocator, list(toks[:32]), [4] * 32, pool)
        mamba_slot = u.mamba_value.clone()

        tree.evict(EvictParams(num_tokens=0, mamba_num=1))
        self.assertIsNotNone(u.mamba_value)
        self.assertTrue(torch.equal(u.mamba_value, mamba_slot))

        tree.dec_lock_ref(u)
        # now unprotected: eviction can take it
        tree.evict(EvictParams(num_tokens=0, mamba_num=1))
        tree.sanity_check()

    def test_root_sentinel_unchanged(self):
        """Locking the root (empty match) must not disturb its mamba sentinel."""
        tree, _, _ = _build_tree()
        self.assertEqual(tree.root_node.mamba_lock_ref, 1)
        tree.inc_lock_ref(tree.root_node)
        self.assertEqual(tree.root_node.mamba_lock_ref, 1)
        tree.dec_lock_ref(tree.root_node)
        self.assertEqual(tree.root_node.mamba_lock_ref, 1)

    def test_lock_unlock_with_checkpoint_is_balanced(self):
        """The common path (tip carries a checkpoint) keeps the old accounting."""
        tree, allocator, pool = _build_tree()
        bw = [4] * 32 + [2] * 32 + [4] * 64
        toks = _tokens(128)
        self._insert_seq(tree, allocator, toks, bw, pool)
        m = tree.match_prefix(MatchPrefixParams(key=_key(toks, bw)))
        node = m.last_device_node
        self.assertIsNotNone(node.mamba_value)

        evictable_before = tree.mamba_evictable_size()
        tree.inc_lock_ref(node)
        self.assertEqual(node.mamba_lock_ref, 1)
        self.assertEqual(tree.mamba_protected_size(), len(node.mamba_value))
        self.assertEqual(tree.mamba_evictable_size(), evictable_before - 1)
        tree.dec_lock_ref(node)
        self.assertEqual(tree.mamba_protected_size(), 0)
        self.assertEqual(tree.mamba_evictable_size(), evictable_before)
        tree.sanity_check()


class _FakeReq:
    """Just the fields ``_mamba_radix_cache_v2_req_prepare_for_extend`` reads."""

    def __init__(self, prefix_len: int, extend_len: int, branching):
        self.prefix_indices = torch.zeros(prefix_len, dtype=torch.int64)
        self.extend_range = Range(prefix_len, prefix_len + extend_len)
        self.mamba_branching_seqlen = branching
        self.mamba_next_track_idx = 0
        self.mamba_ping_pong_track_buffer = torch.tensor([7, 8], dtype=torch.int64)
        self.mamba_last_track_seqlen = None


class TestMambaBranchingPointPageClean(unittest.TestCase):
    """Regression for the scheduler crash

        assert torch.equal(new_last_node.mamba_value, mamba_value_donated)
        TypeError: equal(): argument 'input' must be Tensor, not NoneType

    ``mamba_branching_seqlen`` is derived from the bitwidths cached in the TREE,
    but the request re-prefills that region with its own allocation, where each
    extend window demotes its residual tagged-2 tail (``_page_align_bitwidths``).
    Those demotions accumulate, so the branching point can be page-clean in the
    tree and mid-page in the request's slots. Committing the radix insert there
    creates a node whose 2-bit slots are a partial page: it can never be
    re-matched in full (the alignment walk-back splits it), the split upper node
    carries no checkpoint, and the tip assert dereferenced ``None``. The node
    boundary inside a 2-bit page is also a page-granular-free corruption.
    """

    _insert_seq = TestMixedBwMambaRadixTree._insert_seq

    # window [64,192) has 40 tagged-2 (demotes 8); the tree is page-clean at 256
    # but the request's actual 2-bit count there is 120 -> mid-page.
    TAGS = (
        [4] * 32 + [2] * 32        # [0,64)     tree cum2 = 32
        + [2] * 40 + [4] * 88      # [64,192)   tree cum2 = 72
        + [2] * 56 + [4] * 8       # [192,256)  tree cum2 = 128 (page-clean)
        + [4] * 24 + [2] * 40      # [256,320)
        + [2] * 24 + [4] * 40      # [320,384)  tree cum2 = 192
    )

    def _build_cached_tree(self, tree, allocator, pool):
        """Populate the cache so matching TAGS yields a mamba-less walk tip at
        256 with the last checkpoint at 64 -> branching point 256."""
        toks = _tokens(384)
        self._insert_seq(tree, allocator, toks[:64], self.TAGS[:64], pool)
        self._insert_seq(tree, allocator, toks, self.TAGS, pool)
        # a sibling continuation that diverges at 256 splits the [64,384) node;
        # "mamba cache can not be split" leaves the upper half checkpoint-less
        self._insert_seq(
            tree,
            allocator,
            toks[:256] + _tokens(32),
            self.TAGS[:256] + [4] * 32,
            pool,
        )
        return toks

    def _cache_unfinished_req(self, tree, toks, slots, track, protected, last_node):
        """Mirror of MambaRadixCache.cache_unfinished_req."""
        kv = torch.tensor(slots[:track], dtype=torch.int64)
        bitwidths = tree._derive_bitwidths_from_values(kv)
        key = _key(toks[:track], bitwidths)
        donated = tree._alloc_mamba_slot()
        result = tree.insert(
            InsertParams(
                key=key, value=kv, mamba_value=donated, prev_prefix_len=protected
            )
        )
        if result.mamba_exist or result.bailed:
            tree._free_mamba_value(donated)
        match = tree.match_prefix(
            MatchPrefixParams(key=_key(toks[:track], bitwidths), protect_full_prefix=True)
        )
        tip = match.last_device_node
        if not result.mamba_exist and not result.bailed:
            # the scheduler asserts this in production
            self.assertIsNotNone(tip.mamba_value)
            self.assertTrue(torch.equal(tip.mamba_value, donated))
        tree.dec_lock_ref(last_node)
        tree.inc_lock_ref(tip)
        new = match.device_indices.tolist()
        return new + slots[len(new):], len(new), tip

    @staticmethod
    def _track_entry(allocator, pool, req, extend_bitwidths):
        """Run the real scheduler-side track selection."""
        batch = ScheduleBatch.__new__(ScheduleBatch)
        batch.token_to_kv_pool_allocator = allocator
        batch.req_to_token_pool = pool
        return batch._mamba_radix_cache_v2_req_prepare_for_extend(
            req, extend_bitwidths=extend_bitwidths
        )

    def test_unclean_branching_point_is_not_tracked(self):
        tree, allocator, pool = _build_tree()
        toks = self._build_cached_tree(tree, allocator, pool)

        match = tree.match_prefix(MatchPrefixParams(key=_key(toks[:320], self.TAGS[:320])))
        slots = match.device_indices.tolist()
        protected, last_node = len(slots), match.last_device_node
        tree.inc_lock_ref(last_node)
        # precondition: matched tip carries no checkpoint -> a branching point
        # is proposed, page-clean in the tree's bitwidths
        self.assertEqual(protected, 64)
        self.assertEqual(match.mamba_branching_seqlen, 256)

        def last4():
            return next((s for s in reversed(slots) if s >= allocator.virt_offset), None)

        tracks = []
        for start, end in ((64, 192), (192, 320)):
            mask = _page_align_bitwidths(self.TAGS[start:end], PAGE)
            new_slots, _ = allocator.alloc_pattern(mask, last_loc_4=last4())
            slots += new_slots.tolist()

            req = _FakeReq(start, end - start, match.mamba_branching_seqlen)
            entry = self._track_entry(allocator, pool, req, mask)
            self.assertTrue(entry.track_mask)
            track = req.mamba_last_track_seqlen
            tracks.append(track)

            # the committed prefix must be a whole number of 2-bit pages in the
            # slots this request actually holds
            n_2bit = sum(1 for s in slots[:track] if s < allocator.virt_offset)
            self.assertEqual(
                n_2bit % PAGE, 0, f"commit boundary {track} is mid-page ({n_2bit} 2-bit)"
            )

            slots, protected, last_node = self._cache_unfinished_req(
                tree, toks, slots, track, protected, last_node
            )
            _assert_tree_page_clean(self, tree)

        # window 1 takes the default boundary; window 2 must reject the
        # branching point (256, mid-page here) and keep the clean default (320)
        self.assertEqual(tracks, [192, 320])
        tree.dec_lock_ref(last_node)
        tree.sanity_check()

    def test_clean_branching_point_is_still_tracked(self):
        """The re-track is only dropped when it would be mid-page: with no
        demotion before the branching point it is still honored."""
        _, allocator, pool = _build_tree()  # also installs the global server args
        # [64,192) has exactly 32 tagged-2 -> no demotion -> 256 stays clean
        mask = _page_align_bitwidths([2] * 32 + [4] * 96, PAGE)
        req = _FakeReq(192, 128, 256)
        entry = self._track_entry(allocator, pool, req, mask)
        self.assertTrue(entry.track_mask)
        self.assertEqual(req.mamba_last_track_seqlen, 256)
        self.assertEqual(entry.track_seqlen, 257)  # _force_track_h

    def test_insert_refuses_unclean_commit_boundary(self):
        """Choke point: whatever the caller derived, a key whose 2-bit count is
        not a whole number of pages is never committed to the tree."""
        tree, allocator, pool = _build_tree()
        bw = [2] * 40 + [4] * 88  # 40 2-bit slots -> 8 past a page boundary
        toks = _tokens(128)
        values, _ = allocator.alloc_pattern([2] * 32 + [4] * 96)  # page-legal alloc
        values = values.clone()
        mamba_value = pool.mamba_allocator.alloc(1)
        result = tree.insert(
            InsertParams(key=_key(toks, bw), value=values, mamba_value=mamba_value)
        )
        self.assertTrue(result.bailed)
        self.assertEqual(result.prefix_len, 0)
        self.assertFalse(result.mamba_exist)
        self.assertEqual(len(tree.root_node.children), 0)  # tree untouched
        pool.mamba_allocator.free(mamba_value)
        allocator.free(values)
        tree.sanity_check()


class TestRegistryGate(unittest.TestCase):
    def _ctx(self, enable_flag: bool):
        from sglang.srt.mem_cache.registry import TreeCacheBuildContext

        server_args = ServerArgs(model_path="dummy", page_size=1)
        server_args._mamba_cache_chunk_size = CHUNK
        server_args.enable_mixed_bw_mamba_radix = enable_flag
        set_global_server_args_for_scheduler(server_args)
        allocator = LedgerMixedAllocator()
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=FakeReqToTokenPool(),
            token_to_kv_pool_allocator=allocator,
            page_size=PAGE,
            enable_mamba_extra_buffer=True,
        )
        return TreeCacheBuildContext(
            server_args=server_args,
            params=params,
            is_hybrid_swa=False,
            is_hybrid_ssm=True,
            enable_hierarchical_cache=False,
            disable_radix_cache=False,
            effective_chunked_prefill_size=8192,
            tp_worker=MagicMock(),
            model_config=MagicMock(),
            tp_size=1,
            tp_rank=0,
            tp_group=None,
        )

    def test_flag_off_falls_back_to_chunk_cache(self):
        from sglang.srt.mem_cache.chunk_cache import ChunkCache
        from sglang.srt.mem_cache.registry import default_radix_cache_factory

        cache = default_radix_cache_factory(self._ctx(enable_flag=False))
        self.assertIsInstance(cache, ChunkCache)

    def test_flag_on_builds_mamba_radix_cache(self):
        from sglang.srt.mem_cache.registry import default_radix_cache_factory

        cache = default_radix_cache_factory(self._ctx(enable_flag=True))
        self.assertIsInstance(cache, MambaRadixCache)
        self.assertEqual(cache.alloc_page_size, PAGE)


if __name__ == "__main__":
    unittest.main()
