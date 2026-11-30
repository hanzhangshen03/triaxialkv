"""Unit tests for pool-aware eviction with the mixed-bitwidth allocator.

Covers two pieces of the optimization:
  * RadixCache._evict_mixed — walks leaves in LRU order but skips nodes that
    only hold tokens for an already-satisfied pool, so a deficit in one pool
    never evicts cache that lives solely in the other.
  * evict_from_tree_cache — computes an independent per-pool deficit, so a
    4-bit-only allocation (decode / plain prefill) never evicts the 2-bit
    (image) pool even when that pool is full.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="stage-a-test-cpu")

import unittest
from unittest.mock import MagicMock

import torch

from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.common import evict_from_tree_cache
from sglang.srt.mem_cache.evict_policy import LRUStrategy
from sglang.srt.mem_cache.mixed_bitwidth_memory_pool import MixedBitwidthAllocator
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

# Indices < VIRT belong to the 2-bit pool; >= VIRT belong to the 4-bit pool.
VIRT = 100


class TestEvictMixed(unittest.TestCase):
    """RadixCache._evict_mixed pool-aware leaf selection."""

    def _make_cache(self):
        mock_alloc = MagicMock()
        mock_alloc.page_size = 1
        mock_alloc.device = "cpu"
        cache = RadixCache.create_simulated(mock_allocator=mock_alloc, page_size=1)
        # Insert under the standard (non-mixed) path, then flip the tree into
        # mixed mode so eviction reads the per-pool split. free() is a no-op
        # MagicMock, so made-up indices need not be valid allocator slots.
        cache._mixed_pool_virt_offset = VIRT
        cache.eviction_strategy = LRUStrategy()
        return cache

    def _insert(self, cache, tokens, indices, access_time):
        cache.insert(
            InsertParams(
                key=RadixKey(token_ids=tokens, extra_key=None),
                value=torch.tensor(indices, dtype=torch.int64),
            )
        )
        node = next(
            n
            for n in cache.evictable_leaves
            if n.value is not None and int(n.value[0]) == indices[0]
        )
        node.last_access_time = access_time
        return node

    def _sync_counters(self, cache):
        cache._evictable_2bit = sum(
            cache._node_pool_split(n)[0] for n in cache.evictable_leaves
        )
        cache._evictable_4bit = sum(
            cache._node_pool_split(n)[1] for n in cache.evictable_leaves
        )

    def test_2bit_deficit_spares_cold_4bit_node(self):
        # cold_4bit is the LRU-coldest node — global LRU would evict it first
        # and waste 4-bit cache. Pool-aware eviction must skip it and evict the
        # warmer 2-bit node instead.
        cache = self._make_cache()
        cold_4bit = self._insert(cache, [10, 11], [VIRT, VIRT + 1], access_time=1.0)
        warm_2bit = self._insert(cache, [20, 21], [0, 1], access_time=5.0)
        self._sync_counters(cache)

        res = cache.evict(EvictParams(num_tokens=0, num_tokens_2bit=2, num_tokens_4bit=0))

        self.assertIn(cold_4bit, cache.evictable_leaves)  # preserved
        self.assertIsNotNone(cold_4bit.value)
        self.assertNotIn(warm_2bit, cache.evictable_leaves)  # evicted
        self.assertEqual(res.num_tokens_2bit_evicted, 2)
        self.assertEqual(res.num_tokens_4bit_evicted, 0)
        self.assertEqual(cache._evictable_2bit, 0)
        self.assertEqual(cache._evictable_4bit, 2)

    def test_both_pools_constrained_evicts_both(self):
        cache = self._make_cache()
        node_4bit = self._insert(cache, [10, 11], [VIRT, VIRT + 1], access_time=1.0)
        node_2bit = self._insert(cache, [20, 21], [0, 1], access_time=5.0)
        self._sync_counters(cache)

        res = cache.evict(EvictParams(num_tokens=0, num_tokens_2bit=2, num_tokens_4bit=2))

        self.assertNotIn(node_4bit, cache.evictable_leaves)
        self.assertNotIn(node_2bit, cache.evictable_leaves)
        self.assertEqual(res.num_tokens_2bit_evicted, 2)
        self.assertEqual(res.num_tokens_4bit_evicted, 2)

    def test_mixed_node_counts_toward_both_pools(self):
        # A node straddling both pools relieves a 2-bit deficit, unavoidably
        # freeing its 4-bit token as collateral.
        cache = self._make_cache()
        mixed = self._insert(cache, [30, 31], [50, VIRT + 50], access_time=1.0)
        self._sync_counters(cache)

        res = cache.evict(EvictParams(num_tokens=0, num_tokens_2bit=1, num_tokens_4bit=0))

        self.assertNotIn(mixed, cache.evictable_leaves)
        self.assertEqual(res.num_tokens_2bit_evicted, 1)
        self.assertEqual(res.num_tokens_4bit_evicted, 1)

    def test_no_target_evicts_nothing(self):
        cache = self._make_cache()
        node = self._insert(cache, [10, 11], [0, 1], access_time=1.0)
        self._sync_counters(cache)

        res = cache.evict(EvictParams(num_tokens=0, num_tokens_2bit=0, num_tokens_4bit=0))

        self.assertIn(node, cache.evictable_leaves)
        self.assertEqual(res.num_tokens_2bit_evicted, 0)
        self.assertEqual(res.num_tokens_4bit_evicted, 0)


class TestEvictFromTreeCacheMixed(unittest.TestCase):
    """evict_from_tree_cache per-pool deficit computation."""

    def _allocator(self, avail_2bit, avail_4bit):
        allocator = object.__new__(MixedBitwidthAllocator)
        allocator.alloc_2bit = MagicMock()
        allocator.alloc_2bit.available_size.return_value = avail_2bit
        allocator.alloc_4bit = MagicMock()
        allocator.alloc_4bit.available_size.return_value = avail_4bit
        return allocator

    def _tree(self, allocator):
        tree = MagicMock()
        tree.is_chunk_cache.return_value = False
        tree.token_to_kv_pool_allocator = allocator
        return tree

    def test_decode_never_evicts_full_2bit_pool(self):
        # 2-bit pool is full (0 available) but a decode/plain-prefill alloc only
        # needs 4-bit. The 2-bit pool must not be touched.
        tree = self._tree(self._allocator(avail_2bit=0, avail_4bit=4))
        evict_from_tree_cache(tree, num_tokens=10)

        tree.evict.assert_called_once()
        params = tree.evict.call_args[0][0]
        self.assertEqual(params.num_tokens_2bit, 0)
        self.assertEqual(params.num_tokens_4bit, 6)  # 10 needed - 4 available

    def test_extend_uses_independent_per_pool_deficits(self):
        # num_tokens is the 4-bit demand; num_tokens_2bit the 2-bit demand.
        tree = self._tree(self._allocator(avail_2bit=2, avail_4bit=5))
        evict_from_tree_cache(tree, num_tokens=12, num_tokens_2bit=8)

        params = tree.evict.call_args[0][0]
        self.assertEqual(params.num_tokens_2bit, 6)  # 8 - 2
        self.assertEqual(params.num_tokens_4bit, 7)  # 12 - 5

    def test_no_eviction_when_both_pools_have_room(self):
        tree = self._tree(self._allocator(avail_2bit=50, avail_4bit=50))
        evict_from_tree_cache(tree, num_tokens=10)
        tree.evict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
