"""Unit tests for mixed-bw bitwidth-aware prefix matching in RadixCache."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode


PAGE_SIZE = 4
VIRT_OFFSET = 100  # slots < 100 are 2-bit, >= 100 are 4-bit


def _make_cache(virt_offset=VIRT_OFFSET, page_size=PAGE_SIZE):
    """RadixCache with mixed-bw fields patched in for bitwidth matching."""
    mock_alloc = SimpleNamespace(
        page_size=page_size,
        device=torch.device("cpu"),
    )
    cache = RadixCache.create_simulated(
        page_size=page_size, mock_allocator=mock_alloc
    )
    cache._mixed_pool_virt_offset = virt_offset
    return cache


def _v(*indices):
    return torch.tensor(indices, dtype=torch.int64)


class TestBitwidthAwareMatch(unittest.TestCase):

    def setUp(self):
        TreeNode.counter = 0

    def test_same_tokens_same_bitwidths_full_match(self):
        cache = _make_cache()
        # Insert with 4 tokens all 2-bit (cached side derives bw from values).
        radix_key = RadixKey(
            token_ids=[1, 2, 3, 4],
            bitwidths=[2, 2, 2, 2],
        )
        cache.insert(InsertParams(key=radix_key, value=_v(0, 1, 2, 3)))

        result = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(token_ids=[1, 2, 3, 4], bitwidths=[2, 2, 2, 2]),
            )
        )
        self.assertEqual(result.device_indices.tolist(), [0, 1, 2, 3])

    def test_bitwidth_mismatch_truncates_match(self):
        cache = _make_cache()
        # Cached: 4 2-bit slots (bitwidths derived = [2,2,2,2]).
        cache.insert(
            InsertParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4], bitwidths=[2, 2, 2, 2]
                ),
                value=_v(0, 1, 2, 3),
            )
        )
        # Lookup with mixed bitwidths — same tokens but tagged
        # [2, 2, 4, 4]. Match should stop at the bitwidth mismatch
        # (position 2). With page_size=4, the radix-tree match advances
        # in chunks of 4, so a single mismatch within the chunk fails
        # the whole chunk → match length 0.
        result = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4], bitwidths=[2, 2, 4, 4]
                ),
            )
        )
        self.assertEqual(len(result.device_indices), 0)

    def test_bitwidth_mismatch_at_chunk_boundary(self):
        cache = _make_cache()
        # 8 tokens cached: first 4 are 2-bit, last 4 are 4-bit.
        cache.insert(
            InsertParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
                    bitwidths=[2, 2, 2, 2, 4, 4, 4, 4],
                ),
                # Match the bitwidths via slot values (< virt = 2-bit).
                value=_v(0, 1, 2, 3, 100, 101, 102, 103),
            )
        )
        # Lookup wants the same first chunk (2-bit) but second chunk
        # as 2-bit instead of 4-bit. Match should succeed for chunk 1
        # only.
        result = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
                    bitwidths=[2, 2, 2, 2, 2, 2, 2, 2],
                ),
            )
        )
        self.assertEqual(result.device_indices.tolist(), [0, 1, 2, 3])

    def test_legacy_caller_without_bitwidths_falls_back(self):
        """When neither side sets bitwidths, matching is token-only."""
        cache = _make_cache()
        cache.insert(
            InsertParams(
                key=RadixKey(token_ids=[1, 2, 3, 4]),  # no bitwidths
                value=_v(0, 1, 2, 3),
            )
        )
        result = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(token_ids=[1, 2, 3, 4]),  # no bitwidths
            )
        )
        self.assertEqual(result.device_indices.tolist(), [0, 1, 2, 3])

    def test_one_sided_bitwidths_misses(self):
        """Insert WITH bitwidths but lookup WITHOUT (or vice versa) — the
        trie's child key includes bitwidths when set, so the inconsistent
        lookup lands in a different child slot and misses cleanly.

        This is enforced behavior, not a bug: under mixed-bw the cached
        entries are partitioned by bitwidth pattern, and callers must
        supply bitwidths on lookup to access them. _match_prefix_raw
        (the insert-side self-match) uses the same key, so it always
        agrees with itself.
        """
        cache = _make_cache()
        cache.insert(
            InsertParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4], bitwidths=[2, 2, 2, 2]
                ),
                value=_v(0, 1, 2, 3),
            )
        )
        # Lookup without bitwidths → bitwidth-less child key →
        # disjoint subtree → no hit on the bitwidth-tagged insert.
        result = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(token_ids=[1, 2, 3, 4]))
        )
        self.assertEqual(len(result.device_indices), 0)

    def test_different_bitwidth_patterns_disjoint_subtrees(self):
        """Two inserts with same tokens but different bitwidths each get
        their own subtree via get_child_key. No partial-match thrashing,
        each lookup hits the right subtree directly."""
        cache = _make_cache()
        # Insert A: 2-bit pattern.
        cache.insert(
            InsertParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4], bitwidths=[2, 2, 2, 2]
                ),
                value=_v(0, 1, 2, 3),
            )
        )
        # Insert B: same tokens, but 4-bit pattern. Should land in a
        # different subtree.
        cache.insert(
            InsertParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4], bitwidths=[4, 4, 4, 4]
                ),
                value=_v(100, 101, 102, 103),
            )
        )
        # Lookup A's pattern.
        result_a = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4], bitwidths=[2, 2, 2, 2]
                ),
            )
        )
        self.assertEqual(result_a.device_indices.tolist(), [0, 1, 2, 3])
        # Lookup B's pattern.
        result_b = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4], bitwidths=[4, 4, 4, 4]
                ),
            )
        )
        self.assertEqual(result_b.device_indices.tolist(), [100, 101, 102, 103])

    def test_multi_turn_observation_promotion_simulated(self):
        """The user's stated motivating case.

        Turn 1 caches an observation as 4-bit ('current observation' was
        tagged 4-bit by the calibrator). Turn 2 looks up the same tokens
        but the calibrator now tags them 2-bit ('past observation').
        Without bitwidth-aware match the lookup would inherit Turn 1's
        4-bit slots; with it, the lookup misses → Turn 2 re-prefills at
        the desired 2-bit.
        """
        cache = _make_cache()
        # Turn 1: insert observation tokens at 4-bit (slots >= virt).
        cache.insert(
            InsertParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4], bitwidths=[4, 4, 4, 4]
                ),
                value=_v(100, 101, 102, 103),
            )
        )
        # Turn 2: same tokens, but 2-bit lookup.
        result = cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(
                    token_ids=[1, 2, 3, 4], bitwidths=[2, 2, 2, 2]
                ),
            )
        )
        # Forced miss — caller will allocate fresh 2-bit slots.
        self.assertEqual(len(result.device_indices), 0)

    def test_radix_key_slicing_preserves_bitwidths(self):
        """Slicing a RadixKey carries bitwidths along — needed for
        _split_node and matching helpers."""
        key = RadixKey(token_ids=[1, 2, 3, 4], bitwidths=[2, 4, 2, 4])
        sliced = key[1:3]
        self.assertEqual(sliced.token_ids, [2, 3])
        self.assertEqual(sliced.bitwidths, [4, 2])
        # Single-index also works.
        single = key[2]
        self.assertEqual(single.token_ids, [3])
        self.assertEqual(single.bitwidths, [2])
        # No-bitwidth key keeps None.
        no_bw = RadixKey(token_ids=[1, 2, 3, 4])
        self.assertIsNone(no_bw[1:3].bitwidths)


if __name__ == "__main__":
    unittest.main()
