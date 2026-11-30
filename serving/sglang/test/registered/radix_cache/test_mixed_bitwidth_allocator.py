"""Unit tests for MixedBitwidthAllocator: alloc_extend, alloc_decode.

These tests mock the sub-allocators (which use Triton kernels) and verify the
virtual-index routing logic in MixedBitwidthAllocator itself.
"""

import unittest
from unittest.mock import MagicMock, patch

import torch


class MockSubAllocator:
    """Minimal mock of PagedTokenToKVPoolAllocator for CPU testing."""

    def __init__(self, size, page_size, device="cpu"):
        self.size = size
        self.page_size = page_size
        self.device = device
        self.num_pages = size // page_size
        # Track pages: page 0 reserved (matches real allocator)
        self._next_page = 1

    def available_size(self):
        return (self.num_pages - self._next_page + 1) * self.page_size

    def alloc(self, need_size):
        """Return contiguous page-aligned indices."""
        num_pages = need_size // self.page_size
        if self._next_page + num_pages > self.num_pages + 1:
            return None
        pages = torch.arange(
            self._next_page, self._next_page + num_pages, dtype=torch.int64
        )
        self._next_page += num_pages
        indices = (
            pages[:, None] * self.page_size
            + torch.arange(self.page_size, dtype=torch.int64)
        ).reshape(-1)
        return indices

    def alloc_extend(self, prefix_lens, prefix_lens_cpu, seq_lens, seq_lens_cpu,
                     last_loc, extend_num_tokens):
        """Simplified CPU alloc_extend: fill remaining page then allocate new pages."""
        bs = len(prefix_lens_cpu)
        out = torch.empty(extend_num_tokens, dtype=torch.int64)
        ps = self.page_size
        offset = 0
        for i in range(bs):
            pre = int(prefix_lens_cpu[i].item())
            seq = int(seq_lens_cpu[i].item())
            ext = seq - pre
            ll = int(last_loc[i].item())

            # Fill remainder of current page
            slots_in_page = pre % ps
            if slots_in_page > 0:
                remain = ps - slots_in_page
                fill = min(remain, ext)
                for j in range(fill):
                    out[offset + j] = ll + 1 + j
                offset += fill
                ext -= fill
            elif ll == -1:
                pass  # fresh start
            else:
                pass

            # Allocate full pages
            while ext > 0:
                if self._next_page > self.num_pages:
                    return None
                page_base = self._next_page * ps
                self._next_page += 1
                fill = min(ps, ext)
                for j in range(fill):
                    out[offset + j] = page_base + j
                offset += fill
                ext -= fill

        return out

    def alloc_decode(self, seq_lens, seq_lens_cpu, last_loc):
        """Allocate one token per request."""
        bs = len(seq_lens_cpu)
        out = torch.empty(bs, dtype=torch.int64)
        ps = self.page_size
        for i in range(bs):
            sl = int(seq_lens_cpu[i].item())
            ll = int(last_loc[i].item())
            if sl % ps == 1:
                # Need new page
                if self._next_page > self.num_pages:
                    return None
                out[i] = self._next_page * ps
                self._next_page += 1
            else:
                out[i] = ll + 1
        return out

    def free(self, free_index):
        pass

    def clear(self):
        self._next_page = 1


def _build_allocator(size_2bit=256, size_4bit=256, page_size=32):
    """Build a MixedBitwidthAllocator with mock sub-allocators on CPU."""
    from sglang.srt.mem_cache.mixed_bitwidth_memory_pool import MixedBitwidthAllocator

    # Mock the kvcache — only virt_offset and pool references are used in __init__
    mock_kvcache = MagicMock()
    mock_kvcache.virt_offset = size_2bit + page_size
    mock_kvcache.pool_2bit = MagicMock()
    mock_kvcache.pool_4bit = MagicMock()

    # Patch PagedTokenToKVPoolAllocator so __init__ doesn't create real Triton allocators
    with patch(
        "sglang.srt.mem_cache.mixed_bitwidth_memory_pool.PagedTokenToKVPoolAllocator"
    ):
        allocator = MixedBitwidthAllocator(
            size_2bit=size_2bit,
            size_4bit=size_4bit,
            page_size=page_size,
            dtype=torch.float16,
            device="cpu",
            kvcache=mock_kvcache,
            need_sort=False,
        )

    # Replace with our CPU-compatible mock sub-allocators
    allocator.alloc_2bit = MockSubAllocator(size_2bit, page_size)
    allocator.alloc_4bit = MockSubAllocator(size_4bit, page_size)
    return allocator


class TestAllocExtend(unittest.TestCase):
    """Tests for alloc_extend: fast path and mixed path."""

    def setUp(self):
        self.ps = 32

    def _make_alloc(self, size_2bit=256, size_4bit=256):
        return _build_allocator(size_2bit, size_4bit, self.ps)

    def test_fast_path_no_img_pages(self):
        """All tokens go to 4-bit when img_page_counts is None."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset

        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([32], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)

        out = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=32,
            img_page_counts=None,
        )

        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 32)
        # All indices should be >= virt_offset (4-bit range)
        self.assertTrue(torch.all(out >= vo))

    def test_fast_path_zero_img_pages(self):
        """All tokens go to 4-bit when img_page_counts is all zeros."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset

        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([64], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)

        out = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=64,
            img_page_counts=[0],
        )

        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 64)
        self.assertTrue(torch.all(out >= vo))

    def test_mixed_path_2bit_and_4bit(self):
        """Mixed allocation: first pages go to 2-bit, rest to 4-bit."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset

        # 96 tokens: 2 pages (64 tokens) 2-bit, 1 page (32 tokens) 4-bit
        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([96], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)

        out = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=96,
            img_page_counts=[2],  # 2 full 2-bit pages = 64 tokens
        )

        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 96)

        # First 64 should be 2-bit (< virt_offset)
        self.assertTrue(torch.all(out[:64] < vo))
        # Last 32 should be 4-bit (>= virt_offset)
        self.assertTrue(torch.all(out[64:] >= vo))

    def test_mixed_path_with_bitwidth_mask(self):
        """token_bitwidth_mask routes tokens to correct positions."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset

        # 64 tokens: first 32 are image (2-bit), last 32 are text (4-bit)
        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([64], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)
        mask = torch.cat([
            torch.full((32,), 2, dtype=torch.int64),  # image tokens
            torch.full((32,), 4, dtype=torch.int64),  # text tokens
        ])

        out = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=64,
            img_page_counts=[1],  # 1 full 2-bit page = 32 tokens
            token_bitwidth_mask=mask,
        )

        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 64)

        # Image positions (0..31) should be 2-bit
        self.assertTrue(torch.all(out[:32] < vo))
        # Text positions (32..63) should be 4-bit
        self.assertTrue(torch.all(out[32:] >= vo))

    def test_mixed_path_with_interleaved_mask(self):
        """Interleaved image/text tokens get routed to correct pools."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset

        # 64 tokens with alternating blocks of 32
        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([64], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)

        # Mark tokens 0,2,4,...,62 as image (2-bit) and 1,3,...,63 as text (4-bit)
        # But img_page_counts=1 means only 32 2-bit tokens get INT2
        mask = torch.tensor([2 if i % 2 == 0 else 4 for i in range(64)], dtype=torch.int64)

        out = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=64,
            img_page_counts=[1],
            token_bitwidth_mask=mask,
        )

        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 64)

        # The first 32 even-indexed positions should be 2-bit
        for i in range(64):
            if i % 2 == 0 and i < 64:
                # First 32 image tokens (at even positions) → 2-bit
                if i // 2 < 32:
                    self.assertTrue(out[i].item() < vo,
                                    f"Token {i} should be 2-bit but got {out[i].item()}")

    def test_img_pages_clamped_to_max(self):
        """img_page_counts requesting more pages than available tokens caps correctly."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset

        # Only 48 tokens, but asking for 2 pages (64 tokens) of 2-bit
        # Should clamp to 1 page (32 tokens) since max_2bit = (48//32)*32 = 32
        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([48], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)

        out = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=48,
            img_page_counts=[2],
        )

        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 48)

        # First 32 tokens: 2-bit (clamped from 64 to 32)
        self.assertTrue(torch.all(out[:32] < vo))
        # Remaining 16: 4-bit
        self.assertTrue(torch.all(out[32:] >= vo))

    def test_multi_request_mixed(self):
        """Batch of 2 requests with different img_page_counts."""
        alloc = self._make_alloc(size_2bit=512, size_4bit=512)
        vo = alloc.virt_offset

        # Req 0: 64 tokens, 1 page 2-bit → 32 2-bit + 32 4-bit
        # Req 1: 32 tokens, 0 pages 2-bit → all 4-bit
        prefix_lens = torch.tensor([0, 0], dtype=torch.int64)
        seq_lens = torch.tensor([64, 32], dtype=torch.int64)
        last_loc = torch.tensor([-1, -1], dtype=torch.int64)

        out = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=96,
            img_page_counts=[1, 0],
        )

        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 96)

        # Req 0 tokens [0..63]: first 32 2-bit, next 32 4-bit
        self.assertTrue(torch.all(out[:32] < vo))
        self.assertTrue(torch.all(out[32:64] >= vo))

        # Req 1 tokens [64..95]: all 4-bit
        self.assertTrue(torch.all(out[64:] >= vo))

    def test_mixed_extend_continues_4bit_page(self):
        """4-bit tokens in a mixed extend continue from the prior 4-bit page."""
        alloc = self._make_alloc(size_2bit=512, size_4bit=512)
        vo = alloc.virt_offset
        ps = self.ps  # 32

        # Step 1: establish a 4-bit prefix of 33 tokens (1 full page + 1 slot).
        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([33], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)

        out1 = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=33,
        )
        self.assertIsNotNone(out1)
        ll = out1[-1]  # last token's virtual 4-bit index

        # Step 2: extend with 32 2-bit + 31 4-bit tokens.
        prefix_lens2 = torch.tensor([33], dtype=torch.int64)
        seq_lens2 = torch.tensor([96], dtype=torch.int64)  # 33 + 63
        pages_before = alloc.alloc_4bit._next_page

        out2 = alloc.alloc_extend(
            prefix_lens2, prefix_lens2, seq_lens2, seq_lens2,
            ll.unsqueeze(0), extend_num_tokens=63,
            img_page_counts=[1],  # 1 page = 32 2-bit tokens
        )
        self.assertIsNotNone(out2)

        pages_after = alloc.alloc_4bit._next_page
        # 31 4-bit tokens fill the 31 remaining slots in the partial page.
        # No new 4-bit pages should be allocated.
        self.assertEqual(pages_after, pages_before,
                         "4-bit should continue partial page, not allocate new pages")

        # Legacy ordering: first 32 are 2-bit, last 31 are 4-bit.
        self.assertTrue(torch.all(out2[:32] < vo))
        self.assertTrue(torch.all(out2[32:] >= vo))

        # The first 4-bit token should be contiguous with the prefix's last token.
        phys_4bit_start = out2[32].item() - vo
        phys_prefix_end = ll.item() - vo
        self.assertEqual(phys_4bit_start, phys_prefix_end + 1,
                         "4-bit tokens should continue from prefix's last 4-bit slot")

    def test_oom_2bit_returns_none(self):
        """Returns None if 2-bit pool is exhausted."""
        alloc = self._make_alloc(size_2bit=32, size_4bit=256)

        # Request 2 full pages (64 tokens) of 2-bit but pool only has 32
        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([64], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)

        out = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=64,
            img_page_counts=[2],
        )

        # Should fail because 2-bit pool can't fit 64 tokens (only has 32)
        # But img_page_counts is clamped: max_2bit = (64//32)*32 = 64,
        # but we ask for 2 pages = 64 tokens. alloc_2bit.alloc(64) needs 2 pages,
        # but only 1 page available (page 1; page 0 is reserved).
        # This depends on MockSubAllocator capacity. size_2bit=32 → num_pages=1
        # _next_page starts at 1, so 1 page available. Requesting 2 pages → None.
        self.assertIsNone(out)

    def test_oom_4bit_returns_none(self):
        """Returns None if 4-bit pool is exhausted during mixed alloc."""
        alloc = self._make_alloc(size_2bit=256, size_4bit=32)

        # 96 tokens: 2 pages 2-bit (64), 1 page 4-bit (32)
        # 4-bit pool has 32 tokens (1 page). But page 0 is reserved,
        # so only page 1 is available. Should succeed.
        # Let's exhaust 4-bit first
        alloc.alloc_4bit._next_page = alloc.alloc_4bit.num_pages + 1  # exhaust

        prefix_lens = torch.tensor([0], dtype=torch.int64)
        seq_lens = torch.tensor([96], dtype=torch.int64)
        last_loc = torch.tensor([-1], dtype=torch.int64)

        out = alloc.alloc_extend(
            prefix_lens, prefix_lens, seq_lens, seq_lens,
            last_loc, extend_num_tokens=96,
            img_page_counts=[2],
        )

        self.assertIsNone(out)


class TestAllocDecode(unittest.TestCase):
    """Tests for alloc_decode: last_loc is always in 4-bit space."""

    def setUp(self):
        self.ps = 32

    def _make_alloc(self, size_2bit=256, size_4bit=256):
        return _build_allocator(size_2bit, size_4bit, self.ps)

    def test_normal_4bit_continuation(self):
        """Decode with last_loc in 4-bit range: simple continuation."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset
        ps = self.ps

        # last_loc at physical 4-bit index 45 (mid-page), seq_len arbitrary
        last_loc = torch.tensor([vo + 45], dtype=torch.int64)
        seq_lens = torch.tensor([50], dtype=torch.int64)

        out = alloc.alloc_decode(seq_lens, seq_lens, last_loc)

        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 1)
        # Should be in 4-bit range
        self.assertTrue(out[0].item() >= vo)

    def test_batch_decode(self):
        """Batch decode with multiple 4-bit last_locs."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset
        ps = self.ps

        # Request 0: mid-page, Request 1: end of page (needs new page), Request 2: mid-page
        last_loc = torch.tensor([vo + 45, vo + 63, vo + 10], dtype=torch.int64)
        seq_lens = torch.tensor([50, 65, 20], dtype=torch.int64)

        out = alloc.alloc_decode(seq_lens, seq_lens, last_loc)

        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 3)
        self.assertTrue(torch.all(out >= vo))

        # Request 1 (end of page 1): should start new page
        phys_1 = out[1].item() - vo
        self.assertEqual(phys_1 % ps, 0)

    def test_4bit_continuation_at_page_boundary(self):
        """Decode when last_loc is at position 31 in page (end of page)."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset
        ps = self.ps

        # Physical 4-bit index 31 → end of page 0. Next token needs new page.
        last_loc = torch.tensor([vo + 31], dtype=torch.int64)
        # fake_seq_lens = (31 % 32) + 2 = 33, and 33 % 32 == 1 → new page allocated
        seq_lens = torch.tensor([33], dtype=torch.int64)

        out = alloc.alloc_decode(seq_lens, seq_lens, last_loc)

        self.assertIsNotNone(out)
        phys = out[0].item() - vo
        # Should be start of a new page
        self.assertEqual(phys % ps, 0)

    def test_4bit_continuation_mid_page(self):
        """Decode when last_loc is mid-page: stays in same page."""
        alloc = self._make_alloc()
        vo = alloc.virt_offset
        ps = self.ps

        # Physical 4-bit index 10 → mid-page. Next token is index 11.
        last_loc = torch.tensor([vo + 10], dtype=torch.int64)
        # fake_seq_lens = (10 % 32) + 2 = 12, and 12 % 32 != 1 → same page
        seq_lens = torch.tensor([12], dtype=torch.int64)

        out = alloc.alloc_decode(seq_lens, seq_lens, last_loc)

        self.assertIsNotNone(out)
        phys = out[0].item() - vo
        # Should be last_loc + 1 = 11 (same page)
        self.assertEqual(phys, 11)

    def test_oom_returns_none(self):
        """Returns None if 4-bit pool has no pages left."""
        alloc = self._make_alloc(size_4bit=32)
        vo = alloc.virt_offset
        # Exhaust 4-bit pool
        alloc.alloc_4bit._next_page = alloc.alloc_4bit.num_pages + 1

        # End of page → needs new page, but pool is exhausted
        last_loc = torch.tensor([vo + 31], dtype=torch.int64)
        seq_lens = torch.tensor([33], dtype=torch.int64)

        out = alloc.alloc_decode(seq_lens, seq_lens, last_loc)

        self.assertIsNone(out)


class TestAllocAndFreeRoundtrip(unittest.TestCase):
    """Integration-style tests verifying alloc → free → alloc cycle."""

    def test_free_routes_to_correct_pools(self):
        """free() splits indices by virt_offset and routes to correct sub-allocator."""
        alloc = _build_allocator()
        vo = alloc.virt_offset

        # Mock free on both sub-allocators
        alloc.alloc_2bit.free = MagicMock()
        alloc.alloc_4bit.free = MagicMock()

        # Mix of 2-bit and 4-bit indices
        indices = torch.tensor([10, 20, vo + 5, vo + 100], dtype=torch.int64)
        alloc.free(indices)

        # 2-bit pool should get [10, 20]
        call_2bit = alloc.alloc_2bit.free.call_args[0][0]
        torch.testing.assert_close(call_2bit, torch.tensor([10, 20], dtype=torch.int64))

        # 4-bit pool should get [5, 100] (after subtracting virt_offset)
        call_4bit = alloc.alloc_4bit.free.call_args[0][0]
        torch.testing.assert_close(call_4bit, torch.tensor([5, 100], dtype=torch.int64))

    def test_free_only_2bit(self):
        """free() with only 2-bit indices doesn't touch 4-bit pool."""
        alloc = _build_allocator()
        alloc.alloc_2bit.free = MagicMock()
        alloc.alloc_4bit.free = MagicMock()

        indices = torch.tensor([10, 20, 30], dtype=torch.int64)
        alloc.free(indices)

        alloc.alloc_2bit.free.assert_called_once()
        alloc.alloc_4bit.free.assert_not_called()

    def test_free_only_4bit(self):
        """free() with only 4-bit indices doesn't touch 2-bit pool."""
        alloc = _build_allocator()
        vo = alloc.virt_offset
        alloc.alloc_2bit.free = MagicMock()
        alloc.alloc_4bit.free = MagicMock()

        indices = torch.tensor([vo + 10, vo + 20], dtype=torch.int64)
        alloc.free(indices)

        alloc.alloc_2bit.free.assert_not_called()
        alloc.alloc_4bit.free.assert_called_once()

    def test_alloc_default_goes_to_4bit(self):
        """Default alloc() routes everything to 4-bit pool."""
        alloc = _build_allocator()
        vo = alloc.virt_offset

        out = alloc.alloc(32)
        self.assertIsNotNone(out)
        self.assertEqual(out.shape[0], 32)
        self.assertTrue(torch.all(out >= vo))


if __name__ == "__main__":
    unittest.main()
