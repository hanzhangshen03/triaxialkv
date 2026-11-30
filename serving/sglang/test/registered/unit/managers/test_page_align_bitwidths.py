"""Unit tests for _page_align_bitwidths global-gather logic."""

import unittest

from sglang.srt.managers.schedule_batch import _page_align_bitwidths


class TestPageAlignBitwidths(unittest.TestCase):

    def test_empty(self):
        self.assertEqual(_page_align_bitwidths([], 32), [])

    def test_all_4bit_unchanged(self):
        bw = [4] * 100
        self.assertEqual(_page_align_bitwidths(bw, 32), bw)

    def test_all_2bit_aligned_unchanged(self):
        bw = [2] * 64
        self.assertEqual(_page_align_bitwidths(bw, 32), bw)

    def test_all_2bit_unaligned_demotes_tail(self):
        bw = [2] * 35
        out = _page_align_bitwidths(bw, 32)
        self.assertEqual(out[:32], [2] * 32)
        self.assertEqual(out[32:], [4] * 3)

    def test_mixed_aligned_no_demotion(self):
        # Exactly 32 tagged-2 tokens scattered through a longer sequence.
        bw = ([4, 2] * 32) + [4, 4]
        self.assertEqual(sum(1 for b in bw if b == 2), 32)
        out = _page_align_bitwidths(bw, 32)
        self.assertEqual(out, bw)

    def test_mixed_unaligned_demotes_last_tagged2(self):
        # 33 tagged-2 tokens in two runs: 16 then 17.
        bw = [4] * 5 + [2] * 16 + [4] * 10 + [2] * 17 + [4] * 5
        n2_in = sum(1 for b in bw if b == 2)
        self.assertEqual(n2_in, 33)
        last_2_idx = len(bw) - 1 - 5  # tail of the 17-run, before trailing 4s
        self.assertEqual(bw[last_2_idx], 2)

        out = _page_align_bitwidths(bw, 32)
        self.assertEqual(sum(1 for b in out if b == 2), 32)
        # Specifically, the very last tagged-2 in input must be the demoted one.
        self.assertEqual(out[last_2_idx], 4)
        # All earlier tagged-2 positions remain 2.
        for i, b in enumerate(bw[:last_2_idx]):
            if b == 2:
                self.assertEqual(out[i], 2, f"tagged-2 at {i} wrongly demoted")

    def test_short_runs_globally_sum(self):
        # 8 short runs of 5 tagged-2 each → 40 total. Per-run scheme would
        # demote every run (5 < 32). Global gather keeps 32, demotes 8.
        bw = []
        for _ in range(8):
            bw.extend([2] * 5)
            bw.extend([4] * 3)
        self.assertEqual(sum(1 for b in bw if b == 2), 40)
        out = _page_align_bitwidths(bw, 32)
        self.assertEqual(sum(1 for b in out if b == 2), 32)

    def test_tail_demotion_skips_trailing_4bit(self):
        # 33 tagged-2, then a long tail of 4-bit. Demotion must come from
        # the last tagged-2 position, not from the 4-bit tail (which is
        # already 4-bit and shouldn't change).
        bw = [2] * 33 + [4] * 100
        out = _page_align_bitwidths(bw, 32)
        self.assertEqual(out[:32], [2] * 32)
        self.assertEqual(out[32], 4)  # demoted
        self.assertEqual(out[33:], [4] * 100)  # untouched

    def test_4bit_positions_never_change(self):
        bw = ([4, 2, 4, 2, 4, 2, 4, 2]) * 10  # 80 tokens, 40 each
        out = _page_align_bitwidths(bw, 32)
        for i, b_in in enumerate(bw):
            if b_in == 4:
                self.assertEqual(out[i], 4, f"4-bit at {i} flipped")

    def test_invariant_count_divisible_by_page_size(self):
        for total in [0, 1, 31, 32, 33, 64, 65, 100, 1000]:
            for n2 in {0, 1, total // 2, total - 1, total}:
                if n2 < 0 or n2 > total:
                    continue
                bw = [2] * n2 + [4] * (total - n2)
                out = _page_align_bitwidths(bw, 32)
                n2_out = sum(1 for b in out if b == 2)
                self.assertEqual(
                    n2_out % 32, 0,
                    f"n2_out={n2_out} not multiple of 32 (total={total}, n2={n2})",
                )
                self.assertEqual(
                    n2_out, n2 - (n2 % 32),
                    f"expected {n2 - (n2 % 32)}, got {n2_out} (total={total}, n2={n2})",
                )

    def test_demoted_positions_were_originally_tagged_2(self):
        # Property: any position whose value differs between input and
        # output must have been tagged 2 in input and 4 in output.
        import random
        random.seed(0)
        for _ in range(20):
            length = random.randint(0, 200)
            bw = [random.choice([2, 4]) for _ in range(length)]
            out = _page_align_bitwidths(bw, 32)
            self.assertEqual(len(out), len(bw))
            for i, (a, b) in enumerate(zip(bw, out)):
                if a != b:
                    self.assertEqual(a, 2, f"non-2 at {i} got changed")
                    self.assertEqual(b, 4, f"position {i} changed to non-4")

    def test_does_not_mutate_input(self):
        bw = [2] * 33 + [4] * 5
        snapshot = list(bw)
        _ = _page_align_bitwidths(bw, 32)
        self.assertEqual(bw, snapshot)

    def test_page_size_8(self):
        bw = [2] * 17
        out = _page_align_bitwidths(bw, 8)
        self.assertEqual(sum(1 for b in out if b == 2), 16)
        self.assertEqual(out[:16], [2] * 16)
        self.assertEqual(out[16:], [4])

    def test_page_size_1_no_demotion(self):
        # page_size=1 makes every count divisible; nothing is demoted.
        bw = [2, 4, 2, 4, 2]
        self.assertEqual(_page_align_bitwidths(bw, 1), bw)


if __name__ == "__main__":
    unittest.main()
