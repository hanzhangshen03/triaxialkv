"""GPU correctness tests for ``fused_mixed_alloc_extend_kernel``.

These exercise the Triton kernel directly (not the Python allocator wrapper) and
compare its ``out_indices`` against an independent CPU oracle that builds the
answer a completely different way — it computes the 2-bit and 4-bit slot lists
separately and interleaves them by the bitmask, sharing none of the kernel's
cumsum/rank machinery. Because the comparison is kernel-vs-oracle (not
old-kernel-vs-new-kernel), the suite passes on both the pre- and
post-optimization kernels, which is what makes it a regression guard for the
single-cumsum / single-scalar rewrite and the BLOCK change.

Run (inside the project env, on a CUDA box):
    python -m pytest test/registered/radix_cache/test_fused_mixed_alloc_extend_kernel.py -q
"""

import random
import unittest

import torch

CUDA = torch.cuda.is_available()
if CUDA:
    from sglang.srt.mem_cache.mixed_bitwidth_memory_pool import (
        fused_mixed_alloc_extend_kernel,
    )
    from sglang.srt.utils import next_power_of_2

PS = 32  # page_size (mixed-bw pools are fixed at 32)
VO = 100_000  # virt_offset; any value > all 2-bit slots used below


def _ceil_div(a, b):
    return (a + b - 1) // b


def _oracle(prefix_lens, seq_lens, last_loc, n_2bit, bitmask, free2, free4,
            virt_offset=VO, page_size=PS):
    """Independent reference. Returns expected out_indices as a list[int]."""
    bs = len(prefix_lens)
    ext = [seq_lens[i] - prefix_lens[i] for i in range(bs)]
    n4 = [ext[i] - n_2bit[i] for i in range(bs)]

    # cross-request page-start offsets
    out_start, n2_page_start, new_page_start = [], [], []
    acc_ext = acc_n2 = acc_nnp = 0
    nnp = []
    for i in range(bs):
        out_start.append(acc_ext)
        n2_page_start.append(acc_n2 // page_size)
        seq4 = prefix_lens[i] + n4[i]
        nnp_i = _ceil_div(seq4, page_size) - _ceil_div(prefix_lens[i], page_size)
        new_page_start.append(acc_nnp)
        nnp.append(nnp_i)
        acc_ext += ext[i]
        acc_n2 += n_2bit[i]
        acc_nnp += nnp_i

    out = [0] * sum(ext)
    for i in range(bs):
        pre, n2, e = prefix_lens[i], n_2bit[i], ext[i]
        seq4 = pre + n4[i]
        ll = last_loc[i]
        ll_phys = ll - virt_offset if ll >= virt_offset else -1
        ceil_pre = _ceil_div(pre, page_size) * page_size
        part1 = min(seq4, ceil_pre) - pre
        part2 = (seq4 // page_size) * page_size - ceil_pre
        p3_page = free4[max(new_page_start[i] + nnp[i] - 1, 0)]

        def slot2(k2):
            page = free2[n2_page_start[i] + k2 // page_size]
            return page * page_size + k2 % page_size

        def slot4(k4):
            if k4 < part1:
                s = ll_phys + 1 + k4
            elif k4 < part1 + part2:
                r = k4 - part1
                s = free4[new_page_start[i] + r // page_size] * page_size + r % page_size
            else:
                r = k4 - part1 - part2
                s = p3_page * page_size + r
            return s + virt_offset

        seen2 = k2c = k4c = 0
        for t in range(e):
            b = bitmask[out_start[i] + t]
            admitted = False
            if b == 2:
                seen2 += 1
                admitted = seen2 <= n2
            if admitted:
                out[out_start[i] + t] = slot2(k2c)
                k2c += 1
            else:
                out[out_start[i] + t] = slot4(k4c)
                k4c += 1
    return out


def _run_kernel(prefix_lens, seq_lens, last_loc, n_2bit, bitmask, free2, free4,
                block, virt_offset=VO, page_size=PS):
    dev = "cuda"
    bs = len(prefix_lens)
    pre_t = torch.tensor(prefix_lens, dtype=torch.int64, device=dev)
    seq_t = torch.tensor(seq_lens, dtype=torch.int64, device=dev)
    ll_t = torch.tensor(last_loc, dtype=torch.int64, device=dev)
    n2_t = torch.tensor(n_2bit, dtype=torch.int64, device=dev)
    f2_t = torch.tensor(free2, dtype=torch.int64, device=dev)
    f4_t = torch.tensor(free4, dtype=torch.int64, device=dev)
    mask_t = torch.tensor(bitmask, dtype=torch.int32, device=dev)
    ext_total = sum(s - p for p, s in zip(prefix_lens, seq_lens))
    out_t = torch.empty(ext_total, dtype=torch.int64, device=dev)

    fused_mixed_alloc_extend_kernel[(bs,)](
        pre_t, seq_t, ll_t, n2_t, f2_t, f4_t, mask_t, out_t,
        virt_offset, next_power_of_2(bs), page_size, block,
    )
    return out_t.cpu().tolist()


# Free lists big enough that no index ever runs off the end.
FREE2 = list(range(1, 20_000))
FREE4 = list(range(1, 20_000))
BLOCKS = [1, 2, 4, 32, 64, 256, 2048, 4096]


def _gen_valid_case(rng):
    """Production-invariant case: per request the mask has exactly n_2bit twos
    (n_2bit a multiple of page_size), interleaved arbitrarily with 4s."""
    bs = rng.randint(1, 4)
    prefix_lens, seq_lens, n_2bit, last_loc, segs = [], [], [], [], []
    for _ in range(bs):
        pre = rng.choice([0, 1, 31, 32, 33, 70, rng.randint(0, 200)])
        e = rng.randint(1, 400)
        seq = pre + e
        npages = rng.randint(0, e // PS) if e >= PS else 0
        n2 = npages * PS
        ll = -1 if (pre == 0 or rng.random() < 0.3) else VO + rng.randint(0, 800)
        seg = [2] * n2 + [4] * (e - n2)
        rng.shuffle(seg)
        prefix_lens.append(pre); seq_lens.append(seq)
        n_2bit.append(n2); last_loc.append(ll); segs.append(seg)
    bitmask = [b for seg in segs for b in seg]
    return dict(prefix_lens=prefix_lens, seq_lens=seq_lens, last_loc=last_loc,
                n_2bit=n_2bit, bitmask=bitmask, free2=FREE2, free4=FREE4)


@unittest.skipUnless(CUDA, "fused_mixed_alloc_extend_kernel requires CUDA")
class TestFusedMixedAllocExtendKernel(unittest.TestCase):

    def _check(self, case):
        expected = _oracle(**case)
        for block in BLOCKS:
            got = _run_kernel(block=block, **case)
            self.assertEqual(
                got, expected,
                msg=f"kernel != oracle at BLOCK={block}",
            )

    # ── explicit edge cases ────────────────────────────────────────────
    def test_all_4bit_fresh(self):
        self._check(dict(prefix_lens=[0], seq_lens=[100], last_loc=[-1],
                         n_2bit=[0], bitmask=[4] * 100, free2=FREE2, free4=FREE4))

    def test_all_2bit_fresh_exact_pages(self):
        self._check(dict(prefix_lens=[0], seq_lens=[96], last_loc=[-1],
                         n_2bit=[96], bitmask=[2] * 96, free2=FREE2, free4=FREE4))

    def test_interleaved_continue_4bit_partial_page(self):
        # prefix ends mid 4-bit page; extend = 32 image (2-bit) + 31 text (4-bit)
        mask = [2] * 32 + [4] * 31
        self._check(dict(prefix_lens=[33], seq_lens=[96], last_loc=[VO + 32],
                         n_2bit=[32], bitmask=mask, free2=FREE2, free4=FREE4))

    def test_alternating_mask(self):
        # 64 tokens alternating 2/4, but only 32 twos -> 1 full 2-bit page
        mask = [2 if t % 2 == 0 else 4 for t in range(64)]
        self._check(dict(prefix_lens=[0], seq_lens=[64], last_loc=[-1],
                         n_2bit=[32], bitmask=mask, free2=FREE2, free4=FREE4))

    def test_part3_trailing_partial_page(self):
        # 4-bit extend spanning a full page + a 4-token tail (exercises part3)
        self._check(dict(prefix_lens=[0], seq_lens=[36], last_loc=[-1],
                         n_2bit=[0], bitmask=[4] * 36, free2=FREE2, free4=FREE4))

    def test_multi_request(self):
        self._check(dict(
            prefix_lens=[0, 33, 0], seq_lens=[64, 96, 32],
            last_loc=[-1, VO + 32, -1], n_2bit=[32, 32, 0],
            bitmask=([2] * 32 + [4] * 32) + ([2] * 32 + [4] * 31) + [4] * 32,
            free2=FREE2, free4=FREE4))

    def test_cap_excess_twos_demoted(self):
        # mask carries more 2s (64) than allocated (n_2bit=32): the safety-net
        # cap must route the extra 32 twos to the 4-bit pool. Kernel and oracle
        # model the cap identically, so they must still agree.
        self._check(dict(prefix_lens=[0], seq_lens=[64], last_loc=[-1],
                         n_2bit=[32], bitmask=[2] * 64, free2=FREE2, free4=FREE4))

    # ── randomized ─────────────────────────────────────────────────────
    def test_randomized_valid_regime(self):
        rng = random.Random(1234)
        for _ in range(400):
            self._check(_gen_valid_case(rng))

    # ── output sanity: every produced slot is unique & correctly routed ─
    def test_indices_unique_and_routed(self):
        # Fresh requests only (prefix=0, last_loc=-1): every slot is drawn from
        # the free lists, and the cumulative page-start offsets give each request
        # a disjoint slice, so all allocated slots are globally unique. (For
        # *continued* requests, part-1 slots reuse the prefix's existing page,
        # which the arbitrary test last_loc can't model without collisions — the
        # oracle comparison above already covers those.)
        rng = random.Random(7)
        for _ in range(50):
            bs = rng.randint(1, 4)
            prefix_lens, seq_lens, n_2bit, segs = [], [], [], []
            for _ in range(bs):
                e = rng.randint(1, 400)
                npages = rng.randint(0, e // PS) if e >= PS else 0
                n2 = npages * PS
                seg = [2] * n2 + [4] * (e - n2)
                rng.shuffle(seg)
                prefix_lens.append(0); seq_lens.append(e)
                n_2bit.append(n2); segs.append(seg)
            case = dict(prefix_lens=prefix_lens, seq_lens=seq_lens,
                        last_loc=[-1] * bs, n_2bit=n_2bit,
                        bitmask=[b for s in segs for b in s],
                        free2=FREE2, free4=FREE4)
            # cross-check against the oracle, then assert global invariants.
            self.assertEqual(_run_kernel(block=2048, **case), _oracle(**case))
            got = torch.tensor(_run_kernel(block=2048, **case))
            self.assertEqual(len(torch.unique(got)), len(got),
                             "allocated slots must be unique")
            n2_total = sum(n_2bit)
            self.assertEqual(int((got < VO).sum()), n2_total,
                             "number of 2-bit slots must equal sum(n_2bit)")


if __name__ == "__main__":
    unittest.main()
