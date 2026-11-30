# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyright: reportArgumentType=false, reportCallIssue=false

"""Fused mixed-bitwidth decode attention: single stage1 kernel handles both INT2 and INT4."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.srt.layers.attention.triton_ops.decode_attention_int4 import (
    DEFAULT_GROUP_SIZE,
    _MIN_BLOCK_KV,
)


@triton.jit
def tanh(x):
    return 2 * tl.sigmoid(2 * x) - 1


# ---------------------------------------------------------------------------
# Magic-number dequant
# ---------------------------------------------------------------------------
# Quantized fields are shifted into the mantissa of a small power-of-two fp16
# base B so that bitcast(magic | field) == B + v exactly. This turns unpack
# into pure ALU work (SHF + LOP3) with no I2F conversions, which the XU pipe
# otherwise chokes on (~66% utilization with I2F conversions). The +B offset
# folds into the zero-point: v*s + z == (B + v)*s + (z - B*s), so dequant
# stays a single FMA per value with a per-group adjusted zero-point.
#
# B must be small for precision: the fp16 rounding of z' = z - B*s is
# O(B*s*2^-11), which for B=4 (INT2) / B=64 (INT4) is ~0.2% of the
# quantization step — negligible. (B=1024, the natural choice for byte
# fields, would inject errors comparable to the values themselves.)
#
# INT2 uses base 4.0 (0x4400, mantissa ulp 2^-8): the crumb lands at bits
# 8..9 of the fp16 word. INT4 uses base 64.0 (0x5400, mantissa ulp 2^-4):
# the nibble lands at bits 4..7. The unpack itself is inline PTX (CUDA-only)
# operating on byte *pairs* in one 32-bit register — see the helpers below.


@triton.jit
def _unpack_int2_magic(packed):
    """Unpack a uint8 tensor of packed INT2 fields into 4 fp16 tensors of
    magic (4.0 + v) values, one per bit-lane s (holding channel 4j + s of
    byte j).

    Processes byte pairs in one 32-bit register: PRMT spreads the two bytes
    into the two 16-bit halves, then one SHL + one LOP3 per lane emits an
    fp16x2 magic pair — ~9 ALU ops per 8 values with no I2F, roughly half
    the instructions of scalar shift+mask+or unpacking. The computation is
    per-byte position-independent, so it is agnostic to which two elements
    Triton packs together.
    """
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 tmp;
        prmt.b32 tmp, $4, 0, 0x4140;
        shl.b32 $0, tmp, 8;
        shl.b32 $1, tmp, 6;
        shl.b32 $2, tmp, 4;
        shl.b32 $3, tmp, 2;
        lop3.b32 $0, $0, 0x03000300, 0x44004400, 0xEA;
        lop3.b32 $1, $1, 0x03000300, 0x44004400, 0xEA;
        lop3.b32 $2, $2, 0x03000300, 0x44004400, 0xEA;
        lop3.b32 $3, $3, 0x03000300, 0x44004400, 0xEA;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[packed],
        dtype=(tl.float16, tl.float16, tl.float16, tl.float16),
        is_pure=True,
        pack=2,
    )


@triton.jit
def _unpack_int4_magic(packed):
    """Unpack a uint8 tensor of packed INT4 nibbles into 2 fp16 tensors of
    magic (64.0 + v) values: low nibble (channel 2j) and high nibble
    (channel 2j + 1). Same byte-pair PRMT scheme as _unpack_int2_magic;
    ~5 ALU ops per 4 values."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 tmp;
        prmt.b32 tmp, $2, 0, 0x4140;
        shl.b32 $0, tmp, 4;
        lop3.b32 $0, $0, 0x00F000F0, 0x54005400, 0xEA;
        lop3.b32 $1, tmp, 0x00F000F0, 0x54005400, 0xEA;
        }
        """,
        constraints="=r,=r,r",
        args=[packed],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=2,
    )

# ---------------------------------------------------------------------------
# Fused INT2+INT4 stage1 kernel (GQA)
# ---------------------------------------------------------------------------

@triton.jit
def _fwd_fused_mixed_bw_stage1(
    Q,
    K2_Buffer,  # [num_pages, H, D//4, page_size] uint8 (transposed per-page)
    K2_Scale_ZP,
    # Two pointers into the same fused V2 buffer: each (token, head) row holds
    # (D//4) bytes of packed INT2 data followed by NUM_GROUPS_V int32 scale/zp
    # words. V2_Packed views the buffer as uint8; V2_Scale_ZP views it as int32.
    V2_Packed,
    V2_Scale_ZP,
    K4_Buffer, K4_Scale_ZP,
    V4_Buffer, V4_Scale_ZP,
    sm_scale,
    kv_indptr, kv_indices,
    n_2bit_per_req,
    Att_Out, Att_Lse,
    num_kv_splits_2bit,
    num_kv_splits_4bit,
    virt_offset,
    # Q strides
    stride_qbs, stride_qh,
    # K2 strides (transposed page layout)
    stride_k2_page, stride_k2_h,
    stride_k2_scale_zp_bs, stride_k2_scale_zp_h,
    # V2 fused-buffer strides (uint8 view and int32 view of the same memory)
    stride_v2_packed_bs, stride_v2_packed_h,
    stride_v2_scale_zp_bs, stride_v2_scale_zp_h,
    # K4/V4 strides
    stride_k4_bs, stride_k4_h,
    stride_k4_scale_zp_bs, stride_k4_scale_zp_h,
    stride_v4_bs, stride_v4_h,
    stride_v4_scale_zp_bs, stride_v4_scale_zp_h,
    # Output strides
    stride_mid_ob, stride_mid_oh, stride_mid_os,
    # Constexprs
    kv_group_num: tl.constexpr,
    q_head_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    logit_cap: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    xai_temperature_len: tl.constexpr,
    page_size: tl.constexpr,
    quant_group_size: tl.constexpr,
    NUM_GROUPS_K: tl.constexpr,
    NUM_GROUPS_V: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    split_kv_id = tl.program_id(2)

    # ---- Shared prefix: head setup ----
    if BLOCK_H < kv_group_num:
        VALID_BLOCK_H: tl.constexpr = BLOCK_H
    else:
        VALID_BLOCK_H: tl.constexpr = kv_group_num

    cur_kv_head = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    mask_h = mask_h & (cur_head < q_head_num)

    # ---- Shared prefix: dimension offsets ----
    HALF_DK: tl.constexpr = BLOCK_DMODEL // 2
    HALF_DV: tl.constexpr = BLOCK_DV // 2
    QUARTER_DK: tl.constexpr = BLOCK_DMODEL // 4
    QUARTER_DV: tl.constexpr = BLOCK_DV // 4

    offs_dk = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dk = offs_dk < Lk
    mask_dv = offs_dv < Lv

    # ---- Shared prefix: sequence info & split routing ----
    cur_batch_kv_start = tl.load(kv_indptr + cur_batch)
    seq_len_2bit = tl.load(n_2bit_per_req + cur_batch)
    total_seq = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start
    seq_len_4bit = total_seq - seq_len_2bit
    n_splits_2 = tl.load(num_kv_splits_2bit + cur_batch)
    n_splits_4 = tl.load(num_kv_splits_4bit + cur_batch)

    is_int2 = split_kv_id < n_splits_2
    is_int4 = (~is_int2) & ((split_kv_id - n_splits_2) < n_splits_4)

    # With adaptive split counts, programs beyond s2+s4 have no work; exit
    # before touching Att_Out/Att_Lse (stage2 only reads split ids < s2+s4).
    if (~is_int2) & (~is_int4):
        return

    if xai_temperature_len > 0:
        offs_qidx = total_seq - 1
        xai_temperature_scale = 1.0 / tl.log2(float(xai_temperature_len))
        _qtemp = tl.log2(offs_qidx.to(tl.float32)) * xai_temperature_scale
        xai_temperature_reg = tl.where(
            offs_qidx > xai_temperature_len, _qtemp, 1.0
        )

    # ---- Shared accumulators ----
    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

    if is_int2:
        # Load Q once as [BLOCK_H, BLOCK_DMODEL] (coalesced) then split into the
        # 4 stride-4 cosets in registers. Channel c lands in coset c % 4 at
        # position c // 4, so reshape [BLOCK_DMODEL] → [QUARTER_DK, 2, 2] and
        # peel off cosets via two tl.split's: low halves cosets {0, 2}, high
        # halves cosets {1, 3} (coset_idx = c1*2 + c0; tl.split splits c0).
        # sm_scale is pre-folded into Q.
        #
        # Keeping 4 quarter-width dots (rather than one full-width dot over a
        # reshaped tile) matters: merging the unpacked coset axis back into
        # the channel axis is a leading-dim reshape, which Triton lowers via
        # a shared-memory round-trip per iteration. Keeping Q loop-invariant
        # (dequant applied to K, not folded into Q) also lets the compiler
        # hoist the dot A-operand layout conversion out of the loop.
        offs_q_base = (
            cur_batch * stride_qbs
            + cur_head[:, None] * stride_qh
        )
        q_full = (
            tl.load(
                Q + offs_q_base + offs_dk[None, :],
                mask=mask_h[:, None] & mask_dk[None, :], other=0.0,
            )
            * sm_scale
        ).to(tl.float16)
        q_4d = tl.reshape(q_full, [BLOCK_H, QUARTER_DK, 2, 2])
        q_lo, q_hi = tl.split(q_4d)  # [BLOCK_H, QUARTER_DK, 2] each
        q_0, q_2 = tl.split(q_lo)
        q_1, q_3 = tl.split(q_hi)

        # 4 separate accumulators, one per V coset segment; interleaved back
        # to full width once after the loop.
        acc_0 = tl.zeros([BLOCK_H, QUARTER_DV], dtype=tl.float32)
        acc_1 = tl.zeros([BLOCK_H, QUARTER_DV], dtype=tl.float32)
        acc_2 = tl.zeros([BLOCK_H, QUARTER_DV], dtype=tl.float32)
        acc_3 = tl.zeros([BLOCK_H, QUARTER_DV], dtype=tl.float32)

        kv_len_per_split = (
            tl.cdiv(tl.cdiv(seq_len_2bit, n_splits_2), MIN_BLOCK_KV)
            * MIN_BLOCK_KV
        )
        split_kv_start = kv_len_per_split * split_kv_id
        split_kv_end = tl.minimum(
            split_kv_start + kv_len_per_split, seq_len_2bit
        )

        offs_pack_k2 = tl.arange(0, BLOCK_DMODEL // 4)
        offs_pack_v2 = tl.arange(0, BLOCK_DV // 4)
        # V2 scale/zp lives PACK_INT32_DV int32s into each fused row, right after
        # the (BLOCK_DV // 4) bytes of packed INT2 data.
        PACK_INT32_DV: tl.constexpr = BLOCK_DV // 16
        offs_groups_v = tl.arange(0, NUM_GROUPS_V) + PACK_INT32_DV
        offs_dk_quarter = tl.arange(0, QUARTER_DK)
        mask_dk_q0 = (offs_dk_quarter * 4) < Lk
        mask_dk_q1 = (offs_dk_quarter * 4 + 1) < Lk
        mask_dk_q2 = (offs_dk_quarter * 4 + 2) < Lk
        mask_dk_q3 = (offs_dk_quarter * 4 + 3) < Lk

        for start_n in range(split_kv_start, split_kv_end, BLOCK_N):
            # INT2 allocation invariant (fused_mixed_alloc_extend_kernel):
            # 2-bit segments consist of full, in-order pages — slot k of a
            # page lives at page*page_size + k, and n_2bit_per_req is always
            # a multiple of page_size. So one scalar index load per page
            # replaces the per-token [BLOCK_N] gather, token addresses are
            # derived affinely, and no tail masking is ever needed here.
            # int64 for address math: kv_indices may be int32 (cheaper loads),
            # but page_id * stride products overflow int32 on large pools.
            page_id = tl.load(
                kv_indices + cur_batch_kv_start + start_n
            ).to(tl.int64) // page_size
            offs_buf_k = (
                page_id * stride_k2_page
                + cur_kv_head * stride_k2_h
                + offs_pack_k2[:, None] * BLOCK_N
                + tl.arange(0, BLOCK_N)[None, :]
            )
            # Unmasked load (page is always fully allocated) → vectorized LDG
            k2_packed = tl.load(K2_Buffer + offs_buf_k)  # [D//4, N]

            # Per-channel K2 scale/zp: coset-major layout
            # K2_Scale_ZP[..., c*QUARTER_DK + i] holds scale/zp for original
            # channel 4i + c, so each per-coset load is a contiguous QUARTER_DK
            # int32 chunk → coalesced.
            offs_sc_base = (
                page_id * stride_k2_scale_zp_bs
                + cur_kv_head * stride_k2_scale_zp_h
            )
            k_sc_zp_0 = tl.load(
                K2_Scale_ZP + offs_sc_base + offs_dk_quarter,
                mask=mask_dk_q0, other=0,
            )
            k_sc_zp_1 = tl.load(
                K2_Scale_ZP + offs_sc_base + offs_dk_quarter + QUARTER_DK,
                mask=mask_dk_q1, other=0,
            )
            k_sc_zp_2 = tl.load(
                K2_Scale_ZP + offs_sc_base + offs_dk_quarter + 2 * QUARTER_DK,
                mask=mask_dk_q2, other=0,
            )
            k_sc_zp_3 = tl.load(
                K2_Scale_ZP + offs_sc_base + offs_dk_quarter + 3 * QUARTER_DK,
                mask=mask_dk_q3, other=0,
            )
            k_s0 = (k_sc_zp_0 & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            k_z0 = ((k_sc_zp_0 >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            k_s1 = (k_sc_zp_1 & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            k_z1 = ((k_sc_zp_1 >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            k_s2 = (k_sc_zp_2 & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            k_z2 = ((k_sc_zp_2 >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            k_s3 = (k_sc_zp_3 & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            k_z3 = ((k_sc_zp_3 >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)

            # Magic unpack per coset: [D//4, N] each of (4 + raw) as fp16
            # (packed byte-pair PRMT+SHL+LOP3, no I2F, no cross-lane
            # reshape). The +4 offset folds into per-coset adjusted
            # zero-points, so dequant is a single FMA per value.
            k_m0, k_m1, k_m2, k_m3 = _unpack_int2_magic(k2_packed)
            k_z0a = k_z0 - 4.0 * k_s0
            k_z1a = k_z1 - 4.0 * k_s1
            k_z2a = k_z2 - 4.0 * k_s2
            k_z3a = k_z3 - 4.0 * k_s3
            k0 = k_m0 * k_s0[:, None] + k_z0a[:, None]
            k1 = k_m1 * k_s1[:, None] + k_z1a[:, None]
            k2_dq = k_m2 * k_s2[:, None] + k_z2a[:, None]
            k3 = k_m3 * k_s3[:, None] + k_z3a[:, None]

            qk = tl.dot(q_0, k0)
            qk += tl.dot(q_1, k1)
            qk += tl.dot(q_2, k2_dq)
            qk += tl.dot(q_3, k3)
            if logit_cap > 0:
                qk = logit_cap * tanh(qk / logit_cap)
            if xai_temperature_len > 0:
                qk *= xai_temperature_reg
            qk = tl.where(mask_h[:, None], qk, float("-inf"))

            # -- Running softmax --
            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            acc_0 *= re_scale[:, None]
            acc_1 *= re_scale[:, None]
            acc_2 *= re_scale[:, None]
            acc_3 *= re_scale[:, None]

            # -- V2 load + dequant (affine addresses from the page id; both
            #    loads unmasked — pages are always full) --
            phys2 = page_id * page_size + tl.arange(0, BLOCK_N)
            # Both loads index into the same fused buffer; uint8 view picks up the
            # packed bytes, int32 view picks up the trailing scale/zp words.
            offs_buf_v = (
                phys2[:, None] * stride_v2_packed_bs
                + cur_kv_head * stride_v2_packed_h
                + offs_pack_v2[None, :]
            )
            v2_packed = tl.load(V2_Packed + offs_buf_v)
            offs_v_sg = (
                phys2[:, None] * stride_v2_scale_zp_bs
                + cur_kv_head * stride_v2_scale_zp_h
                + offs_groups_v[None, :]
            )
            v_scale_zp = tl.load(V2_Scale_ZP + offs_v_sg)

            # Magic unpack per coset segment [N, D//4] (channels 4j + s), so
            # the fp16x2 register pairing from the asm block flows straight
            # into the dequant FMAs and segment dots with no reshape.
            v_m0, v_m1, v_m2, v_m3 = _unpack_int2_magic(v2_packed)

            # V scale/zp: [N, NUM_GROUPS_V] -> broadcast [N, QUARTER_DV]
            # (each coset segment sees the same per-group scale/zp).
            GROUP_QUARTER: tl.constexpr = quant_group_size // 4
            v_scale = (v_scale_zp & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            v_zp = ((v_scale_zp >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            v_zpa = v_zp - 4.0 * v_scale
            v_s = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(v_scale, [BLOCK_N, NUM_GROUPS_V, 1]),
                    [BLOCK_N, NUM_GROUPS_V, GROUP_QUARTER],
                ),
                [BLOCK_N, QUARTER_DV],
            )
            v_z = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(v_zpa, [BLOCK_N, NUM_GROUPS_V, 1]),
                    [BLOCK_N, NUM_GROUPS_V, GROUP_QUARTER],
                ),
                [BLOCK_N, QUARTER_DV],
            )

            p16 = p.to(tl.float16)
            acc_0 += tl.dot(p16, v_m0 * v_s + v_z)
            acc_1 += tl.dot(p16, v_m1 * v_s + v_z)
            acc_2 += tl.dot(p16, v_m2 * v_s + v_z)
            acc_3 += tl.dot(p16, v_m3 * v_s + v_z)
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

        # Interleave 4 coset accumulators to full width [BLOCK_H, BLOCK_DV]
        acc_02 = tl.interleave(acc_0, acc_2)
        acc_13 = tl.interleave(acc_1, acc_3)
        acc = tl.interleave(acc_02, acc_13)

    elif is_int4:
        # Load full-width Q [BLOCK_H, BLOCK_DMODEL] then split into even/odd
        # channel halves; sm_scale pre-folded. Two narrow dots against
        # k_low/k_high already in [HALF_DK, N] form (no tl.trans, and no
        # leading-dim reshape that would round-trip through shared memory).
        q_int4 = (
            tl.load(
                Q + cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_dk[None, :],
                mask=mask_h[:, None] & mask_dk[None, :], other=0.0,
            )
            * sm_scale
        ).to(tl.float16)
        q_even, q_odd = tl.split(tl.reshape(q_int4, [BLOCK_H, HALF_DK, 2]))

        # 2 separate accumulators, one per V nibble lane (even/odd channels);
        # interleaved back to full width once after the loop.
        acc_even = tl.zeros([BLOCK_H, HALF_DV], dtype=tl.float32)
        acc_odd = tl.zeros([BLOCK_H, HALF_DV], dtype=tl.float32)

        int4_local_split = split_kv_id - n_splits_2
        kv_len_per_split = (
            tl.cdiv(tl.cdiv(seq_len_4bit, n_splits_4), MIN_BLOCK_KV)
            * MIN_BLOCK_KV
        )
        split_kv_start = kv_len_per_split * int4_local_split
        split_kv_end = tl.minimum(
            split_kv_start + kv_len_per_split, seq_len_4bit
        )
        int4_kv_start = cur_batch_kv_start + seq_len_2bit

        offs_pack_k4 = tl.arange(0, HALF_DK)
        offs_pack_v4 = tl.arange(0, HALF_DV)
        offs_groups_k = tl.arange(0, NUM_GROUPS_K)
        offs_groups_v = tl.arange(0, NUM_GROUPS_V)

        for start_n in range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            valid_n = offs_n < split_kv_end

            kv_loc = tl.load(
                kv_indices + int4_kv_start + offs_n,
                mask=valid_n, other=0,
            )
            # int64 for address math: kv_indices may be int32 (cheaper loads),
            # but phys4 * stride products overflow int32 on large pools.
            phys4 = kv_loc.to(tl.int64) - virt_offset

            # -- K4 load (storage stays [T4, H, D//2]; transposed offsets give
            #    [HALF_DK, N] tile so the dot can consume k_low/k_high directly
            #    without tl.trans) --
            offs_buf_k = (
                phys4[None, :] * stride_k4_bs
                + cur_kv_head * stride_k4_h
                + offs_pack_k4[:, None]
            )
            k4_packed = tl.load(
                K4_Buffer + offs_buf_k, mask=valid_n[None, :], other=0,
            )  # [HALF_DK, BLOCK_N]
            offs_k_sg = (
                phys4[None, :] * stride_k4_scale_zp_bs
                + cur_kv_head * stride_k4_scale_zp_h
                + offs_groups_k[:, None]
            )
            k_scale_zp = tl.load(
                K4_Scale_ZP + offs_k_sg, mask=valid_n[None, :], other=0,
            )  # [NUM_GROUPS_K, BLOCK_N]

            # Magic unpack per nibble lane: [HALF_DK, N] each of (64 + raw)
            # fp16 (packed byte-pair PRMT+SHL+LOP3, no I2F, no cross-lane
            # reshape). The +64 offset folds into the adjusted zero-point.
            k_m_low, k_m_high = _unpack_int4_magic(k4_packed)
            k_scale = (k_scale_zp & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            k_zp = ((k_scale_zp >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            k_zpa = k_zp - 64.0 * k_scale
            GROUP_HALF: tl.constexpr = quant_group_size // 2
            k_s = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(k_scale, [NUM_GROUPS_K, 1, BLOCK_N]),
                    [NUM_GROUPS_K, GROUP_HALF, BLOCK_N],
                ),
                [HALF_DK, BLOCK_N],
            )
            k_z = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(k_zpa, [NUM_GROUPS_K, 1, BLOCK_N]),
                    [NUM_GROUPS_K, GROUP_HALF, BLOCK_N],
                ),
                [HALF_DK, BLOCK_N],
            )
            k_low = k_m_low * k_s + k_z
            k_high = k_m_high * k_s + k_z

            # -- QK as two half-D dots, no tl.trans --
            qk = tl.dot(q_even, k_low)
            qk += tl.dot(q_odd, k_high)
            if logit_cap > 0:
                qk = logit_cap * tanh(qk / logit_cap)
            if xai_temperature_len > 0:
                qk *= xai_temperature_reg
            qk = tl.where(
                mask_h[:, None] & valid_n[None, :], qk, float("-inf"),
            )

            # -- Running softmax --
            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            acc_even *= re_scale[:, None]
            acc_odd *= re_scale[:, None]

            # -- V4 load + dequant --
            offs_buf_v = (
                phys4[:, None] * stride_v4_bs
                + cur_kv_head * stride_v4_h
                + offs_pack_v4[None, :]
            )
            v4_packed = tl.load(
                V4_Buffer + offs_buf_v, mask=valid_n[:, None], other=0,
            )
            offs_v_sg = (
                phys4[:, None] * stride_v4_scale_zp_bs
                + cur_kv_head * stride_v4_scale_zp_h
                + offs_groups_v[None, :]
            )
            v_scale_zp = tl.load(
                V4_Scale_ZP + offs_v_sg, mask=valid_n[:, None], other=0,
            )
            # Magic unpack per nibble lane [N, HALF_DV] (even/odd channels)
            # of (64 + raw) fp16, so the fp16x2 register pairing from the asm
            # block flows straight into the dequant FMAs and lane dots with
            # no reshape. The +64 offset folds into the adjusted zero-point.
            v_m_even, v_m_odd = _unpack_int4_magic(v4_packed)
            GROUP_HALF_V: tl.constexpr = quant_group_size // 2
            v_scale = (v_scale_zp & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            v_zp = ((v_scale_zp >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            v_zpa = v_zp - 64.0 * v_scale
            v_s = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(v_scale, [BLOCK_N, NUM_GROUPS_V, 1]),
                    [BLOCK_N, NUM_GROUPS_V, GROUP_HALF_V],
                ),
                [BLOCK_N, HALF_DV],
            )
            v_z = tl.reshape(
                tl.broadcast_to(
                    tl.reshape(v_zpa, [BLOCK_N, NUM_GROUPS_V, 1]),
                    [BLOCK_N, NUM_GROUPS_V, GROUP_HALF_V],
                ),
                [BLOCK_N, HALF_DV],
            )

            p16 = p.to(tl.float16)
            acc_even += tl.dot(p16, v_m_even * v_s + v_z)
            acc_odd += tl.dot(p16, v_m_odd * v_s + v_z)
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

        # Interleave lane accumulators to full width [BLOCK_H, BLOCK_DV]
        acc = tl.interleave(acc_even, acc_odd)

    # ---- Store partial results ----
    # Guard: empty splits (e_sum==0) must write 0, not NaN (0/0).
    safe_e_sum = tl.where(e_sum > 0, e_sum, 1.0)
    offs_mid_o = (
        cur_batch * stride_mid_ob
        + cur_head[:, None] * stride_mid_oh
        + split_kv_id * stride_mid_os
        + offs_dv[None, :]
    )
    tl.store(
        Att_Out + offs_mid_o,
        acc / safe_e_sum[:, None],
        mask=mask_h[:, None] & mask_dv[None, :],
    )

    offs_mid_o_1 = (
        cur_batch * stride_mid_ob
        + cur_head * stride_mid_oh
        + split_kv_id * stride_mid_os
    ) // Lv
    tl.store(
        Att_Lse + offs_mid_o_1,
        e_max + tl.log(e_sum),
        mask=mask_h,
    )


# ---------------------------------------------------------------------------
# Stage2 kernel — count-based validity
# ---------------------------------------------------------------------------

@triton.jit
def _fwd_kernel_stage2_split(
    Mid_O,
    Mid_O_1,
    O,
    num_kv_splits_2bit,
    num_kv_splits_4bit,
    sink_ptr,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_obs,
    stride_oh,
    MAX_KV_SPLITS: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    Lv: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)

    total_splits = tl.load(num_kv_splits_2bit + cur_batch) + tl.load(num_kv_splits_4bit + cur_batch)

    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv

    e_sum = 0.0
    e_max = -float("inf")
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    offs_v = cur_batch * stride_mid_ob + cur_head * stride_mid_oh + offs_d
    offs_logic = (cur_batch * stride_mid_ob + cur_head * stride_mid_oh) // Lv

    for split_kv_id in range(0, MAX_KV_SPLITS):
        if split_kv_id < total_splits:
            tv = tl.load(
                Mid_O + offs_v + split_kv_id * stride_mid_os,
                mask=mask_d, other=0.0,
            )
            tlogic = tl.load(
                Mid_O_1 + offs_logic + split_kv_id * stride_mid_os // Lv,
            )
            n_e_max = tl.maximum(tlogic, e_max)

            old_scale = tl.exp(e_max - n_e_max)
            acc *= old_scale
            exp_logic = tl.exp(tlogic - n_e_max)
            acc += exp_logic * tv

            e_sum = e_sum * old_scale + exp_logic
            e_max = n_e_max

    if HAS_SINK:
        cur_sink = tl.load(sink_ptr + cur_head)
        e_sum += tl.exp(cur_sink - e_max)

    tl.store(
        O + cur_batch * stride_obs + cur_head * stride_oh + offs_d,
        acc / e_sum,
        mask=mask_d,
    )


# ---------------------------------------------------------------------------
# Python dispatch wrappers
# ---------------------------------------------------------------------------

# Split allocation weights. Stage1 kernel time is bound by the slowest
# (batch, head_group, split) program, so splits should carry equal *work*, not
# equal *tokens*. Work per split scales with bits-per-token: 2 for 2-bit, 4 for
# 4-bit (the scale/zp overhead is a small correction and ignored here).
_SPLIT_WEIGHT_2BIT = 2
_SPLIT_WEIGHT_4BIT = 4

# Adaptive split targets (B200 sweep over the DRAM-scattered benchmark):
# measured optima sit at 512-token splits once the grid is saturated, and at
# thinner 256-token splits while the grid (batch * head_groups * splits) is
# below ~4k programs. _SPLIT_GRID_TARGET is the program count under which
# the thin-split override applies.
_SPLIT_CHUNK_TOKENS = tl.constexpr(512)
_SPLIT_CHUNK_TOKENS_MIN = tl.constexpr(256)
_SPLIT_GRID_TARGET = tl.constexpr(4096)


@triton.jit
def _alloc_bitwidth_splits(
    n2,
    seqlen,
    MAX_KV_SPLITS: tl.constexpr,
    WEIGHT_2BIT: tl.constexpr,
    WEIGHT_4BIT: tl.constexpr,
    grid_rows,
):
    """Allocate KV splits between a request's 2-bit and 4-bit segments,
    weighted by per-token work so every split carries ~equal load.

    ``grid_rows`` = batch * head_groups (host scalar). When > 0, the total
    split count adapts per request instead of always spending the full
    MAX_KV_SPLITS budget:

        total = clamp(max(cdiv(seq, 512),
                          min(cdiv(seq, 256), cdiv(4096, grid_rows))),
                      max(1, has2 + has4), MAX_KV_SPLITS)

    i.e. ~512 tokens per split (the measured optimum on B200 across batch
    sizes), thinned to 256-token splits only while the grid has fewer than
    ~4096 programs. ``grid_rows == 0`` keeps the legacy
    full-budget behavior.

    Single source of truth shared by the standalone
    _compute_mixed_bw_splits_kernel (vectorized over a BLOCK of requests) and the
    fused emission inside _partition_kernel (one scalar request per program).
    Works on scalars or vectors; ``n2``/``seqlen`` may be int32 or int64. Returns
    (s2, s4) as int32, with s2+s4 <= MAX_KV_SPLITS and >=1 split per present
    bitwidth when the budget allows.
    """
    n2 = n2.to(tl.int64)
    seqlen = seqlen.to(tl.int64)
    n4 = seqlen - n2
    has2 = (n2 > 0).to(tl.int32)
    has4 = (n4 > 0).to(tl.int32)

    if grid_rows > 0:
        s_chunk = tl.cdiv(seqlen, _SPLIT_CHUNK_TOKENS).to(tl.int32)
        s_thin = tl.cdiv(seqlen, _SPLIT_CHUNK_TOKENS_MIN).to(tl.int32)
        s_grid = tl.cdiv(_SPLIT_GRID_TARGET, grid_rows).to(tl.int32)
        total = tl.maximum(s_chunk, tl.minimum(s_thin, s_grid))
        # Every present bitwidth needs >= 1 split, or its tokens would be
        # silently dropped from attention (total = 1 with both present).
        total = tl.maximum(total, has2 + has4)
        total = tl.minimum(tl.maximum(total, 1), MAX_KV_SPLITS)
    else:
        total = tl.zeros_like(has2) + MAX_KV_SPLITS

    w2 = n2 * WEIGHT_2BIT
    w4 = n4 * WEIGHT_4BIT
    ratio = w2.to(tl.float32) / tl.maximum(w2 + w4, 1).to(tl.float32)
    # libdevice.rint: round-half-to-even, matches torch.round() semantics.
    s2 = libdevice.rint(ratio * total.to(tl.float32)).to(tl.int32)
    s2 = tl.minimum(tl.maximum(s2, has2), total - has4)
    s4 = (total - s2) * has4
    s2 = s2 * has2
    return s2, s4


@triton.jit
def _compute_mixed_bw_splits_kernel(
    n_2bit_per_req_ptr,    # [>=batch], int32
    kv_indptr_ptr,         # [batch+1], int64
    out_2bit_ptr,          # [batch], int32
    out_4bit_ptr,          # [batch], int32
    batch,
    grid_rows,
    MAX_KV_SPLITS: tl.constexpr,
    WEIGHT_2BIT: tl.constexpr,
    WEIGHT_4BIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per-request 2-bit / 4-bit split allocation over a BLOCK of requests;
    see _alloc_bitwidth_splits for the formula."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < batch

    start = tl.load(kv_indptr_ptr + offs, mask=mask, other=0)
    end = tl.load(kv_indptr_ptr + offs + 1, mask=mask, other=0)
    seq_lens = end - start  # int64
    n2 = tl.load(n_2bit_per_req_ptr + offs, mask=mask, other=0)

    s2, s4 = _alloc_bitwidth_splits(
        n2, seq_lens, MAX_KV_SPLITS, WEIGHT_2BIT, WEIGHT_4BIT, grid_rows
    )

    tl.store(out_2bit_ptr + offs, s2, mask=mask)
    tl.store(out_4bit_ptr + offs, s4, mask=mask)


def compute_mixed_bw_splits(
    n_2bit_per_req, kv_indptr, batch, max_kv_splits, grid_rows: int = 0
):
    """Compute per-bitwidth KV split counts via a single fused Triton kernel.

    Splits are shared between the 2-bit and 4-bit segments weighted by bytes
    loaded per split so all splits carry approximately equal work, with at
    least 1 split for each bitwidth that has tokens. ``grid_rows``
    (= batch * head_groups) enables per-request adaptive totals — see
    _alloc_bitwidth_splits; 0 keeps the legacy spend-the-full-budget behavior.

    Returns (num_kv_splits_2bit, num_kv_splits_4bit) as int32 tensors of shape [batch].
    """
    device = kv_indptr.device
    num_kv_splits_2bit = torch.empty((batch,), dtype=torch.int32, device=device)
    num_kv_splits_4bit = torch.empty((batch,), dtype=torch.int32, device=device)
    if batch == 0:
        return num_kv_splits_2bit, num_kv_splits_4bit

    BLOCK = min(triton.next_power_of_2(batch), 512)
    grid = (triton.cdiv(batch, BLOCK),)
    _compute_mixed_bw_splits_kernel[grid](
        n_2bit_per_req,
        kv_indptr,
        num_kv_splits_2bit,
        num_kv_splits_4bit,
        batch,
        grid_rows,
        MAX_KV_SPLITS=max_kv_splits,
        WEIGHT_2BIT=_SPLIT_WEIGHT_2BIT,
        WEIGHT_4BIT=_SPLIT_WEIGHT_4BIT,
        BLOCK=BLOCK,
        num_warps=1,
    )
    return num_kv_splits_2bit, num_kv_splits_4bit


def _fused_stage1_fwd(
    q,
    k2_buffer, k2_scale_zp,
    v2_combined,
    k4_buffer, k4_scale_zp,
    v4_buffer, v4_scale_zp,
    att_out, att_lse,
    kv_indptr, kv_indices,
    n_2bit_per_req,
    num_kv_splits_2bit,
    num_kv_splits_4bit,
    max_kv_splits,
    sm_scale,
    virt_offset,
    page_size,
    logit_cap,
    xai_temperature_len=-1,
    quant_group_size=DEFAULT_GROUP_SIZE,
):
    # Fused V2 buffer: each (token, head) row holds (BLOCK_DV//4) packed bytes
    # followed by (NUM_GROUPS_V*4) bytes of scale/zp (4 bytes per int32 group).
    # Storage dtype is uint8 (matches the pool's `v_buffer` convention); we
    # reinterpret as int32 for the scale/zp pointer. Both views address the
    # same memory so the kernel's two LDGs land on adjacent cache lines.
    assert v2_combined.dtype == torch.uint8, (
        f"v2_combined must be uint8, got {v2_combined.dtype}"
    )
    v2_packed = v2_combined
    v2_scale_zp = v2_combined.view(torch.int32)
    l_k = k4_buffer.shape[-1] * 2  # INT4: 2 values per byte
    l_v = v4_buffer.shape[-1] * 2
    batch, head_num = q.shape[0], q.shape[1]
    kv_group_num = q.shape[1] // k4_buffer.shape[1]

    block_dmodel = triton.next_power_of_2(l_k)
    block_dv = triton.next_power_of_2(l_v)
    num_groups_k = block_dmodel // quant_group_size
    num_groups_v = block_dv // quant_group_size

    # BLOCK_N == page_size: the INT2 loop loads one page id per block, so split
    # boundaries (multiples of MIN_BLOCK_KV) must also be page boundaries.
    assert page_size == _MIN_BLOCK_KV, f"mixed-bw decode requires page_size {_MIN_BLOCK_KV}"
    block_n = page_size
    block_h = 8

    grid = (
        batch,
        triton.cdiv(head_num, min(block_h, kv_group_num)),
        max_kv_splits,
    )

    # Launch-shape heuristic (swept on B200, both L2-hot and DRAM-scattered
    # working sets): when the grid saturates the GPU (large batch), 1
    # warp/CTA wins — no intra-CTA barriers and maximal CTAs/SM — with
    # 3-stage pipelining to cover DRAM latency. On small grids, wider CTAs
    # hide latency better.
    if grid[0] * grid[1] * grid[2] >= 2048:
        num_warps, num_stages = 1, 3
    else:
        num_warps, num_stages = 4, 3

    _fwd_fused_mixed_bw_stage1[grid](
        q,
        k2_buffer, k2_scale_zp,
        v2_packed,     # uint8 ptr to fused buffer (packed INT2 data at offset 0)
        v2_scale_zp,   # int32 ptr to same buffer (scale/zp at offset PACK_INT32_DV)
        k4_buffer, k4_scale_zp,
        v4_buffer, v4_scale_zp,
        sm_scale,
        kv_indptr, kv_indices,
        n_2bit_per_req,
        att_out, att_lse,
        num_kv_splits_2bit,
        num_kv_splits_4bit,
        virt_offset,
        # Q strides
        q.stride(0), q.stride(1),
        # K2 strides (transposed page layout: [num_pages, H, D//4, page_size])
        k2_buffer.stride(0), k2_buffer.stride(1),  # stride_k2_page, stride_k2_h
        k2_scale_zp.stride(0), k2_scale_zp.stride(1),
        # V2 fused-buffer strides — uint8 view first, int32 view second.
        v2_packed.stride(0), v2_packed.stride(1),
        v2_scale_zp.stride(0), v2_scale_zp.stride(1),
        # K4/V4 strides
        k4_buffer.stride(0), k4_buffer.stride(1),
        k4_scale_zp.stride(0), k4_scale_zp.stride(1),
        v4_buffer.stride(0), v4_buffer.stride(1),
        v4_scale_zp.stride(0), v4_scale_zp.stride(1),
        # Output strides
        att_out.stride(0), att_out.stride(1), att_out.stride(2),
        # Constexprs
        kv_group_num=kv_group_num,
        q_head_num=head_num,
        BLOCK_DMODEL=block_dmodel,
        BLOCK_DV=block_dv,
        BLOCK_N=block_n,
        BLOCK_H=block_h,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        logit_cap=logit_cap,
        Lk=l_k,
        Lv=l_v,
        xai_temperature_len=xai_temperature_len,
        page_size=page_size,
        quant_group_size=quant_group_size,
        NUM_GROUPS_K=num_groups_k,
        NUM_GROUPS_V=num_groups_v,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _stage2_split_fwd(
    logits,
    lse,
    q,
    o,
    lv,
    num_kv_splits_2bit,
    num_kv_splits_4bit,
    max_kv_splits,
    sinks=None,
):
    batch, head_num = q.shape[0], q.shape[1]
    block_dv = triton.next_power_of_2(lv)
    has_sink = sinks is not None

    grid = (batch, head_num)
    _fwd_kernel_stage2_split[grid](
        logits,
        lse,
        o,
        num_kv_splits_2bit,
        num_kv_splits_4bit,
        sinks,
        logits.stride(0),
        logits.stride(1),
        logits.stride(2),
        o.stride(0),
        o.stride(1),
        MAX_KV_SPLITS=max_kv_splits,
        BLOCK_DV=block_dv,
        Lv=lv,
        HAS_SINK=has_sink,
        num_warps=4,
        num_stages=2,
    )


def decode_attention_fwd_mixed_bw(
    q,
    k2_buffer,
    k2_scale_zp,
    v2_combined,
    k4_buffer,
    k4_scale_zp,
    v4_buffer,
    v4_scale_zp,
    o,
    kv_indptr,
    kv_indices,
    attn_logits,
    attn_lse,
    num_kv_splits,
    max_kv_splits,
    sm_scale,
    virt_offset,
    page_size,
    logit_cap=0.0,
    sinks=None,
    xai_temperature_len=-1,
    quant_group_size=DEFAULT_GROUP_SIZE,
    n_2bit_per_req=None,
    num_kv_splits_2bit=None,
    num_kv_splits_4bit=None,
):
    # INT2 segment invariant (relied on by the stage1 kernel): each request's
    # 2-bit prefix consists of full, in-order pages — kv_indices for the
    # prefix are consecutive within every page (slot = page*page_size + k)
    # and n_2bit_per_req is a multiple of page_size. This is guaranteed by
    # MixedBitwidthAllocator (full-page INT2 allocation) and preserved by the
    # bitwidth partition kernel. The kernel derives per-token INT2 addresses
    # from one scalar page id and loads them unmasked.
    batch = q.shape[0]
    assert max_kv_splits == attn_logits.shape[2]
    assert batch <= kv_indptr.shape[0] - 1
    assert batch <= attn_logits.shape[0]

    assert n_2bit_per_req is not None

    # Compute per-bitwidth split counts if not pre-computed
    if num_kv_splits_2bit is None or num_kv_splits_4bit is None:
        num_kv_splits_2bit, num_kv_splits_4bit = compute_mixed_bw_splits(
            n_2bit_per_req, kv_indptr, batch, max_kv_splits,
        )

    # Launch fused INT2+INT4 stage1 kernel
    _fused_stage1_fwd(
        q,
        k2_buffer, k2_scale_zp,
        v2_combined,
        k4_buffer, k4_scale_zp,
        v4_buffer, v4_scale_zp,
        attn_logits, attn_lse,
        kv_indptr, kv_indices,
        n_2bit_per_req,
        num_kv_splits_2bit,
        num_kv_splits_4bit,
        max_kv_splits,
        sm_scale,
        virt_offset,
        page_size,
        logit_cap,
        xai_temperature_len=xai_temperature_len,
        quant_group_size=quant_group_size,
    )

    # Stage2 reduction
    lv = v4_buffer.shape[-1] * 2  # separate INT4 buffer: D//2 -> D
    _stage2_split_fwd(
        attn_logits,
        attn_lse,
        q,
        o,
        lv,
        num_kv_splits_2bit,
        num_kv_splits_4bit,
        max_kv_splits,
        sinks=sinks,
    )
