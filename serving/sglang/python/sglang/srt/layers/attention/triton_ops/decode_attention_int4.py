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
# ==============================================================================
"""
Memory-efficient decode attention over an INT4 KV cache.

Each KV row is packed as [head_dim // 2 bytes of 4-bit pairs | fp16 (scale, zp)
per quant group], as written by MHATokenToKVPoolINT4New.
"""

# Adapted from
# https://github.com/ModelTC/lightllm/blob/96353e868a840db4d103138caf15ed9dbea8c186/lightllm/models/deepseek2/triton_kernel/gqa_flash_decoding_stage1.py
# https://github.com/ModelTC/lightllm/blob/96353e868a840db4d103138caf15ed9dbea8c186/lightllm/models/deepseek2/triton_kernel/gqa_flash_decoding_stage2.py

import triton
import triton.language as tl

from sglang.srt.utils import is_hip

_is_hip = is_hip()

_MIN_BLOCK_KV = 32
DEFAULT_GROUP_SIZE = 32


@triton.jit
def tanh(x):
    # Tanh is just a scaled sigmoid
    return 2 * tl.sigmoid(2 * x) - 1


@triton.jit
def _fwd_grouped_kernel_stage1(
    Q,
    K_Buffer,
    K_Buffer_32,
    V_Buffer,
    V_Buffer_32,
    sm_scale,
    kv_indptr,
    kv_indices,
    Att_Out,
    Att_Lse,
    num_kv_splits,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    kv_group_num: tl.constexpr,
    q_head_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    logit_cap: tl.constexpr,
    xai_temperature_len: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    quant_group_size: tl.constexpr,
    NUM_GROUPS_K: tl.constexpr,
    NUM_GROUPS_V: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    cur_kv_head = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)
    split_kv_id = tl.program_id(2)

    if BLOCK_H < kv_group_num:
        VALID_BLOCK_H: tl.constexpr = BLOCK_H
    else:
        VALID_BLOCK_H: tl.constexpr = kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    mask_h = mask_h & (cur_head < q_head_num)

    offs_d_even = tl.arange(0, BLOCK_DMODEL // 2) * 2
    offs_d_odd = offs_d_even + 1
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d_even = offs_d_even < Lk
    mask_d_odd = offs_d_odd < Lk
    mask_dv = offs_dv < Lv

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    kv_splits = tl.load(num_kv_splits + cur_batch)

    if xai_temperature_len > 0:
        offs_qidx = cur_batch_seq_len - 1
        xai_temperature_scale = 1.0 / tl.log2(float(xai_temperature_len))
        _qtemp = tl.log2(offs_qidx.to(tl.float32)) * xai_temperature_scale
        xai_temperature_reg = tl.where(offs_qidx > xai_temperature_len, _qtemp, 1.0)

    offs_q_even = cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_d_even[None, :]
    offs_q_odd = cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_d_odd[None, :]

    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc_even = tl.zeros([BLOCK_H, BLOCK_DV // 2], dtype=tl.float32)
    acc_odd = tl.zeros([BLOCK_H, BLOCK_DV // 2], dtype=tl.float32)

    offs_pack_k = tl.arange(0, BLOCK_DMODEL // 2)
    offs_pack_v = tl.arange(0, BLOCK_DV // 2)

    if split_kv_end > split_kv_start:
        q_even = tl.load(Q + offs_q_even, mask=(mask_h[:, None]) & (mask_d_even[None, :]), other=0.0)
        q_odd = tl.load(Q + offs_q_odd, mask=(mask_h[:, None]) & (mask_d_odd[None, :]), other=0.0)

        for start_n in range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            kv_loc = tl.load(
                kv_indices + cur_batch_kv_start_idx + offs_n,
                mask=offs_n < split_kv_end,
                other=0,
            )

            offs_buf_k = (
                kv_loc[:, None] * stride_buf_kbs
                + cur_kv_head * stride_buf_kh
                + offs_pack_k[None, :]
            )
            # Shape: [N, BLOCK_DMODEL // 2]
            k_packed = tl.load(
                K_Buffer + offs_buf_k,
                mask=(offs_n[:, None] < split_kv_end),
                other=0.0,
            )
            offs_buf_k_scale_zp = (
                kv_loc[:, None]
                * stride_buf_kbs
                // 4  # // 4 because we load 32-bit elements from uint8 tensor
                + cur_kv_head * stride_buf_kh // 4
                + BLOCK_DMODEL // 2 // 4
                + tl.arange(0, NUM_GROUPS_K)[None, :]
            )
            # Load at 32-bit
            # Shape: [N, NUM_GROUPS_K]
            k_scale_zp = tl.load(
                K_Buffer_32 + offs_buf_k_scale_zp,
                mask=(offs_n[:, None] < split_kv_end),
                other=0,
            )

            # Unpacking
            k_low = (k_packed & 0xF).to(tl.float16)  # [N, BLOCK_DMODEL // 2]
            k_high = ((k_packed >> 4) & 0xF).to(tl.float16)  # [N, BLOCK_DMODEL // 2]
            k_scale = (
                (k_scale_zp & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            )  # [N, NUM_GROUPS_K]
            k_zp = (
                ((k_scale_zp >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            )  # [N, NUM_GROUPS_K]

            k_scale = tl.reshape(k_scale, [BLOCK_N, NUM_GROUPS_K, 1])
            k_scale_expanded = tl.reshape(
                tl.broadcast_to(
                    k_scale, [BLOCK_N, NUM_GROUPS_K, quant_group_size // 2]
                ),
                [BLOCK_N, BLOCK_DMODEL // 2],
            )
            k_zp = tl.reshape(k_zp, [BLOCK_N, NUM_GROUPS_K, 1])
            k_zp_expanded = tl.reshape(
                tl.broadcast_to(k_zp, [BLOCK_N, NUM_GROUPS_K, quant_group_size // 2]),
                [BLOCK_N, BLOCK_DMODEL // 2],
            )

            # Dequantisation
            k_low = k_low * k_scale_expanded + k_zp_expanded
            k_high = k_high * k_scale_expanded + k_zp_expanded

            qk = tl.dot(q_even, tl.trans(k_low).to(q_even.dtype)) + tl.dot(q_odd, tl.trans(k_high).to(q_odd.dtype))
            qk *= sm_scale

            if logit_cap > 0:
                qk = logit_cap * tanh(qk / logit_cap)

            if xai_temperature_len > 0:
                qk *= xai_temperature_reg[:, None]

            qk = tl.where(
                mask_h[:, None] & (offs_n[None, :] < split_kv_end), qk, float("-inf")
            )

            offs_buf_v = (
                kv_loc[:, None] * stride_buf_vbs
                + cur_kv_head * stride_buf_vh
                + offs_pack_v[None, :]
            )

            # Shape: [N, BLOCK_DV // 4]
            v_packed = tl.load(
                V_Buffer + offs_buf_v,
                mask=(offs_n[:, None] < split_kv_end),
                other=0.0,
            )
            offs_buf_v_scale_zp = (
                kv_loc[:, None] * stride_buf_vbs // 4
                + cur_kv_head * stride_buf_vh // 4
                + BLOCK_DV // 2 // 4
                + tl.arange(0, NUM_GROUPS_V)[None, :]
            )

            # Load at 32-bit
            # Shape: [N, NUM_GROUPS_V]
            v_scale_zp = tl.load(
                V_Buffer_32 + offs_buf_v_scale_zp,
                mask=(offs_n[:, None] < split_kv_end),
                other=0,
            )

            # Unpacking
            v_low = (v_packed & 0xF).to(tl.float16)  # [N, BLOCK_DV // 2]
            v_high = ((v_packed >> 4) & 0xF).to(tl.float16)  # [N, BLOCK_DV // 2]
            v_scale = (
                (v_scale_zp & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            )  # [N, NUM_GROUPS_V]
            v_zp = (
                ((v_scale_zp >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
            )  # [N, NUM_GROUPS_V]
            v_scale = tl.reshape(v_scale, [BLOCK_N, NUM_GROUPS_V, 1])
            v_scale_expanded = tl.reshape(
                tl.broadcast_to(
                    v_scale, [BLOCK_N, NUM_GROUPS_V, quant_group_size // 2]
                ),
                [BLOCK_N, BLOCK_DV // 2],
            )
            v_zp = tl.reshape(v_zp, [BLOCK_N, NUM_GROUPS_V, 1])
            v_zp_expanded = tl.reshape(
                tl.broadcast_to(v_zp, [BLOCK_N, NUM_GROUPS_V, quant_group_size // 2]),
                [BLOCK_N, BLOCK_DV // 2],
            )

            # Dequantisation
            v_low = v_low * v_scale_expanded + v_zp_expanded
            v_high = v_high * v_scale_expanded + v_zp_expanded

            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            acc_even *= re_scale[:, None]
            acc_odd *= re_scale[:, None]
            acc_even += tl.dot(p.to(v_low.dtype), v_low)
            acc_odd += tl.dot(p.to(v_high.dtype), v_high)

            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

        acc = tl.interleave(acc_even, acc_odd)

        offs_mid_o = (
            cur_batch * stride_mid_ob
            + cur_head[:, None] * stride_mid_oh
            + split_kv_id * stride_mid_os
            + offs_dv[None, :]
        )

        tl.store(
            Att_Out + offs_mid_o,
            acc / e_sum[:, None],
            mask=(mask_h[:, None]) & (mask_dv[None, :]),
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


def _decode_grouped_att_m_fwd(
    q,
    k_buffer,
    k_buffer_32,
    v_buffer,
    v_buffer_32,
    att_out,
    att_lse,
    kv_indptr,
    kv_indices,
    num_kv_splits,
    max_kv_splits,
    sm_scale,
    logit_cap,
    xai_temperature_len=-1,
    quant_group_size=DEFAULT_GROUP_SIZE,
):
    BLOCK = 32
    Lk = (quant_group_size * k_buffer.shape[-1]) // (4 + quant_group_size // 2)
    Lv = (quant_group_size * v_buffer.shape[-1]) // (4 + quant_group_size // 2)

    # Scale/zp offsets are computed from BLOCK_DMODEL, so head_dim must be a power of 2.
    assert Lk == triton.next_power_of_2(Lk) and Lv == triton.next_power_of_2(Lv), (
        f"INT4 decode requires power-of-2 head dims, got {Lk=}, {Lv=}"
    )
    BLOCK_DMODEL = Lk
    BLOCK_DV = Lv

    batch, head_num = q.shape[0], q.shape[1]
    kv_group_num = q.shape[1] // k_buffer.shape[1]

    BLOCK_H = 8
    MAX_KV_SPLITS = max_kv_splits
    grid = (
        batch,
        triton.cdiv(head_num, min(BLOCK_H, kv_group_num)),
        MAX_KV_SPLITS,
    )

    extra_kargs = {}
    num_stages = 2
    if _is_hip:
        # https://rocm.docs.amd.com/en/docs-6.2.0/how-to/llm-fine-tuning-optimization/optimizing-triton-kernel.html
        # https://github.com/triton-lang/triton/blob/main/third_party/amd/backend/compiler.py
        extra_kargs = {"waves_per_eu": 1, "matrix_instr_nonkdim": 16, "kpack": 2}
        num_stages = 1

    NUM_GROUPS_K = BLOCK_DMODEL // quant_group_size  # Number of groups per head_dim for keys
    NUM_GROUPS_V = BLOCK_DV // quant_group_size  # Number of groups per head_dim for values

    _fwd_grouped_kernel_stage1[grid](
        q,
        k_buffer,
        k_buffer_32,
        v_buffer,
        v_buffer_32,
        sm_scale,
        kv_indptr,
        kv_indices,
        att_out,
        att_lse,
        num_kv_splits,
        q.stride(0),
        q.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        v_buffer.stride(0),
        v_buffer.stride(1),
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        kv_group_num=kv_group_num,
        q_head_num=head_num,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DV=BLOCK_DV,
        BLOCK_N=BLOCK,
        BLOCK_H=BLOCK_H,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        logit_cap=logit_cap,
        xai_temperature_len=xai_temperature_len,
        num_warps=4,
        num_stages=num_stages,
        Lk=Lk,
        Lv=Lv,
        quant_group_size=quant_group_size,
        NUM_GROUPS_K=NUM_GROUPS_K,
        NUM_GROUPS_V=NUM_GROUPS_V,
        **extra_kargs,
    )


@triton.jit
def _fwd_kernel_stage2(
    Mid_O,
    Mid_O_1,
    O,
    kv_indptr,
    num_kv_splits,
    sink_ptr,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_obs,
    stride_oh,
    MAX_KV_SPLITS: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    Lv: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)

    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - tl.load(
        kv_indptr + cur_batch
    )
    kv_splits = tl.load(num_kv_splits + cur_batch)

    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv

    e_sum = 0.0
    e_max = -float("inf")
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    offs_v = cur_batch * stride_mid_ob + cur_head * stride_mid_oh + offs_d
    offs_logic = (cur_batch * stride_mid_ob + cur_head * stride_mid_oh) // Lv
    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )

    for split_kv_id in range(0, MAX_KV_SPLITS):
        split_kv_start = kv_len_per_split * split_kv_id
        split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

        if split_kv_end > split_kv_start:
            tv = tl.load(
                Mid_O + offs_v + split_kv_id * stride_mid_os, mask=mask_d, other=0.0
            )
            tlogic = tl.load(Mid_O_1 + offs_logic + split_kv_id * stride_mid_os // Lv)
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


def _decode_softmax_reducev_fwd(
    logits,
    lse,
    q,
    o,
    v_buffer,
    kv_indptr,
    num_kv_splits,
    max_kv_splits,
    sinks=None,
    quant_group_size=DEFAULT_GROUP_SIZE,
):
    batch, head_num = q.shape[0], q.shape[1]
    Lv = (quant_group_size * v_buffer.shape[-1]) // (4 + quant_group_size // 2)
    BLOCK_DV = triton.next_power_of_2(Lv)

    MAX_KV_SPLITS = max_kv_splits
    HAS_SINK = sinks is not None

    extra_kargs = {}
    if _is_hip:
        # https://rocm.docs.amd.com/en/docs-6.2.0/how-to/llm-fine-tuning-optimization/optimizing-triton-kernel.html
        # https://github.com/triton-lang/triton/blob/main/third_party/amd/backend/compiler.py
        extra_kargs = {"waves_per_eu": 4, "matrix_instr_nonkdim": 16, "kpack": 2}

    grid = (batch, head_num)
    _fwd_kernel_stage2[grid](
        logits,
        lse,
        o,
        kv_indptr,
        num_kv_splits,
        sinks,
        logits.stride(0),
        logits.stride(1),
        logits.stride(2),
        o.stride(0),
        o.stride(1),
        MAX_KV_SPLITS=MAX_KV_SPLITS,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        BLOCK_DV=BLOCK_DV,
        Lv=Lv,
        HAS_SINK=HAS_SINK,
        num_warps=4,
        num_stages=2,
        **extra_kargs,
    )


def decode_attention_fwd_grouped(
    q,
    k_buffer,
    k_buffer_32,
    v_buffer,
    v_buffer_32,
    o,
    kv_indptr,
    kv_indices,
    attn_logits,
    attn_lse,
    num_kv_splits,
    max_kv_splits,
    sm_scale,
    logit_cap=0.0,
    sinks=None,
    xai_temperature_len=-1,
    quant_group_size=DEFAULT_GROUP_SIZE,
):
    _decode_grouped_att_m_fwd(
        q,
        k_buffer,
        k_buffer_32,
        v_buffer,
        v_buffer_32,
        attn_logits,
        attn_lse,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        logit_cap,
        xai_temperature_len,
        quant_group_size,
    )
    _decode_softmax_reducev_fwd(
        attn_logits,
        attn_lse,
        q,
        o,
        v_buffer,
        kv_indptr,
        num_kv_splits,
        max_kv_splits,
        sinks,
        quant_group_size=quant_group_size,
    )


def decode_attention_fwd_int4(
    q,
    k_buffer,
    k_buffer_32,
    v_buffer,
    v_buffer_32,
    o,
    kv_indptr,
    kv_indices,
    attn_logits,
    attn_lse,
    num_kv_splits,
    max_kv_splits,
    sm_scale,
    logit_cap=0.0,
    sinks=None,
    xai_temperature_len=-1,
    quant_group_size=DEFAULT_GROUP_SIZE,
):
    assert max_kv_splits == attn_logits.shape[2]
    assert q.shape[0] <= kv_indptr.shape[0] - 1
    assert q.shape[0] <= attn_logits.shape[0]

    # The grouped kernel also covers MHA (kv_group_num == 1).
    decode_attention_fwd_grouped(
        q,
        k_buffer,
        k_buffer_32,
        v_buffer,
        v_buffer_32,
        o,
        kv_indptr,
        kv_indices,
        attn_logits,
        attn_lse,
        num_kv_splits,
        max_kv_splits,
        sm_scale,
        logit_cap=logit_cap,
        sinks=sinks,
        xai_temperature_len=xai_temperature_len,
        quant_group_size=quant_group_size,
    )
