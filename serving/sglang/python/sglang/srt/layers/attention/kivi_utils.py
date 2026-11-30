from __future__ import annotations

from typing import TYPE_CHECKING, Union

import torch

from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.server_args import ServerArgs


def quantize_per_token_group_minmax(
    x: torch.Tensor,
    n_bits: Union[int, torch.Tensor] = 4,
    group_size: int = 32,
) -> torch.Tensor:
    """Asymmetric per-token group-wise quantization (Min-Max).

    Args:
        x: Input tensor of shape (num_tokens, ...). All dimensions after the first
        are flattened and quantized in groups.
        n_bits: Number of bits for quantization (int or per-token tensor)
        group_size: Size of each quantization group.

    Returns:
        Dequantized tensor of the same shape as input.
    """
    original_shape = x.shape
    num_tokens = x.shape[0]

    x_flat = x.view(num_tokens, -1)
    total_elements = x_flat.shape[1]

    num_groups = (total_elements + group_size - 1) // group_size
    padded_elements = num_groups * group_size

    if padded_elements != total_elements:
        padding = padded_elements - total_elements
        x_flat = torch.nn.functional.pad(x_flat, (0, padding), value=0)

    x_grouped = x_flat.view(num_tokens, num_groups, group_size)

    max_val = x_grouped.max(dim=-1, keepdim=True)[0]
    min_val = x_grouped.min(dim=-1, keepdim=True)[0]

    if isinstance(n_bits, torch.Tensor):
        q_range = (2 ** n_bits - 1).view(-1, 1, 1)
    elif isinstance(n_bits, int):
        q_range = 2 ** n_bits - 1
    else:
        raise ValueError("n_bits must be int or torch.Tensor")

    scale = (max_val - min_val) / q_range
    scale = scale.clamp(min=1e-5)

    x_quant = torch.round((x_grouped - min_val) / scale)
    if isinstance(q_range, torch.Tensor):
        x_quant = x_quant.clamp(min=torch.zeros_like(x_quant), max=q_range)
    else:
        x_quant = x_quant.clamp(min=0, max=q_range)
    x_dequant = x_quant * scale + min_val

    x_dequant = x_dequant.view(num_tokens, padded_elements)
    if padded_elements != total_elements:
        x_dequant = x_dequant[:, :total_elements]

    x_dequant = x_dequant.view(original_shape)

    return x_dequant


def quantize_per_channel_group_minmax(
    x: torch.Tensor,
    n_bits: int = 2,
    group_size: int = 32,
) -> torch.Tensor:
    """Asymmetric per-channel group-wise quantization (Min-Max).

    Args:
        x: Input tensor of shape (num_chunks, num_tokens, head_size, head_dim).
        n_bits: Number of bits for quantization (int).
        group_size: Size of each quantization group along the token dimension.

    Returns:
        Dequantized tensor of the same shape as input.
    """
    original_shape = x.shape
    num_chunks, num_tokens, head_size, head_dim = original_shape

    x_perm = x.permute(0, 2, 3, 1).contiguous()

    num_groups = (num_tokens + group_size - 1) // group_size
    padded_tokens = num_groups * group_size

    if padded_tokens != num_tokens:
        padding = padded_tokens - num_tokens
        x_perm = torch.nn.functional.pad(x_perm, (0, padding), value=0)

    x_grouped = x_perm.view(num_chunks, head_size, head_dim, num_groups, group_size)

    max_val = x_grouped.max(dim=-1, keepdim=True)[0]
    min_val = x_grouped.min(dim=-1, keepdim=True)[0]

    q_range = 2 ** n_bits - 1
    scale = (max_val - min_val) / q_range
    scale = scale.clamp(min=1e-5)

    x_quant = torch.round((x_grouped - min_val) / scale)
    x_quant = x_quant.clamp(min=0, max=q_range)
    x_dequant = x_quant * scale + min_val

    x_dequant = x_dequant.view(num_chunks, head_size, head_dim, padded_tokens)
    if padded_tokens != num_tokens:
        x_dequant = x_dequant[:, :, :, :num_tokens]

    x_dequant = x_dequant.permute(0, 3, 1, 2).contiguous()

    return x_dequant


def apply_kivi_to_pool(
    forward_batch: "ForwardBatch",
    layer: "RadixAttention",
    server_args: "ServerArgs",
) -> None:
    """Post-attention hook: fake-quantize tokens marked for KIVI in the KV pool.

    Reads the K/V slices indicated by ``forward_batch.kivi_quant_{key,val}_indices``
    out of the pool, runs asymmetric min-max quant+dequant at the configured
    bitwidth, and writes the result back. The current step's attention math has
    already executed against the un-quantized values; the quantized versions
    surface on future steps that read them.
    """
    if not server_args.enable_kivi_quantization:
        return

    # ForwardBatch doesn't carry the pool; use the forward-context accessor.
    pool = get_token_to_kv_pool()

    if forward_batch.kivi_quant_key_indices is not None:
        k_buffer = pool.get_key_buffer(layer.layer_id)
        k_q = quantize_per_channel_group_minmax(
            k_buffer[forward_batch.kivi_quant_key_indices],
            n_bits=server_args.kivi_keys_n_bits,
            group_size=32,
        )
        pool.set_k_buffer(
            layer, forward_batch.kivi_quant_key_indices, k_q
        )

    if forward_batch.kivi_quant_val_indices is not None:
        v_buffer = pool.get_value_buffer(layer.layer_id)
        v_q = quantize_per_token_group_minmax(
            v_buffer[forward_batch.kivi_quant_val_indices],
            n_bits=server_args.kivi_values_n_bits,
            group_size=32,
        )
        pool.set_v_buffer(
            layer, forward_batch.kivi_quant_val_indices, v_q
        )
