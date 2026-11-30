import torch

# INT4 quantization constants
INT4_QMIN = 0       # Unsigned INT4 minimum
INT4_QMAX = 15      # Unsigned INT4 maximum (2^4 - 1)
DEFAULT_GROUP_SIZE = 32  # Number of elements per quantization group

class KVINT4QuantizeUtil:
    """Utility class for INT4 quantization and dequantization operations.

    Uses asymmetric min-max quantization with group-wise scaling.
    """

    @staticmethod
    @torch.compile
    def batched_quantize(
        tensor: torch.Tensor,
        group_size: int = DEFAULT_GROUP_SIZE,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize tensor to unsigned INT4 using asymmetric min-max quantization.
        
        Args:
            tensor: Input tensor of shape [B, M, N]
            group_size: Size of each quantization group (default 32)

        Returns:
            quant_tensor: Quantized tensor of shape [B, M, N/2] (packed uint8)
            scale_zp: Packed metadata of shape [B, M, num_groups] (int32)
        """
        b, m, n = tensor.shape
        num_groups = n // group_size
        
        # Reshape to [B, M, num_groups, group_size] for group-wise quantization
        reshaped = tensor.view(b, m, num_groups, group_size)

        # Compute min/max per group: shape [B, M, num_groups, 1]
        max_val = reshaped.max(dim=-1, keepdim=True).values
        min_val = reshaped.min(dim=-1, keepdim=True).values

        # Compute scale and zero-point for asymmetric quantization
        # scale = (max - min) / (2^n_bits - 1)
        q_range = INT4_QMAX - INT4_QMIN  # 15 for 4-bit
        scale = (max_val - min_val) / q_range
        scale = scale.clamp(min=1e-5)  # Avoid division by zero
        
        # zero_point is min_val (we shift so that min maps to 0)
        zero_point = min_val

        # Quantize: q = round((x - zero_point) / scale)
        quantized = torch.round((reshaped - zero_point) / scale)
        quantized = quantized.clamp(INT4_QMIN, INT4_QMAX).to(torch.uint8)

        # Reshape back to [B, M, N]
        int4_vals = quantized.view(b, m, n)

        # Pack two INT4 values into one uint8: low nibble + high nibble
        packed = (int4_vals[..., 1::2] << 4) | int4_vals[..., 0::2]

        # Squeeze and pack metadata to int32: low16=scale(fp16), high16=zp(fp16)
        scale_factors = scale.squeeze(-1).to(torch.float16)
        zero_points = zero_point.squeeze(-1).to(torch.float16)
        scale_u16 = scale_factors.view(torch.uint16).to(torch.int32)
        zp_u16 = zero_points.view(torch.uint16).to(torch.int32)
        scale_zp = (scale_u16 | (zp_u16 << 16)).contiguous()

        return packed, scale_zp

    @staticmethod
    @torch.compile
    def batched_dequantize(
        quant_tensor: torch.Tensor,
        scale_zp: torch.Tensor,
        group_size: int = DEFAULT_GROUP_SIZE,
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """
        Dequantize INT4 tensor back to floating point.
        
        Args:
            quant_tensor: Quantized tensor of shape [B, M, N/2] (packed uint8)
            scale_zp: Packed metadata of shape [B, M, N/group_size] (int32)
            group_size: Size of each quantization group (default 32)
            dtype: Target dtype for output

        Returns:
            Dequantized tensor of shape [B, M, N]
        """
        b, m, n_half = quant_tensor.shape
        n = n_half * 2

        # Unpack two INT4 values from each uint8
        int4_vals = torch.empty(b, m, n, dtype=torch.uint8, device=quant_tensor.device)
        int4_vals[..., 0::2] = quant_tensor & 0x0F        # Low nibble
        int4_vals[..., 1::2] = (quant_tensor >> 4) & 0x0F  # High nibble

        # Reshape to [B, M, num_groups, group_size]
        num_groups = n // group_size
        reshaped = int4_vals.view(b, m, num_groups, group_size).float()

        # Unpack scale/zp from int32 and expand to [B, M, num_groups, 1]
        scale_u16 = (scale_zp & 0xFFFF).to(torch.uint16)
        zp_u16 = ((scale_zp >> 16) & 0xFFFF).to(torch.uint16)
        scale = scale_u16.view(torch.float16).unsqueeze(-1).float()
        zero_point = zp_u16.view(torch.float16).unsqueeze(-1).float()

        # Dequantize: x = q * scale + zero_point
        dequantized = reshaped * scale + zero_point

        return dequantized.view(b, m, n).to(dtype)


    @staticmethod
    @torch.compile
    def batched_quantize_fp16_packed(
        tensor: torch.Tensor,
        group_size: int = DEFAULT_GROUP_SIZE,
    ) -> torch.Tensor:
        b, m, n = tensor.shape
        num_groups = n // group_size
        packed_per_group = group_size // 2  # 16 uint8 per group

        # Reshape to [B, M, num_groups, group_size]
        reshaped = tensor.view(b, m, num_groups, group_size)

        # Min-max per group: [B, M, num_groups, 1]
        max_val = reshaped.max(dim=-1, keepdim=True).values
        min_val = reshaped.min(dim=-1, keepdim=True).values

        # Scale and zero point
        q_range = INT4_QMAX - INT4_QMIN  # 15
        scale = (max_val - min_val) / q_range
        scale = scale.clamp(min=1e-5)
        zero_point = min_val

        # Quantize: [B, M, num_groups, group_size] uint8
        quantized = torch.round((reshaped - zero_point) / scale)
        quantized = quantized.clamp(INT4_QMIN, INT4_QMAX).to(torch.int32)

        # Pack 2 INT4 values into one uint8
        # Reshape group_size=32 into groups of 2: [B, M, num_groups, 16, 2]
        pairs = quantized.view(b, m, num_groups, packed_per_group, 2)
        packed_uint8 = (
            pairs[..., 0]
            | (pairs[..., 1] << 4)
        ).to(torch.uint8)  # [B, M, num_groups, 16]

        # Flatten groups: [B, M, num_groups * 16] = [B, M, 64]
        packed_flat = packed_uint8.reshape(b, m, num_groups * packed_per_group)

        # Scale and zero point: [B, M, num_groups]
        scale_fp16 = scale.squeeze(-1).to(torch.float16)
        zp_fp16 = zero_point.squeeze(-1).to(torch.float16)

        # Interleave scale and zero point
        scale_zp = torch.stack([scale_fp16, zp_fp16], dim=-1).reshape(*scale_fp16.shape[:-1], -1).view(torch.uint8)

        # Concatenate: [packed_data(64), scale_zp(16)] = 80 uint8
        combined = torch.cat([packed_flat, scale_zp], dim=-1)

        return combined
