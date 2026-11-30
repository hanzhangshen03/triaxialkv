import torch

# INT2 quantization constants
INT2_QMIN = 0       # Unsigned INT2 minimum
INT2_QMAX = 3       # Unsigned INT2 maximum (2^2 - 1)
DEFAULT_GROUP_SIZE = 32  # Number of elements per quantization group

class KVINT2QuantizeUtil:
    """Utility class for INT2 quantization and dequantization operations.

    Uses asymmetric min-max quantization with group-wise scaling.
    Packs 4 INT2 values into one uint8 byte (vs 2 INT4 values per byte).
    """

    @staticmethod
    @torch.compile
    def batched_quantize(
        tensor: torch.Tensor,
        group_size: int = DEFAULT_GROUP_SIZE,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize tensor to unsigned INT2 using asymmetric min-max quantization.

        Args:
            tensor: Input tensor of shape [B, M, N]
            group_size: Size of each quantization group (default 32)

        Returns:
            quant_tensor: Quantized tensor of shape [B, M, N/4] (packed uint8)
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
        q_range = INT2_QMAX - INT2_QMIN  # 3 for 2-bit
        scale = (max_val - min_val) / q_range
        scale = scale.clamp(min=1e-5)  # Avoid division by zero

        # zero_point is min_val (we shift so that min maps to 0)
        zero_point = min_val

        # Quantize: q = round((x - zero_point) / scale)
        quantized = torch.round((reshaped - zero_point) / scale)
        quantized = quantized.clamp(INT2_QMIN, INT2_QMAX).to(torch.uint8)

        # Reshape back to [B, M, N]
        int2_vals = quantized.view(b, m, n)

        # Pack 4 INT2 values into one uint8:
        # bits [0:1] = val0, bits [2:3] = val1, bits [4:5] = val2, bits [6:7] = val3
        packed = (
            int2_vals[..., 0::4]
            | (int2_vals[..., 1::4] << 2)
            | (int2_vals[..., 2::4] << 4)
            | (int2_vals[..., 3::4] << 6)
        )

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
        Dequantize INT2 tensor back to floating point.

        Args:
            quant_tensor: Quantized tensor of shape [B, M, N/4] (packed uint8)
            scale_zp: Packed metadata of shape [B, M, N/group_size] (int32)
            group_size: Size of each quantization group (default 32)
            dtype: Target dtype for output

        Returns:
            Dequantized tensor of shape [B, M, N]
        """
        b, m, n_quarter = quant_tensor.shape
        n = n_quarter * 4

        # Unpack 4 INT2 values from each uint8
        int2_vals = torch.empty(b, m, n, dtype=torch.uint8, device=quant_tensor.device)
        int2_vals[..., 0::4] = quant_tensor & 0x03              # bits [0:1]
        int2_vals[..., 1::4] = (quant_tensor >> 2) & 0x03       # bits [2:3]
        int2_vals[..., 2::4] = (quant_tensor >> 4) & 0x03       # bits [4:5]
        int2_vals[..., 3::4] = (quant_tensor >> 6) & 0x03       # bits [6:7]

        # Reshape to [B, M, num_groups, group_size]
        num_groups = n // group_size
        reshaped = int2_vals.view(b, m, num_groups, group_size).float()

        # Unpack scale/zp from int32 and expand to [B, M, num_groups, 1]
        scale_u16 = (scale_zp & 0xFFFF).to(torch.uint16)
        zp_u16 = ((scale_zp >> 16) & 0xFFFF).to(torch.uint16)
        scale = scale_u16.view(torch.float16).unsqueeze(-1).float()
        zero_point = zp_u16.view(torch.float16).unsqueeze(-1).float()

        # Dequantize: x = q * scale + zero_point
        dequantized = reshaped * scale + zero_point

        return dequantized.view(b, m, n).to(dtype)

    # ── Per-channel quantization (KIVI-style for keys) ──────────────────

    @staticmethod
    @torch.compile
    def per_channel_quantize_grouped(
        keys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized per-channel INT2 quantization for multiple token groups.

        Args:
            keys: FP16/FP32 tensor of shape [B, G, heads, dim] where B is the
                  number of groups and G is the group size (typically 32).

        Returns:
            packed: [B, G, heads, dim//4] uint8
            scale_zp: [B, heads, dim] int32, **coset-major** — flat position
                ``c * (dim//4) + i`` holds (scale, zp) for original channel
                ``4*i + c``. Matches the layout written by the Triton scatter
                in ``triton_ops/quantize_mixed_bw.py``.
        """
        b, g, heads, dim = keys.shape

        # [B, heads, dim, G]
        x = keys.permute(0, 2, 3, 1).contiguous().float()

        max_val = x.max(dim=-1, keepdim=True).values
        min_val = x.min(dim=-1, keepdim=True).values

        q_range = INT2_QMAX - INT2_QMIN  # 3
        scale = (max_val - min_val) / q_range
        scale = scale.clamp(min=1e-5)
        zp = min_val

        quantized = torch.round((x - zp) / scale)
        quantized = quantized.clamp(INT2_QMIN, INT2_QMAX).to(torch.uint8)

        # [B, G, heads, dim]
        int2_vals = quantized.permute(0, 3, 1, 2).contiguous()
        packed = (
            int2_vals[..., 0::4]
            | (int2_vals[..., 1::4] << 2)
            | (int2_vals[..., 2::4] << 4)
            | (int2_vals[..., 3::4] << 6)
        )

        scale_out = scale.squeeze(-1).to(torch.float16)  # [B, heads, dim] channel-major
        zp_out = zp.squeeze(-1).to(torch.float16)        # [B, heads, dim] channel-major

        # Permute to coset-major: channel `4*i + c` → flat position `c*QDK + i`.
        # reshape [B,H,4*QDK]→[B,H,QDK,4] (channel-major c=4*i+j → [i,j]) then
        # transpose(2,3)→[B,H,4,QDK] ([j,i]) and flatten gives flat j*QDK+i.
        QDK = dim // 4
        scale_out = (
            scale_out.reshape(b, heads, QDK, 4)
            .transpose(2, 3)
            .reshape(b, heads, dim)
            .contiguous()
        )
        zp_out = (
            zp_out.reshape(b, heads, QDK, 4)
            .transpose(2, 3)
            .reshape(b, heads, dim)
            .contiguous()
        )
        scale_u16 = scale_out.view(torch.uint16).to(torch.int32)
        zp_u16 = zp_out.view(torch.uint16).to(torch.int32)
        scale_zp = (scale_u16 | (zp_u16 << 16)).contiguous()

        return packed, scale_zp
