# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Stateless guarded E8M0 scale helpers and pure-PyTorch reference routines."""

import math

import torch

__all__ = [
    "MXFP4_GROUP_SIZE",
    "compute_e8m0_scale_reference",
    "mxfp4_quant_dequant_reference",
    "validate_e8m0_guard_band",
]

MXFP4_GROUP_SIZE = 32
_FP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def validate_e8m0_guard_band(e8m0_guard_band: float) -> float:
    """Validate and normalize ``e8m0_guard_band`` in ``[0.0, 1.0)``.

    Args:
        e8m0_guard_band: Relative boundary clip tolerance ``eta`` applied before
            upward power-of-two E8M0 scale rounding:
            ``scale = 2 ** ceil(log2(amax / (Q_max * (1 + eta))))`` with values
            clamped to ``[-Q_max, Q_max]``. ``0.0`` preserves exact standard
            upward E8M0 rounding.

    Returns:
        Normalized ``float`` guard band.

    Raises:
        TypeError: If ``e8m0_guard_band`` is a boolean or non-real value.
        ValueError: If ``e8m0_guard_band`` is non-finite, negative, or ``>= 1.0``.
    """
    if isinstance(e8m0_guard_band, bool) or not isinstance(e8m0_guard_band, int | float):
        raise TypeError(f"e8m0_guard_band must be a float in [0.0, 1.0), got {type(e8m0_guard_band).__name__}")
    guard = float(e8m0_guard_band)
    if not math.isfinite(guard) or guard < 0.0 or guard >= 1.0:
        raise ValueError(f"e8m0_guard_band must be finite and in [0.0, 1.0), got {e8m0_guard_band!r}")
    return guard


def _round_up_to_power_of_two_fp32(raw_scale: torch.Tensor) -> torch.Tensor:
    """Round positive normal FP32 values upward to the nearest power of two via IEEE-754 bits."""
    bits = raw_scale.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & ((1 << 23) - 1)
    ceil_biased_exp = exponent + (mantissa != 0).to(torch.int32)
    return (ceil_biased_exp << 23).view(torch.float32)


def compute_e8m0_scale_reference(
    amax: torch.Tensor,
    max_val: float,
    *,
    min_amax: float,
    e8m0_guard_band: float = 0.0,
) -> torch.Tensor:
    """Compute upward power-of-two E8M0 scales in FP32 matching the TileLang kernels bitwise.

    Args:
        amax: Non-negative FP32 block/group maxima.
        max_val: Format maximum representable magnitude (``6.0`` for MXFP4, ``448.0`` for MXFP8).
        min_amax: Minimum ``amax`` floor before unguarded division (``6 * 2^-126`` for MXFP4, ``1e-4`` for MXFP8).
        e8m0_guard_band: Relative boundary guard band in ``[0.0, 1.0)``.

    Returns:
        FP32 tensor of power-of-two scales with the same shape as ``amax``.
    """
    guard = validate_e8m0_guard_band(e8m0_guard_band)
    amax_f32 = amax.float()
    if guard == 0.0:
        raw_scale = amax_f32.clamp_min(min_amax) * (1.0 / max_val)
    else:
        min_raw_scale = min_amax * (1.0 / max_val)
        raw_scale = (amax_f32 * (1.0 / (max_val * (1.0 + guard)))).clamp_min(min_raw_scale)
    return _round_up_to_power_of_two_fp32(raw_scale)


def _encode_e2m1_rne(values: torch.Tensor) -> torch.Tensor:
    """Encode clamped FP32 values in ``[-6, 6]`` to 4-bit E2M1 codes using round-to-nearest-even."""
    levels = torch.tensor(_FP4_LEVELS, dtype=torch.float32, device=values.device)
    magnitudes = values.abs().unsqueeze(-1)
    distances = (magnitudes - levels).abs()
    minimum = distances.amin(dim=-1, keepdim=True)
    candidates = distances == minimum
    even_codes = (torch.arange(8, device=values.device) % 2 == 0).view(*((1,) * values.ndim), 8)
    codes = torch.where(candidates & even_codes, 1, 0).argmax(dim=-1)
    no_even_tie = ~(candidates & even_codes).any(dim=-1)
    codes = torch.where(no_even_tie, distances.argmin(dim=-1), codes).to(torch.uint8)
    return codes | (torch.signbit(values).to(torch.uint8) << 3)


def mxfp4_quant_dequant_reference(
    x: torch.Tensor,
    *,
    e8m0_guard_band: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch ``1x32`` MXFP4 reference returning ``(packed_u8, e8m0_scales, dequantized)``."""
    guard = validate_e8m0_guard_band(e8m0_guard_band)
    if x.ndim < 1 or x.shape[-1] == 0 or x.shape[-1] % MXFP4_GROUP_SIZE:
        raise ValueError(
            f"the last dimension must be a nonzero multiple of {MXFP4_GROUP_SIZE}, got shape {tuple(x.shape)}"
        )
    cols = x.shape[-1]
    blocks = x.float().reshape(-1, cols // MXFP4_GROUP_SIZE, MXFP4_GROUP_SIZE)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scales = compute_e8m0_scale_reference(
        amax,
        6.0,
        min_amax=6.0 * (2.0**-126),
        e8m0_guard_band=guard,
    )
    codes = _encode_e2m1_rne((blocks / scales).clamp(-6.0, 6.0))
    levels = torch.tensor(_FP4_LEVELS, dtype=torch.float32, device=x.device)
    logical = levels[(codes & 0x7).long()]
    logical = torch.where((codes & 0x8) != 0, -logical, logical)
    dequantized = (logical * scales).reshape_as(x).to(x.dtype)

    flat_codes = codes.reshape(*x.shape[:-1], cols)
    packed_u8 = (flat_codes[..., 0::2] | (flat_codes[..., 1::2] << 4)).contiguous()
    scale_shape = (*x.shape[:-1], cols // MXFP4_GROUP_SIZE)
    e8m0_scales = scales.squeeze(-1).reshape(scale_shape).to(torch.float8_e8m0fnu)
    return packed_u8, e8m0_scales, dequantized
