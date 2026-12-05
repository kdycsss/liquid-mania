"""Self-contained PyTorch >= 2.2.0 building blocks for Liquid-Mania v4.

Provides ``RMSNorm`` (with guaranteed ``fp32``-variance fallback under ``fp16`` and on
PyTorch 2.2.x/2.3.x where ``F.rms_norm`` is absent) and ``SwiGLU`` (``bias=False``),
with zero transitive ``ncps`` or legacy ``liquid_mania`` imports.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

_HAS_F_RMS_NORM: bool = hasattr(F, "rms_norm")


def rms_norm_fallback(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Pure-PyTorch RMSNorm with fp32 variance accumulation (fp16-safe & PyTorch >= 2.2)."""
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_acc = x.to(dtype=acc_dtype)
    inv_rms = torch.rsqrt(x_acc.pow(2).mean(dim=-1, keepdim=True) + eps)
    # Quantize weight to x.dtype (matching F.rms_norm input contract) while avoiding double-rounding
    # in fp16/bf16 by applying the scale in acc_dtype before casting output strictly to x.dtype.
    w_cast = weight.to(dtype=x.dtype)
    return (x_acc * inv_rms * w_cast.to(dtype=acc_dtype)).to(dtype=x.dtype)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with fp16/PyTorch-2.2 safe fp32 variance."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        force_fallback: bool = False,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.dim = int(dim)
        self.eps = float(eps)
        self.force_fallback = bool(force_fallback)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: Tensor) -> Tensor:
        if _HAS_F_RMS_NORM and not self.force_fallback and x.dtype != torch.float16:
            return F.rms_norm(x, (self.dim,), self.weight.to(dtype=x.dtype), self.eps)
        return rms_norm_fallback(x, self.weight, self.eps)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}, force_fallback={self.force_fallback}"


class SwiGLU(nn.Module):
    """Gated feed-forward network: ``w_down(silu(w_gate(x)) * w_up(x))``."""

    def __init__(
        self,
        d_model: int = 384,
        d_ff: int = 1024,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_ff <= 0:
            raise ValueError(f"d_model and d_ff must be positive, got ({d_model}, {d_ff})")
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.bias = bool(bias)
        self.w_gate = nn.Linear(self.d_model, self.d_ff, bias=self.bias)
        self.w_up = nn.Linear(self.d_model, self.d_ff, bias=self.bias)
        self.w_down = nn.Linear(self.d_ff, self.d_model, bias=self.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
