"""MXFP8 (W8A8, e4m3 values with one e8m0 scale per 32 elements) GEMM for nn.Linear,
on lightx2v_kernel's sm120 CUTLASS kernels."""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
from lightx2v_kernel.gemm import cutlass_scaled_mxfp8_mm, scaled_mxfp8_quant

ModuleFilter = Callable[[str, nn.Module], bool]


@torch.library.custom_op("wan_mxfp8::gemm", mutates_args=())
def _mxfp8_gemm(x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor,
                alpha: torch.Tensor, zero_safe: bool, bias: Optional[torch.Tensor]) -> torch.Tensor:
    """bf16 in, bf16 out. The e8m0 scales stay inside this op: Inductor cannot
    compile a node that reads torch.float8_e8m0fnu, and skips decomposing the
    functionalized mutable kernel, which then fails the post-grad pass."""
    q_x, s_x = scaled_mxfp8_quant(x)
    if zero_safe:
        # 0x7f / 0xff are e4m3 NaN, never a quantised finite value
        q_x.masked_fill_((q_x & 0x7F) == 0x7F, 0)
    return cutlass_scaled_mxfp8_mm(
        q_x, weight, s_x, weight_scale.view(torch.float8_e8m0fnu), alpha=alpha, bias=bias)


@_mxfp8_gemm.register_fake
def _(x, weight, weight_scale, alpha, zero_safe, bias):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)


class MXFP8Linear(nn.Module):
    def __init__(self, linear: nn.Linear, zero_safe: bool = False):
        """``zero_safe``: scaled_mxfp8_quant turns a 32-element block of zeros into
        NaN (its scale becomes 2^-127, which the ftz reciprocal flushes to 1/0).
        Set it for inputs that can hold such blocks, e.g. zero-padded tokens; the
        extra pass over the quantised input costs up to ~20% of a large GEMM."""
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.zero_safe = zero_safe
        self.bias = (nn.Parameter(linear.bias.detach().to(torch.bfloat16), requires_grad=False)
                     if linear.bias is not None else None)
        # quantised on first forward: the kernel is CUDA-only and the model may be wrapped on CPU.
        # weight_scale is kept as the kernel's int32 storage; the e8m0 view is made
        # inside _mxfp8_gemm so torch.compile never sees that dtype.
        self._weight_bf16 = linear.weight.detach().to(device="cpu", dtype=torch.bfloat16)
        self.register_buffer("weight", None, persistent=False)
        self.register_buffer("weight_scale", None, persistent=False)
        # self.register_buffer("alpha", torch.ones((), dtype=torch.float32), persistent=False)
        self.register_buffer(
            "alpha",
            torch.ones((), device=linear.weight.device, dtype=torch.float32),
            persistent=False,
        )

    def _quantize_weight(self, device):
        weight, scale = scaled_mxfp8_quant(self._weight_bf16.to(device).contiguous())
        self.weight = weight
        self.weight_scale = scale.view(torch.int32)
        self._weight_bf16 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight is None:
            self._quantize_weight(x.device)
        lead = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        y = _mxfp8_gemm(x_2d, self.weight, self.weight_scale, self.alpha, self.zero_safe, self.bias)
        return y.view(*lead, self.out_features).to(x.dtype)


def enable_mxfp8_gemm(model: nn.Module, module_filter: Optional[ModuleFilter] = None,
                      zero_safe: Optional[ModuleFilter] = None) -> nn.Module:
    """Replace every nn.Linear accepted by ``module_filter(name, module)`` with
    MXFP8Linear, zero_safe where ``zero_safe(name, module)``. Linears the kernel
    cannot run (out_features % 128, in_features % 32) stay bf16."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if (isinstance(child, nn.Linear) and child.out_features % 128 == 0
                    and child.in_features % 32 == 0
                    and (module_filter is None or module_filter(full, child))):
                safe = zero_safe is not None and zero_safe(full, child)
                setattr(module, child_name, MXFP8Linear(child, zero_safe=safe))
    return model
