"""Vendored SLA AR kernels. Copied into this repo; no external path."""

from .sla_kernel_ar import _attention_ar
from .sla_util_blhd import get_block_map_blhd, mean_pool

__all__ = ["_attention_ar", "get_block_map_blhd", "mean_pool"]
