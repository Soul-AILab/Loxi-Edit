"""SLA keep-ref reserve self-attention for KV-cache inference.

Kernels live in ``wan/modules/sla`` (copied into this repo). Q and K lengths
may differ, so the AR BLHD kernel is used.
"""

from __future__ import annotations

from typing import Optional

import torch

_sla_imported = False
_attention_ar = None
mean_pool_blhd = None

SLA_ENABLED = False
SLA_TOPK_RATIO = 0.15
SLA_BLK = 128


def _cuda_arch() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    major, minor = torch.cuda.get_device_capability()
    return f"sm{major}{minor}"


def default_blk(requested: Optional[int] = None) -> int:
    """sm120 forward blk=128 exceeds shared-memory opt-in; use 64 there."""
    blk = 128 if requested is None else int(requested)
    arch = _cuda_arch()
    if arch == "sm120" and blk == 128:
        print(
            f"[sla] {arch} cannot run blhd blk=128 (shared mem); falling back to blk=64"
        )
        return 64
    return blk


def _ensure_sla_imported() -> None:
    global _sla_imported, _attention_ar, mean_pool_blhd
    if _sla_imported:
        return
    from .sla.sla_kernel_ar import _attention_ar as _ar
    from .sla.sla_util_blhd import mean_pool as _mean_pool

    _attention_ar = _ar
    mean_pool_blhd = _mean_pool
    _sla_imported = True


def configure_sla(
    enabled: bool = False,
    topk_ratio: float = 0.15,
    blk: int = 128,
) -> None:
    """Module-level switch shared by high-noise and low-noise DiTs.

    Keep-ref is always reserve: every ref K-block is kept, then top-k is taken
    only among the remaining blocks.
    """
    global SLA_ENABLED, SLA_TOPK_RATIO, SLA_BLK
    if enabled:
        if topk_ratio <= 0 or topk_ratio > 1:
            raise ValueError(f"sla topk_ratio must be in (0, 1], got {topk_ratio}")
        if blk not in (64, 128):
            raise ValueError(f"sla blk must be 64 or 128, got {blk}")
        _ensure_sla_imported()
        blk = default_blk(blk)
    SLA_ENABLED = bool(enabled)
    SLA_TOPK_RATIO = float(topk_ratio)
    SLA_BLK = int(blk)


def is_sla_enabled() -> bool:
    return SLA_ENABLED


def _keep_ref_reserve(
    q: torch.Tensor,
    k: torch.Tensor,
    topk_ratio: float,
    blk: int,
    n_sink_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Keep every ref K-block, then top-k only among the remaining blocks.

    ``topk_ratio`` is applied to non-ref columns, so motion slots are not
    stolen by ref and ref never competes in the pooled score.
    """
    assert mean_pool_blhd is not None
    arg_k = k - torch.mean(k, dim=1, keepdim=True)
    pooled_score = mean_pool_blhd(q, blk) @ mean_pool_blhd(arg_k, blk).transpose(-1, -2)
    kb = pooled_score.shape[-1]
    n_sink = min(max(int(n_sink_blocks), 0), kb)
    n_rest = kb - n_sink
    topk_rest = 0
    if n_rest > 0:
        topk_rest = max(1, min(n_rest, int(topk_ratio * n_rest)))
    rest_score = pooled_score
    if n_sink > 0:
        rest_score = pooled_score.clone()
        rest_score[..., :n_sink] = float("-inf")
    lut_rest = None
    if topk_rest > 0:
        lut_rest = torch.topk(rest_score, topk_rest, dim=-1, sorted=False).indices
    sparse_map = torch.zeros_like(pooled_score, dtype=torch.int8)
    if n_sink > 0:
        sparse_map[..., :n_sink] = 1
    if lut_rest is not None:
        sparse_map.scatter_(-1, lut_rest, 1)
    topk = int(n_sink + topk_rest)
    if topk < 1:
        empty = sparse_map.new_empty((*sparse_map.shape[:3], 0), dtype=torch.long)
        return sparse_map, lut_rest if lut_rest is not None else empty, topk
    if n_sink > 0:
        sink = torch.arange(n_sink, device=pooled_score.device, dtype=torch.long)
        sink = sink.view(1, 1, 1, n_sink).expand(*sparse_map.shape[:3], n_sink)
        lut = torch.cat([sink, lut_rest], dim=-1) if lut_rest is not None else sink
    else:
        lut = lut_rest
    return sparse_map, lut, topk


def sla_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    n_ref_tokens: int = 0,
) -> torch.Tensor:
    """Sparse self-attention. q/k/v are (B, L, H, D) NHD / BLHD after RoPE.

    ``n_ref_tokens`` is the KV-cache prefix that holds the reference image
    (always ``frame_len``). Those K-blocks are always kept (reserve).
    """
    if not SLA_ENABLED:
        raise RuntimeError("sla_attention called but SLA is not configured")
    _ensure_sla_imported()
    assert _attention_ar is not None and mean_pool_blhd is not None

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    blk = SLA_BLK
    n_sink_blocks = 0
    if n_ref_tokens > 0:
        n_sink_blocks = (int(n_ref_tokens) + blk - 1) // blk
    sparse_map, lut, topk = _keep_ref_reserve(
        q, k, SLA_TOPK_RATIO, blk, n_sink_blocks
    )
    if topk < 1:
        n_k_blocks = (k.size(1) + blk - 1) // blk
        raise RuntimeError(f"SLA topk collapsed to {topk}; n_k_blocks={n_k_blocks}")
    return _attention_ar.apply(
        q,
        k,
        v,
        sparse_map.contiguous(),
        lut.contiguous(),
        topk,
        blk,
        blk,
    )
