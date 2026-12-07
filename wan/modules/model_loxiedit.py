# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math
import threading

import torch
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.attention.flex_attention import flex_attention

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from einops import repeat

from .attention import attention as flash_attention
from .sla_attn import is_sla_enabled, sla_attention

try:
    from sageattention import sageattn

    USE_SAGEATTN = True
    if USE_SAGEATTN:
        # sageattn calls into a pybind extension that dynamo cannot trace; registering it as a
        # custom op keeps it in the graph as one opaque node instead of splitting every block.
        @torch.library.custom_op("wan::sageattn", mutates_args=(), device_types="cuda")
        def sageattn_apply(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            tensor_layout: str = "HND",
            is_causal: bool = False
        ) -> torch.Tensor:
            return sageattn(q, k, v, tensor_layout=tensor_layout, is_causal=is_causal).contiguous()


        @sageattn_apply.register_fake
        def _(q, k, v, tensor_layout="HND", is_causal=False):
            return torch.empty_like(q, memory_format=torch.contiguous_format)

        print("Using sageattn")
except:
    USE_SAGEATTN = False

__all__ = ['WanModel']

complex_dtype = torch.float32
_rope_apply_opt_autotune_lock = threading.Lock()
_rope_apply_opt_seen_keys = set()


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


# @amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
    ],
    key=["total_pairs"],
)
@triton.jit
def _rope_apply_opt_kernel(
        x_ptr,
        freqs_real_ptr,
        freqs_imag_ptr,
        out_ptr,
        seq_len,
        n_heads,
        c,
        stride_x_seq,
        stride_x_head,
        stride_out_seq,
        stride_out_head,
        stride_freq_seq,
        stride_freq_dim,
        total_pairs,
        BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_pairs

    pair_idx = offs % c
    head_and_seq = offs // c
    head_idx = head_and_seq % n_heads
    seq_idx = head_and_seq // n_heads

    x_offsets = seq_idx * stride_x_seq + head_idx * stride_x_head + pair_idx * 2
    xr = tl.load(x_ptr + x_offsets, mask=mask, other=0).to(tl.float32)
    xi = tl.load(x_ptr + x_offsets + 1, mask=mask, other=0).to(tl.float32)

    freq_offsets = seq_idx * stride_freq_seq + pair_idx * stride_freq_dim
    fr = tl.load(freqs_real_ptr + freq_offsets, mask=mask, other=0).to(tl.float32)
    fi = tl.load(freqs_imag_ptr + freq_offsets, mask=mask, other=0).to(tl.float32)

    out_real = xr * fr - xi * fi
    out_imag = xr * fi + xi * fr

    out_offsets = seq_idx * stride_out_seq + head_idx * stride_out_head + pair_idx * 2
    tl.store(out_ptr + out_offsets, out_real, mask=mask)
    tl.store(out_ptr + out_offsets + 1, out_imag, mask=mask)


def _rope_apply_eager(x, freqs):
    b, s, n, c = x.size(0), x.size(1), x.size(2), x.size(3) // 2
    assert b == 1
    x = torch.view_as_complex(x[0].to(torch.float64).reshape(s, n, -1, 2))
    x = torch.view_as_real(x * freqs).flatten(2)
    return x.unsqueeze(0)


# Registered as a custom op so that torch.compile keeps it as a single opaque node.
# Tracing into it would otherwise graph-break on the device guard below.
@torch.library.custom_op("wan::rope_apply", mutates_args=(), device_types="cuda")
def _rope_apply_triton(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    x_in = x[0].contiguous()
    out = torch.empty((1, s, n, 2 * c), dtype=complex_dtype, device=x.device)
    freqs_real = freqs.real.contiguous()
    freqs_imag = freqs.imag.contiguous()
    total_pairs = s * n * c

    grid = lambda META: (triton.cdiv(total_pairs, META["BLOCK_SIZE"]),)
    autotune_key = (x.device.index, total_pairs)

    def launch_kernel():
        with torch.cuda.device(x.device.index):
            _rope_apply_opt_kernel[grid](
                x_in,
                freqs_real,
                freqs_imag,
                out,
                s,
                n,
                c,
                x_in.stride(0),
                x_in.stride(1),
                out.stride(1),
                out.stride(2),
                freqs_real.stride(0),
                freqs_real.stride(-1),
                total_pairs,
            )

    if autotune_key in _rope_apply_opt_seen_keys:
        launch_kernel()
    else:
        with _rope_apply_opt_autotune_lock:
            launch_kernel()
            _rope_apply_opt_seen_keys.add(autotune_key)
    return out


@_rope_apply_triton.register_fake
def _(x, freqs):
    return x.new_empty((1, x.size(1), x.size(2), 2 * (x.size(3) // 2)), dtype=complex_dtype)


def rope_apply(x, freqs):
    if not (x.is_cuda and freqs.is_cuda and x.size(0) == 1):
        return _rope_apply_eager(x, freqs)
    else:
        return _rope_apply_triton(x, freqs)


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.qkv = None
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        self.attn_mask = None

    @torch.no_grad()
    def fuse_qkv(self):
        """Fuse loaded self-attention projections before FP8 wrapping/compile."""
        if self.qkv is not None:
            return

        merged = nn.Linear(
            self.dim, 3 * self.dim,
            bias=self.q.bias is not None,
            device=self.q.weight.device,
            dtype=self.q.weight.dtype,
        )
        merged.weight.copy_(torch.cat([self.q.weight, self.k.weight, self.v.weight], dim=0))
        merged.weight.requires_grad_(self.q.weight.requires_grad)
        if merged.bias is not None:
            merged.bias.copy_(torch.cat([self.q.bias, self.k.bias, self.v.bias], dim=0))
            merged.bias.requires_grad_(self.q.bias.requires_grad)
        merged.train(self.training)
        self.qkv = merged
        self.q = self.k = self.v = None

    def forward(self, x, grid_sizes, freqs, kv_cache, start_idx):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(List[List[int]]): Shape [B][3], the inner list contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            if self.qkv is not None:
                q, k, v = self.qkv(x).split(self.dim, dim=-1)
            else:
                q, k, v = (proj(x) for proj in (self.q, self.k, self.v))
            q = self.norm_q(q).view(b, s, n, d)
            k = self.norm_k(k).view(b, s, n, d)
            v = v.view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        frame_len = math.prod(grid_sizes[0][1:])
        if start_idx == 0:
            kv_cache['k'][:, : frame_len * 3].copy_(k[:, : frame_len * 3])
            kv_cache['v'][:, : frame_len * 3].copy_(v[:, : frame_len * 3])

            roped_query = rope_apply(q, freqs['q']).type_as(v)
            roped_key = rope_apply(k, freqs['k']).type_as(v)
        elif start_idx > 0:
            if start_idx <= 5:
                kv_cache['k'][:, frame_len * (1 + start_idx): frame_len * (3 + start_idx)].copy_(k)
                kv_cache['v'][:, frame_len * (1 + start_idx): frame_len * (3 + start_idx)].copy_(v)
            elif start_idx > 5:
                kv_cache['k'][:, frame_len * 2: frame_len * 6].copy_(
                    kv_cache['k'][:, frame_len * 3: frame_len * 7].clone())
                kv_cache['v'][:, frame_len * 2: frame_len * 6].copy_(
                    kv_cache['v'][:, frame_len * 3: frame_len * 7].clone())
                kv_cache['k'][:, frame_len * 6:].copy_(k)
                kv_cache['v'][:, frame_len * 6:].copy_(v)

            roped_query = rope_apply(q, freqs['q']).type_as(v)
            roped_key = rope_apply(kv_cache['k'][:, : frame_len * (3 + start_idx)], freqs['k']).type_as(v)
            v = kv_cache['v'][:, : frame_len * (3 + start_idx)]

        if is_sla_enabled():
            x = sla_attention(roped_query, roped_key, v, n_ref_tokens=frame_len)
        elif USE_SAGEATTN:
            x = sageattn_apply(
                roped_query,
                roped_key,
                v,
                tensor_layout="NHD",
                is_causal=False,
            )
        else:
            x = flash_attention(
                q=roped_query,
                k=roped_key,
                v=v,
                window_size=self.window_size,
                attn_mask=self.attn_mask,
            )

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanCrossAttention(WanSelfAttention):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

    def forward(self, x, context):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)

        # compute attention
        if USE_SAGEATTN:
            x = sageattn_apply(q, k, v, tensor_layout='NHD')
        else:
            x = flash_attention(q, k, v)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanCrossAttention(dim, num_heads, (-1, -1), qk_norm, eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)

    def forward(
            self,
            x,
            e,
            grid_sizes,
            freqs,
            context,
            kv_cache,
            start_idx,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            grid_sizes(List[List[int]]): Shape [B][3], the inner list contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        assert e.dtype == torch.float32
        with amp.autocast(dtype=torch.float32):
            e = (self.modulation + e).chunk(6, dim=1)
        assert e[0].dtype == torch.float32

        # self-attention
        y = self.self_attn((self.norm1(x) * (1 + e[1]) + e[0]).to(torch.bfloat16),
                           grid_sizes, freqs, kv_cache, start_idx)
        with amp.autocast(dtype=torch.float32):
            x = x + y * e[2]

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, e):
            x = x + self.cross_attn(self.norm3(x).to(torch.bfloat16), context)
            y = self.ffn(self.norm2(x) * (1 + e[4]) + e[3])
            with amp.autocast(dtype=torch.float32):
                x = x + y * e[5]
            return x

        x = cross_attn_ffn(x, context, e)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim ** 0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        assert e.dtype == torch.float32
        with amp.autocast(dtype=torch.float32):
            e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
            x = (self.head(self.norm(x) * (1 + e[1]) + e[0]))
        return x


class WanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    ]
    _no_split_modules = ['WanAttentionBlock']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        self.blocks = nn.ModuleList([
            WanAttentionBlock(dim, ffn_dim, num_heads, window_size, qk_norm,
                              cross_attn_norm, eps) for _ in range(num_layers)
        ])

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)
        self.visual_id_freqs = rope_params(1024, d)

        # initialize weights
        self.init_weights()

        self.gradient_checkpointing = False

    def _set_gradient_checkpointing(self, module, value=False):
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = value

    def forward(
            self,
            x,
            start_idx,
            t,
            context,
            qk_freqs,
            kv_cache,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        # embeddings
        assert x.size(0) == 1
        x = self.patch_embedding(x)  # [B,C,F,H,W]
        grid_sizes = [list(x.shape[2:])]
        x = x.flatten(2).transpose(1, 2)

        # time embeddings
        with amp.autocast(dtype=torch.float32):
            e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).float())
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        assert context.size(0) == 1 and context.size(1) <= self.text_len
        context = self.text_embedding(
            F.pad(context, (0, 0, 0, self.text_len - context.size(1)))
        )

        # arguments
        kwargs = dict(
            e=e0,
            grid_sizes=grid_sizes,
            freqs=qk_freqs,
            context=context,
            start_idx=start_idx,
        )

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)

            return custom_forward

        for ii, block in enumerate(self.blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, kv_cache=kv_cache[ii], **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, kv_cache=kv_cache[ii], **kwargs)

        # head
        x = self.head(x, e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return torch.stack(x)

    def unpatchify(self, x, grid_sizes, c=None):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (List[List[int]]):
                Original spatial-temporal grid dimensions before patching,
                    shape [B][3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim if c is None else c
        out = []
        for u, v in zip(x, grid_sizes):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
