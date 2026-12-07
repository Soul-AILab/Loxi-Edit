import torch
import nvtx
import triton
import triton.language as tl
import threading

complex_dtype = torch.float32
_causal_rope_apply_opt_autotune_lock = threading.Lock()
_causal_rope_apply_opt_seen_keys = set()

def rope_params(max_seq_len, dim, theta=10000):

    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(complex_dtype).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


def causal_rope_apply_profiling(x, grid_sizes, freqs, start_frame=0):
    s, n, c = x.size(1), x.size(2), x.size(3) // 2

    nvtx.push_range("split_freqs")
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    nvtx.pop_range()
    output = []
    nvtx.push_range("grid_sizes_list")
    grid_sizes_list = grid_sizes.tolist()
    nvtx.pop_range()
    for i, (f, h, w) in enumerate(grid_sizes_list):
        seq_len = s
        f = int(seq_len//(h*w))
        nvtx.push_range("view_as_complex")
        x_i = torch.view_as_complex(x[i, :seq_len].to(complex_dtype).reshape(seq_len, n, -1, 2))
        nvtx.pop_range()
        nvtx.push_range("cat_freqs")
        freqs_i = torch.cat([
            freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)
        nvtx.pop_range()
        freqs_i = freqs_i.to(device=x_i.device)
        nvtx.push_range("multiply_freqs")
        x_i = x_i * freqs_i
        nvtx.pop_range()
        nvtx.push_range("view_as_real")
        x_i = torch.view_as_real(x_i).flatten(2)
        nvtx.pop_range()
        nvtx.push_range("cat_x_i")
        x_i = torch.cat([x_i, x[i, seq_len:]])
        nvtx.pop_range()
        output.append(x_i)
    nvtx.push_range("stack_output")
    output = torch.stack(output)
    nvtx.pop_range()
    return output

def causal_rope_apply(x, grid_sizes, freqs, start_frame=0):
    s, n, c = x.size(1), x.size(2), x.size(3) // 2

    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = s
        f = int(seq_len//(h*w))
        x_i = torch.view_as_complex(x[i, :seq_len].to(complex_dtype).reshape(seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)
        freqs_i = freqs_i.to(device=x_i.device)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        output.append(x_i)
    return torch.stack(output)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8),
    ],
    key=["total_pairs"],
)
@triton.jit
def _causal_rope_apply_opt_kernel(
    x_ptr,
    freqs_real_ptr,
    freqs_imag_ptr,
    out_ptr,
    seq_len,
    n_heads,
    c,
    hw,
    w,
    c0,
    c1,
    start_frame,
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

    hw_idx = seq_idx % hw
    frame_idx = start_frame + (seq_idx // hw)
    h_idx = hw_idx // w
    w_idx = hw_idx % w

    freq_seq_idx = tl.where(
        pair_idx < c0,
        frame_idx,
        tl.where(pair_idx < c0 + c1, h_idx, w_idx),
    )
    freq_offsets = freq_seq_idx * stride_freq_seq + pair_idx * stride_freq_dim

    x_offsets = seq_idx * stride_x_seq + head_idx * stride_x_head + pair_idx * 2
    xr = tl.load(x_ptr + x_offsets, mask=mask, other=0).to(tl.float32)
    xi = tl.load(x_ptr + x_offsets + 1, mask=mask, other=0).to(tl.float32)

    fr = tl.load(freqs_real_ptr + freq_offsets, mask=mask, other=0).to(tl.float32)
    fi = tl.load(freqs_imag_ptr + freq_offsets, mask=mask, other=0).to(tl.float32)

    out_real = xr * fr - xi * fi
    out_imag = xr * fi + xi * fr

    out_offsets = seq_idx * stride_out_seq + head_idx * stride_out_head + pair_idx * 2
    tl.store(out_ptr + out_offsets, out_real, mask=mask)
    tl.store(out_ptr + out_offsets + 1, out_imag, mask=mask)


def _causal_rope_apply_opt_eager(x, grid_sizes, freqs, start_frame=0):
    s, n, c = x.size(1), x.size(2), x.size(3) // 2

    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    f, h, w = grid_sizes[0]
    seq_len = s
    f = seq_len//(h*w)
    freqs_i = torch.cat([
        freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
        freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
        freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
    ],
        dim=-1).reshape(seq_len, 1, -1)
    freqs_i = freqs_i.to(device=x.device)
    x_i = torch.view_as_complex(x[0, :seq_len].to(complex_dtype).reshape(seq_len, n, -1, 2))
    x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
    return x_i.unsqueeze(0)


def causal_rope_apply_opt(x, grid_sizes, freqs, start_idx=0):
    assert x.is_cuda and freqs.is_cuda
    assert x.size(0) == 1, "causal_rope_apply_opt Triton kernel currently expects batch size 1"

    s, n, c = x.size(1), x.size(2), x.size(3) // 2
    c0 = c - 2 * (c // 3)
    c1 = c // 3

    _, h, w = [int(v) for v in grid_sizes[0].tolist()]
    seq_len = s
    hw = h * w
    assert seq_len % hw == 0

    x_in = x[0, :seq_len].contiguous()
    out = torch.empty((seq_len, n, 2 * c), dtype=complex_dtype, device=x.device)
    freqs_real = freqs.real.contiguous()
    freqs_imag = freqs.imag.contiguous()
    total_pairs = seq_len * n * c

    grid = lambda META: (triton.cdiv(total_pairs, META["BLOCK_SIZE"]),)
    autotune_key = (x.device.index, total_pairs)

    def launch_kernel():
        with torch.cuda.device(x.device.index):
            _causal_rope_apply_opt_kernel[grid](
                x_in,
                freqs_real,
                freqs_imag,
                out,
                seq_len,
                n,
                c,
                hw,
                w,
                c0,
                c1,
                start_idx,
                x_in.stride(0),
                x_in.stride(1),
                out.stride(0),
                out.stride(1),
                freqs_real.stride(0),
                freqs_real.stride(1),
                total_pairs,
            )

    if autotune_key in _causal_rope_apply_opt_seen_keys:
        launch_kernel()
    else:
        # Triton autotune mutates shared launcher state on first use; serialize that path.
        with _causal_rope_apply_opt_autotune_lock:
            launch_kernel()
            _causal_rope_apply_opt_seen_keys.add(autotune_key)
    return out.unsqueeze(0)

def _make_freqs(d=12):
    """构建与 WanModel 一致的 freqs 张量"""
    return torch.cat([
        rope_params(1024, d - 4 * (d // 6)),
        rope_params(1024, 2 * (d // 6)),
        rope_params(1024, 2 * (d // 6))
    ], dim=1)

def test_cuda_device():
    B, S, N, head_dim = 1, 7020, 40, 128
    x = torch.randn(B, S, N, head_dim, dtype=torch.bfloat16, device='cuda')
    grid_sizes = torch.tensor([[6, 45, 26]])
    freqs = _make_freqs(d=head_dim).to('cuda')
    ref_out = _causal_rope_apply_opt_eager(x, grid_sizes, freqs)
    triton_out = causal_rope_apply_opt(x, grid_sizes, freqs)
    torch.testing.assert_close(triton_out, ref_out, rtol=1e-4, atol=1e-4)

    # compiled_causal_rope_apply = torch.compile(causal_rope_apply_opt, fullgraph=True)
    for _ in range(5):
        nvtx.push_range("causal_rope_apply")
        eager_out = causal_rope_apply_opt(x, grid_sizes, freqs)
        torch.cuda.synchronize()
        nvtx.pop_range()

        # nvtx.push_range("compiled_causal_rope_apply")
        # compiled_out = compiled_causal_rope_apply(x, grid_sizes, freqs)
        # torch.cuda.synchronize()
        # nvtx.pop_range()
        # assert eager_out.shape == x.shape
        # assert eager_out.device == x.device
        # assert compiled_out.shape == x.shape
        # assert compiled_out.device == x.device
        # torch.testing.assert_close(compiled_out, eager_out)
        # torch.testing.assert_close(eager_out_profiling, eager_out)
        # print("ok")



if __name__ == '__main__':
    test_cuda_device()
