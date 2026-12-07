import argparse
import time
import os

import cv2
import numpy as np
import torch
from diffusers.utils import export_to_video, load_video
from PIL import Image
from torchvision import transforms

from lightvae.vae import WanVAE
from wan.modules.model_loxiedit import WanModel
try:
    from lightvae.trt_encoder.trt_encoder_runner import TrtCachedEncoder
    from lightvae.trt_encoder.utils import WARMUP_CHUNKS as ENC_WARMUP_CHUNKS
    from lightvae.trt_encoder.utils import diff
    from lightvae.trt_decoder.trt_decoder_runner import TrtCachedDecoder
    from lightvae.trt_decoder.utils import DEC_WARMUP_FRAMES
    from lightvae.trt_decoder.utils import torch_decode_frame
except:
    print("no tensorrt")
USE_TRT = 0
USE_TRT_ENCODER = False
USE_TRT_DECODER = False

if USE_TRT:
    USE_TRT_ENCODER = os.environ.get('USE_TRT_ENCODER', '0') == '1'
    TRT_ENCODER_ENGINE = os.environ.get(
        'TRT_ENCODER_ENGINE',
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lightvae/trt_encoder/vae_encoder_int8_dyn.trt'),
    )

    USE_TRT_DECODER = os.environ.get('USE_TRT_DECODER', '0') == '1'
    TRT_DECODER_ENGINE = os.environ.get(
        'TRT_DECODER_ENGINE',
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lightvae/trt_decoder/vae_decoder_int8_dyn.trt'),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Loxi-Edit eval"
    )
    parser.add_argument("--ckpt_dir", type=str, default=None,
                        help="The path to the checkpoint directory.")
    parser.add_argument("--once", action="store_true",
                        help="generate one video and exit")
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="stop after N latent chunks (default: full driving video)")
    parser.add_argument("--output", type=str, default=None,
                        help="override output mp4 path")
    parser.add_argument("--video", type=str,
                        default=None,
                        help="driving video path")
    parser.add_argument("--image", type=str,
                        default=None,
                        help="driving image path")
    parser.add_argument("--height", type=int, default=832)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--mxfp8", action="store_true",
                        help="use mxfp8_gemm")
    parser.add_argument("--fuse_qkv", action="store_true",
                        help="use fuse_qkv")
    parser.add_argument("--dura_print", action="store_true",
                        default=False,
                        help="print duration for every block.")
    return parser.parse_args()


args = parse_args()

wan_i2v_model_highnoise = WanModel.from_pretrained(os.path.join(args.ckpt_dir, 'high_noise_model'), torch_dtype=torch.bfloat16).to('cuda', dtype=torch.bfloat16)
wan_i2v_model_highnoise.freqs = wan_i2v_model_highnoise.freqs.to('cuda')

wan_i2v_model_lownoise = WanModel.from_pretrained(os.path.join(args.ckpt_dir, 'low_noise_model'), torch_dtype=torch.bfloat16).to('cuda', dtype=torch.bfloat16)
wan_i2v_model_lownoise.freqs = wan_i2v_model_lownoise.freqs.to('cuda')

vae = WanVAE(
    vae_path=os.path.join(args.ckpt_dir, "Wan2.1_VAE.pth"),
    device="cuda", dtype=torch.bfloat16, use_lightvae=False)
vae.model = vae.model.to('cuda', dtype=torch.bfloat16)

for _model in [wan_i2v_model_highnoise, wan_i2v_model_lownoise, vae.model]:
    for name, param in _model.named_parameters():
        param.requires_grad = False

if args.fuse_qkv:
    for _model in (wan_i2v_model_highnoise, wan_i2v_model_lownoise):
        for _block in _model.blocks:
            _block.self_attn.fuse_qkv()
    print("Self-attention QKV fused for highnoise and lownoise models")


def filter_fp8_fn(name, module):
    if "blocks." not in name:
        return False
    return True

if args.mxfp8:
    from mxfp8_gemm import MXFP8Linear, enable_mxfp8_gemm
    wan_i2v_model_highnoise = enable_mxfp8_gemm(wan_i2v_model_highnoise, module_filter=filter_fp8_fn)
    wan_i2v_model_lownoise = enable_mxfp8_gemm(wan_i2v_model_lownoise, module_filter=filter_fp8_fn)
else:
    from fp8_gemm import FP8GemmOptions, enable_fp8_gemm
    wan_i2v_model_highnoise = enable_fp8_gemm(wan_i2v_model_highnoise, options=FP8GemmOptions(), module_filter=filter_fp8_fn)
    wan_i2v_model_lownoise = enable_fp8_gemm(wan_i2v_model_lownoise, options=FP8GemmOptions(), module_filter=filter_fp8_fn)
print("FP8 GEMM enabled; DiT torch.compile enabled")

height, width = args.height, args.width
assert height % 16 == 0 and width % 16 == 0, f"{height}x{width} must be a multiple of 16"

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
torch.backends.cudnn.allow_tf32 = True
wan_i2v_model_highnoise.eval()
wan_i2v_model_lownoise.eval()
wan_i2v_model_highnoise = torch.compile(wan_i2v_model_highnoise, backend="inductor", dynamic=False)
wan_i2v_model_lownoise = torch.compile(wan_i2v_model_lownoise, backend="inductor", dynamic=False)
vae.model.eval()
trt_encoder = None
if USE_TRT_ENCODER:
    if os.path.exists(TRT_ENCODER_ENGINE):
        trt_encoder = TrtCachedEncoder(TRT_ENCODER_ENGINE, device='cuda')
        print(f'TRT encoder enabled: {TRT_ENCODER_ENGINE}, {trt_encoder.describe()}')
    else:
        print(f'TRT encoder engine not found ({TRT_ENCODER_ENGINE}), falling back to PyTorch encoder.')

if trt_encoder is not None and not trt_encoder.supports(height, width):
    print(f'TRT encoder ({trt_encoder.describe()}) does not cover {height}x{width}; disabling it.')
    trt_encoder = None

trt_decoder = None
if USE_TRT_DECODER:
    if os.path.exists(TRT_DECODER_ENGINE):
        trt_decoder = TrtCachedDecoder(TRT_DECODER_ENGINE, device='cuda')
        print(f'TRT decoder enabled: {TRT_DECODER_ENGINE}, {trt_decoder.describe()}')
    else:
        print(f'TRT decoder engine not found ({TRT_DECODER_ENGINE}), falling back to PyTorch decoder.')

if trt_decoder is not None and not trt_decoder.supports(height, width):
    print(f'TRT decoder ({trt_decoder.describe()}) does not cover {height}x{width}; disabling it.')
    trt_decoder = None

# With the engines in place only the warmup steps run in PyTorch, so compiling the
# encoder/decoder would just cost extra compile time and memory.
if trt_encoder is None:
    vae.model.encoder = torch.compile(vae.model.encoder)
if trt_decoder is None:
    vae.model.decoder = torch.compile(vae.model.decoder)

context = torch.from_numpy(np.load('replace.npz')['context']).to('cuda', torch.bfloat16)


def center_rescale_crop_keep_ratio(image, target_size, mode: str = "crop", fill_color: tuple = (255, 255, 255)):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if isinstance(target_size, int):
        target_h = target_w = target_size
    else:
        target_h, target_w = target_size
    w, h = image.size
    if mode == "crop":
        scale = max(target_w / w, target_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        image = image.resize((new_w, new_h), resample=Image.BICUBIC)
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        right = left + target_w
        bottom = top + target_h
        return image.crop((left, top, right, bottom))
    elif mode == "pad":
        scale = min(target_w / w, target_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        resized_image = image.resize((new_w, new_h), resample=Image.BICUBIC)
        mode_str = image.mode if image.mode in ("RGB", "RGBA") else "RGB"
        canvas = Image.new(mode_str, (target_w, target_h), fill_color)
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        canvas.paste(resized_image, (paste_x, paste_y), mask=resized_image if resized_image.mode == "RGBA" else None)
        return canvas
    else:
        raise ValueError(f"Unsupported mode: {mode}, expected 'crop' or 'pad'")


transform = transforms.Compose([
    transforms.Lambda(lambda pil_image: center_rescale_crop_keep_ratio(pil_image, (height, width), mode='pad')),
    transforms.ToTensor(),
    transforms.Resize((height, width)),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])
image = Image.open(args.image).convert("RGB")
cond_image = transform(image).unsqueeze(1).unsqueeze(0).to('cuda', torch.bfloat16)  # 1 C 1 H W
ref_latent = vae.encode(cond_image.to(vae.device)).to(vae.device)

video_path = args.video


def get_fps_cv2(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


fps = get_fps_cv2(video_path)
cond_images = torch.stack(
    [transform(center_rescale_crop_keep_ratio(_, (height, width))) \
     for _ in load_video(video_path)[:]]
).permute(1, 0, 2, 3).unsqueeze(0)

torch.manual_seed(43)
check_acc = os.getenv("CHECK_ACC", "0") in ("1", "true", "True")


def torch_gc():
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


def encode_next_cond_latent(latent_idx):
    vae.model._enc_conv_idx = [0]
    if latent_idx == 0:
        raw_chunk = cond_images[:, :, :1, :, :]
    else:
        raw_chunk = cond_images[:, :, 1 + 4 * (latent_idx - 1): 1 + 4 * latent_idx, :, :]
    raw_chunk = raw_chunk.to(vae.device, torch.bfloat16)

    if trt_encoder is not None and latent_idx >= ENC_WARMUP_CHUNKS:
        if latent_idx == ENC_WARMUP_CHUNKS:
            trt_encoder.load_cache_from_feat_map(vae.model._enc_feat_map, raw_chunk.shape)
            if not check_acc:
                vae.model.clear_encode_cache()  # ~1 GB of torch caches, the engine owns them now
        mu = trt_encoder.encode(raw_chunk).to(torch.bfloat16)

        if check_acc:
            h = vae.model.encoder(raw_chunk, feat_cache=vae.model._enc_feat_map, feat_idx=vae.model._enc_conv_idx)
            mu_ref, _ = vae.model.conv1(h).chunk(2, dim=1)
            mu_ref = (mu_ref - vae.scale[0].view(1, vae.model.z_dim, 1, 1, 1)) * vae.scale[1].view(1, vae.model.z_dim, 1, 1, 1)
            diff(mu, mu_ref, "encoder")
        return mu.squeeze(0)

    h = vae.model.encoder(raw_chunk, feat_cache=vae.model._enc_feat_map, feat_idx=vae.model._enc_conv_idx)
    mu, _ = vae.model.conv1(h).chunk(2, dim=1)
    mu = (mu - vae.scale[0].view(1, vae.model.z_dim, 1, 1, 1)) * vae.scale[1].view(1, vae.model.z_dim, 1, 1, 1)
    return mu.squeeze(0)


def get_cond_latent_chunk(start_idx, f):
    while len(cond_latent_cache) < start_idx + f:
        latent_idx = len(cond_latent_cache)
        cond_latent_cache.append(encode_next_cond_latent(latent_idx))
    return torch.cat(
        cond_latent_cache[start_idx:start_idx + f],
        dim=1,
    ).to("cuda", torch.bfloat16)


# Counts decoder calls since the last clear_cache(); the first DEC_WARMUP_FRAMES ones
# must run in PyTorch so that the temporal caches reach their steady-state shapes.
if USE_TRT_DECODER:
    dec_call_idx = 0
    def decode_next_gen_latent(latent_chunk):
        global dec_call_idx
        z = latent_chunk.unsqueeze(0)  # [1, 16, f, h, w]
        decoded_chunks = []
        for decode_i in range(z.shape[2]):
            z_frame = z[:, :, decode_i:decode_i + 1, :, :].contiguous()
            if trt_decoder is not None and dec_call_idx >= DEC_WARMUP_FRAMES:
                if dec_call_idx == DEC_WARMUP_FRAMES:
                    trt_decoder.load_cache_from_feat_map(vae.model._feat_map, z_frame.shape)
                    if not check_acc:
                        vae.model.clear_decode_cache()
                decoded = trt_decoder.decode(z_frame).to(torch.bfloat16)
                if check_acc:
                    decoded_ref = torch_decode_frame(vae, z_frame)
                    diff(decoded, decoded_ref, "decoder")
            else:
                decoded = torch_decode_frame(vae, z_frame)
            dec_call_idx += 1
            decoded_chunks.append(decoded)
        decoded_chunk = torch.cat(decoded_chunks, dim=2).clamp_(-1, 1)
        return decoded_chunk.squeeze(0)
else:
    def decode_next_gen_latent(latent_chunk):
        z = latent_chunk.unsqueeze(0)  # [1, 16, f, h, w]
        z = z / vae.scale[1].view(1, vae.model.z_dim, 1, 1, 1) + vae.scale[0].view(
            1, vae.model.z_dim, 1, 1, 1
        )
        x = vae.model.conv2(z)

        decoded_chunks = []
        for decode_i in range(x.shape[2]):
            vae.model._conv_idx = [0]
            decoded = vae.model.decoder(
                x[:, :, decode_i:decode_i + 1, :, :],
                feat_cache=vae.model._feat_map,
                feat_idx=vae.model._conv_idx,
            )
            decoded_chunks.append(decoded)
        decoded_chunk = torch.cat(decoded_chunks, dim=2).clamp_(-1, 1)
        return decoded_chunk.squeeze(0)


torch_gc()

timesteps = [torch.tensor([_]).to('cuda', dtype=torch.float32) for _ in [1000.0000, 937.5000, 833.3333, 625.0000, 0.0]]
print(timesteps)

kv_cache = {
    i: {
        layer_id: {
            'k': torch.zeros([1, (height // 16) * (width // 16) * 8, 12, 128], dtype=torch.bfloat16, device='cuda'),
            'v': torch.zeros([1, (height // 16) * (width // 16) * 8, 12, 128], dtype=torch.bfloat16, device='cuda'),
        }
        for layer_id in range(30)
    } for i in range(len(timesteps) - 1)
}

h, w = height // 16, width // 16
frame_len = h * w
c = 128 // 2
visual_id_freqs = wan_i2v_model_lownoise.visual_id_freqs.clone().detach().to('cuda')
freqs = wan_i2v_model_lownoise.freqs.clone().detach().to('cuda')
freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
freqs = torch.cat([
    freqs[0][:6].view(6, 1, 1, -1).expand(6, h, w, -1),  # 8
    freqs[1][:h].view(1, h, 1, -1).expand(6, h, w, -1),  # 8
    freqs[2][:w].view(1, 1, w, -1).expand(6, h, w, -1)  # 8
], dim=-1).reshape(6 * h * w, 1, -1)  # 8
freqs_ref = freqs * visual_id_freqs[1:2].view(1, 1, -1)
freqs_img = freqs[:frame_len] * visual_id_freqs[2:3].view(1, 1, -1)

while True:
    vae.model.clear_cache()
    dec_call_idx = 0
    cond_latent_cache = []
    cond_latent_t = 1 + (cond_images.shape[2] - 1) // 4
    n_chunks = cond_latent_t - 1
    if args.max_chunks is not None:
        n_chunks = min(n_chunks, args.max_chunks)
    print(f"chunks={n_chunks} (full={cond_latent_t - 1})")
    gen_video_list = []
    for chunk_id in range(n_chunks):
        t1 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            start_idx = 0 if chunk_id == 0 else chunk_id + 1
            f = 2 if start_idx == 0 else 1
            noise = torch.randn(16, f, height // 8, width // 8, dtype=torch.bfloat16, device='cuda')
            latent = noise
            if start_idx == 0:
                cond_latent_chunk = get_cond_latent_chunk(start_idx, f)
                input_tensor = torch.concat([ref_latent, noise, cond_latent_chunk], dim=1).to("cuda")
                freqs_k = torch.cat([
                    freqs_img,
                    freqs[start_idx * frame_len: (start_idx + f) * frame_len],
                    freqs_ref[start_idx * frame_len: (start_idx + f) * frame_len],
                ], dim=0)
                qk_freqs = {'q': freqs_k, 'k': freqs_k}
            else:
                cond_latent_chunk = get_cond_latent_chunk(start_idx, f)
                input_tensor = torch.concat([noise, cond_latent_chunk], dim=1).to("cuda")
                if start_idx <= 5:  # 7
                    rope_idx = min(start_idx, 5)  # 7
                    freqs_q = torch.cat([
                        freqs[rope_idx * frame_len: (rope_idx + f) * frame_len],
                        freqs_ref[rope_idx * frame_len: (rope_idx + f) * frame_len],
                    ], dim=0)
                    freqs_k = torch.cat([
                        freqs_img,
                        freqs[: (rope_idx + f) * frame_len],
                        freqs_ref[rope_idx * frame_len: (rope_idx + f) * frame_len],
                    ], dim=0)
                    qk_freqs = {'q': freqs_q, 'k': freqs_k}

            if args.dura_print:
                torch.cuda.synchronize()
                t2 = time.time()
                print(f"Done Vae Encode {chunk_id}: duration 166ms video cost {(t2 - t1) * 1000:.2f} ms")

            for i in range(len(timesteps) - 1):
                timestep = timesteps[i]
                wan_i2v_model = wan_i2v_model_highnoise if timestep[0] >= 834 else wan_i2v_model_lownoise
                if chunk_id == 0:
                    input_tensor[:, 1: 1 + latent.size(1)].copy_(latent)
                else:
                    input_tensor[:, : latent.size(1)].copy_(latent)
                noise_pred = \
                wan_i2v_model(x=input_tensor.unsqueeze(0), t=timestep, context=context, start_idx=min(start_idx, 6),
                              qk_freqs=qk_freqs, kv_cache=kv_cache[i])[0]
                if i in [1, 3]:
                    start = (height // 16) * (width // 16) * 2
                    for layer_id, cache in kv_cache[i].items():
                        for key in ('k', 'v'):
                            kv_cache[i-1][layer_id][key][:, start:].copy_(cache[key][:, start:])

                noise_pred = noise_pred[:, 1: 1 + latent.size(1)] if start_idx == 0 else noise_pred[:, : latent.size(1)]

                x0_pred = latent + (-noise_pred) * (timesteps[i][0] / 1000 - 0.0)
                latent = (1 - timesteps[i + 1][0] / 1000) * x0_pred + torch.randn_like(x0_pred) * (
                            timesteps[i + 1][0] / 1000)

            if args.dura_print:
                torch.cuda.synchronize()
                t3 = time.time()
                print(f"Done Dit Block {chunk_id}: duration 166ms video cost {(t3 - t2) * 1000:.2f} ms")

            decoded_latent = decode_next_gen_latent(latent)
            gen_video_list.append(decoded_latent)

            if args.dura_print:
                torch.cuda.synchronize()
                t4 = time.time()
                print(f"Done Vae Decode {chunk_id}: duration 166ms video cost {(t4 - t3) * 1000:.2f} ms")

    videos = torch.concat(gen_video_list, dim=1).unsqueeze(0).cpu()
    vae.model.clear_cache()
    torch_gc()

    __videos = (videos.permute((0, 2, 3, 4, 1))[0] + 1.0) / 2
    __videos = torch.concat(
        [(cond_images[:, :, :videos.size(2)].permute((0, 2, 3, 4, 1))[0] + 1.0) / 2, __videos],
        dim=2,
    )
    print(__videos.size())
    output_path = args.output
    export_to_video(__videos[:, ...].float().cpu().numpy(), output_path, fps=fps)
    print(f"wrote {output_path}")

    if args.once:
        break
