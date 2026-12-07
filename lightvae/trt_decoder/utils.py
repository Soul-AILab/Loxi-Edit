import torch

CACHE_INPUT_PREFIX = "dec_cache_in_"
CACHE_OUTPUT_PREFIX = "dec_cache_out_"

# Number of leading decoder calls that must run in PyTorch before the caches
# reach their steady-state shapes. Call 0 initializes every slot (the two
# upsample3d Resample layers only store the "Rep" marker and skip time_conv),
# call 1 turns every slot into a 2-frame tensor. From call 2 on shapes are static.
DEC_WARMUP_FRAMES = 2


def get_cache_input_names(count):
    return [f"{CACHE_INPUT_PREFIX}{idx}" for idx in range(count)]


def get_cache_output_names(count):
    return [f"{CACHE_OUTPUT_PREFIX}{idx}" for idx in range(count)]


def extract_active_decode_cache(feat_map):
    """Return the slot indices and tensors of every materialized decoder cache.

    Slots still holding the ``"Rep"`` marker are skipped, so this must only be
    called after ``DEC_WARMUP_FRAMES`` PyTorch calls.
    """
    active_slots = []
    active_tensors = []
    for idx, cache in enumerate(feat_map):
        if torch.is_tensor(cache):
            active_slots.append(idx)
            active_tensors.append(cache.detach().clone().contiguous())
    return active_slots, active_tensors


def torch_decode_frame(vae, latent):
    """Reference PyTorch single-frame decode, identical to the eval script path.

    ``latent`` is the raw DiT latent of shape [1, z_dim, 1, h, w]; the returned
    tensor holds the 4 decoded pixel frames (1 frame for the very first call).
    """
    if isinstance(vae.scale[0], torch.Tensor):
        z = latent / vae.scale[1].view(1, vae.model.z_dim, 1, 1, 1) + vae.scale[0].view(
            1, vae.model.z_dim, 1, 1, 1
        )
    else:
        z = latent / vae.scale[1] + vae.scale[0]
    x = vae.model.conv2(z)
    vae.model._conv_idx = [0]
    return vae.model.decoder(x, feat_cache=vae.model._feat_map, feat_idx=vae.model._conv_idx)
