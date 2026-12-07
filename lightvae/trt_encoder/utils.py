import torch

CACHE_INPUT_PREFIX = "enc_cache_in_"
CACHE_OUTPUT_PREFIX = "enc_cache_out_"

# Number of leading chunks that must run in PyTorch before the caches reach
# their steady-state shapes (chunk 0 is a single frame, chunk 1 fills the
# 2-frame temporal caches).
WARMUP_CHUNKS = 2


def get_cache_input_names(count):
    return [f"{CACHE_INPUT_PREFIX}{idx}" for idx in range(count)]


def get_cache_output_names(count):
    return [f"{CACHE_OUTPUT_PREFIX}{idx}" for idx in range(count)]


def extract_active_encode_cache(feat_map):
    """Return the slot indices and tensors of every materialized encoder cache."""
    active_slots = []
    active_tensors = []
    for idx, cache in enumerate(feat_map):
        if torch.is_tensor(cache):
            active_slots.append(idx)
            active_tensors.append(cache.detach().clone().contiguous())
    return active_slots, active_tensors


def diff(predict, target, tag = str):
    predict = predict.float()
    target = target.float()
    l2_relative_error = torch.norm(predict - target, p=2) / torch.norm(target, p=2)
    rmse = torch.sqrt(torch.mean((predict - target) ** 2))
    rms = torch.sqrt(torch.mean(target ** 2))
    similarity = torch.nn.functional.cosine_similarity(predict.reshape(-1), target.reshape(-1), dim=0)
    print(
        f"[{tag}] rmse: {rmse.item():.6f}, rms: {rms.item():.6f}, "
        f"l2_relative_error: {l2_relative_error.item():.6f}, similarity: {similarity.item():.6f}"
    )
    return l2_relative_error.item(), rmse.item(), rms.item(), similarity.item()
