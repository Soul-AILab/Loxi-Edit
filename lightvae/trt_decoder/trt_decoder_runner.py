"""TensorRT runtime wrapper for the cache-aware Wan VAE decoder step."""

import ctypes
import os

import tensorrt as trt
import torch

from lightvae.trt_decoder.utils import (  # noqa: E402
    extract_active_decode_cache,
    get_cache_input_names,
    get_cache_output_names,
)

TRT_TO_TORCH_DTYPE = {
    trt.DataType.BF16: torch.bfloat16,
    trt.DataType.HALF: torch.float16,
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.INT32: torch.int32,
    trt.DataType.INT8: torch.int8,
}


def load_trt_plugin_libraries(plugin_paths=None):
    if plugin_paths is None:
        plugin_paths = [p for p in os.environ.get("TRT_PLUGIN_LIBS", "").split(":") if p]
    elif isinstance(plugin_paths, str):
        plugin_paths = [plugin_paths]
    for plugin_path in plugin_paths:
        ctypes.CDLL(plugin_path)


class TrtCachedDecoder:
    """Runs one decoder step per call, keeping the temporal caches inside GPU buffers.

    Works with fixed- and dynamic-resolution engines: the buffers are (re)allocated
    for the resolution of the caches handed to ``load_cache_from_feat_map``. The
    caches are double buffered and only the binding addresses are swapped between calls.
    """

    def __init__(self, engine_path, device="cuda", plugin_paths=None, stream=None):
        self.logger = trt.Logger(trt.Logger.ERROR)
        load_trt_plugin_libraries(plugin_paths)
        trt.init_libnvinfer_plugins(self.logger, "")
        assert os.path.exists(engine_path), f"engine {engine_path} must exist!"

        self.device = torch.device(device)
        with torch.cuda.device(self.device):
            with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
                self.engine = runtime.deserialize_cuda_engine(f.read())
            assert self.engine is not None, f"failed to deserialize {engine_path}"
            self.context = self.engine.create_execution_context(
                trt.ExecutionContextAllocationStrategy.USER_MANAGED)
        self.context_memory = None
        self.stream = stream if stream is not None else torch.cuda.Stream(device=self.device)

        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.cache_count = sum(1 for n in names if n.startswith("dec_cache_in_"))
        self.cache_input_names = get_cache_input_names(self.cache_count)
        self.cache_output_names = get_cache_output_names(self.cache_count)
        self.dtypes = {n: TRT_TO_TORCH_DTYPE[self.engine.get_tensor_dtype(n)] for n in names}

        self.dynamic = any(d < 0 for d in self.engine.get_tensor_shape("latent"))
        if self.dynamic:
            min_shape, _, max_shape = self.engine.get_tensor_profile_shape("latent", 0)
            self.min_shape, self.max_shape = tuple(min_shape), tuple(max_shape)
        else:
            self.min_shape = self.max_shape = tuple(self.engine.get_tensor_shape("latent"))

        self.latent = None
        self.pixels = None
        self.cache_in = []
        self.cache_out = []

    @property
    def latent_shape(self):
        return None if self.latent is None else tuple(self.latent.shape)

    @property
    def pixel_shape(self):
        return None if self.pixels is None else tuple(self.pixels.shape)

    def describe(self):
        if self.dynamic:
            return f"dynamic latent {self.min_shape} .. {self.max_shape}"
        return f"static latent {self.min_shape}"

    def supports(self, height, width):
        if height % 8 or width % 8:
            return False
        shape = (*self.min_shape[:3], height // 8, width // 8)
        return all(lo <= d <= hi for d, lo, hi in zip(shape, self.min_shape, self.max_shape))

    def _alloc(self, name, shape):
        shape = tuple(shape)
        if any(d < 0 for d in shape):
            raise RuntimeError(f"TensorRT could not resolve the shape of {name}: {shape}")
        return torch.empty(shape, dtype=self.dtypes[name], device=self.device)

    def _bind_shapes(self, latent_shape, cache_shapes):
        if latent_shape == self.latent_shape and [tuple(b.shape) for b in self.cache_in] == cache_shapes:
            return
        if not self.context.set_input_shape("latent", latent_shape):
            raise ValueError(f"latent {latent_shape} is outside the engine range ({self.describe()}).")
        for name, shape in zip(self.cache_input_names, cache_shapes):
            if not self.context.set_input_shape(name, shape):
                raise ValueError(
                    f"{name} {shape} is outside the engine range. "
                    "The engine was built for a different resolution range or warmup length."
                )
        size = self.context.update_device_memory_size_for_shapes()
        if self.context_memory is None or self.context_memory.numel() < size:
            self.context_memory = None
            self.context_memory = torch.empty(size, dtype=torch.uint8, device=self.device)
        self.context.set_device_memory(self.context_memory.data_ptr(), size)
        self.latent = self.pixels = None
        self.cache_in, self.cache_out = [], []
        self.latent = self._alloc("latent", latent_shape)
        self.pixels = self._alloc("pixels", self.context.get_tensor_shape("pixels"))
        self.cache_in = [self._alloc(n, s) for n, s in zip(self.cache_input_names, cache_shapes)]
        self.cache_out = [self._alloc(n, self.context.get_tensor_shape(n)) for n in self.cache_output_names]
        for name, a, b in zip(self.cache_output_names, self.cache_in, self.cache_out):
            if a.shape != b.shape:
                raise RuntimeError(f"{name} {tuple(b.shape)} differs from its input {tuple(a.shape)}.")

    def load_cache_from_feat_map(self, feat_map, latent_shape):
        """Seed the engine caches from ``vae.model._feat_map`` after the torch warmup."""
        _, tensors = extract_active_decode_cache(feat_map)
        if len(tensors) != self.cache_count:
            raise ValueError(
                f"Engine expects {self.cache_count} caches, torch warmup produced {len(tensors)}."
            )
        self._bind_shapes(tuple(latent_shape), [tuple(t.shape) for t in tensors])
        for buffer, tensor in zip(self.cache_in, tensors):
            buffer.copy_(tensor)

    def decode(self, latent):
        """Decode one latent frame and return the pixels (shape [1, 3, 4, H, W])."""
        if self.latent is None:
            raise RuntimeError("load_cache_from_feat_map must be called before decode.")
        if tuple(latent.shape) != self.latent_shape:
            raise ValueError(f"Expected latent {self.latent_shape}, got {tuple(latent.shape)}.")
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            self.latent.copy_(latent, non_blocking=True)
            self.context.set_tensor_address("latent", self.latent.data_ptr())
            self.context.set_tensor_address("pixels", self.pixels.data_ptr())
            for name, buffer in zip(self.cache_input_names, self.cache_in):
                self.context.set_tensor_address(name, buffer.data_ptr())
            for name, buffer in zip(self.cache_output_names, self.cache_out):
                self.context.set_tensor_address(name, buffer.data_ptr())
            if not self.context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT decoder inference failed.")
        current.wait_stream(self.stream)
        self.cache_in, self.cache_out = self.cache_out, self.cache_in
        return self.pixels.clone()

    def __del__(self):
        for attr in ("context", "context_memory", "engine", "pixels", "latent", "cache_in", "cache_out"):
            if hasattr(self, attr):
                delattr(self, attr)
