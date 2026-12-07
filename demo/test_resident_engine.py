"""Exercise entry-point partitioning and resident lifecycle without CUDA."""
from pathlib import Path
import sys
from types import ModuleType

import pytest
from demo import resident_engine as adapter


def test_actual_entry_point_can_be_partitioned():
    initialize, prepare, once = adapter.build_program(adapter.ENTRY_POINT.read_text(), str(adapter.ENTRY_POINT))
    assert 'wan.modules.model_loxiedit' in initialize.co_names
    assert 'from_pretrained' in initialize.co_names
    assert 'torch' in initialize.co_names
    assert 'compile' in initialize.co_names
    assert 'cond_images' in prepare.co_names
    assert 'export_to_video' in once.co_names
    assert 'from_pretrained' not in once.co_names
    assert 'compile' not in once.co_names


STUB_ENTRY = '''
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
initializations = 1
class Tensor:
    def __init__(self):
        self.resets = 0
        self.offloads = 0
    def zero_(self):
        self.resets += 1
    def cpu(self):
        self.offloads += 1
        return self
class Torch:
    no_grad = staticmethod(nullcontext)
    def manual_seed(self, seed):
        self.seed = seed
class VAE:
    def __init__(self):
        self.model = self
        self.resets = 0
    def clear_cache(self):
        self.resets += 1
class Image:
    def __init__(self, path):
        self.path = path
        self.closed = False
    def close(self):
        self.closed = True
torch = Torch()
vae = VAE()
kv_cache = {0: {0: {'k': Tensor(), 'v': Tensor()}}}
args = parse_args()
image = Image(args.image)
cond_image = image.path
ref_latent = cond_image
video_path = args.video
fps = 24
cond_images = SimpleNamespace(shape=(1, 3, 9, 576, 768))
while True:
    n_chunks = 2
    gen_video_list = []
    for chunk_id in range(n_chunks):
        decoded_latent = Tensor()
        gen_video_list.append(decoded_latent)
    if ref_latent == 'invalid':
        raise ValueError('bad input')
    Path(args.output).write_text(ref_latent + ':' + video_path)
    if args.once:
        break
'''


def test_resident_reuse_new_inputs_and_cleanup(tmp_path, monkeypatch):
    entry = tmp_path / 'entry.py'
    entry.write_text(STUB_ENTRY)
    monkeypatch.setattr(adapter, 'ENTRY_POINT', entry)
    # The adapter must let the entry point import its dependencies in order,
    # rather than importing a CUDA extension before executing the entry point.
    monkeypatch.setitem(sys.modules, 'lightx2v_kernel', None)
    monkeypatch.setitem(sys.modules, 'lightx2v_kernel.gemm', None)
    # Ensure the module registration performed by the adapter is restored too.
    monkeypatch.setitem(sys.modules, 'demo._loxi_runtime', ModuleType('placeholder'))
    custom_ckpt = tmp_path / 'custom-checkpoint'
    engine = adapter.load(ckpt_dir=custom_ckpt)
    runtime = engine.runtime
    assert runtime.args.mxfp8 is True and runtime.args.fuse_qkv is True
    assert (runtime.args.height, runtime.args.width) == (576, 768)
    assert Path(runtime.args.ckpt_dir) == custom_ckpt.resolve()
    model = runtime.vae
    cache = runtime.kv_cache[0][0]['k']
    progress = []
    for name in ('actor-a', 'actor-b'):
        result = tmp_path / (name + '.txt')
        engine.generate(name, name + '.mp4', result, lambda current, total: progress.append((current, total)))
        assert result.read_text() == name + ':' + name + '.mp4'
        assert all(frame.offloads == 1 for frame in runtime.gen_video_list)
        image = runtime.image
        engine.release_request()
        assert image.closed
        assert 'cond_images' not in runtime.__dict__
        assert 'gen_video_list' not in runtime.__dict__
        assert runtime.vae is model
    assert runtime.initializations == 1
    assert cache.resets == 2
    assert runtime.vae.resets == 4
    assert progress == [(0, 2), (1, 2)] * 2
    with pytest.raises(ValueError, match='bad input'):
        try:
            engine.generate('invalid', 'broken.mp4', tmp_path / 'broken.txt')
        finally:
            engine.release_request()
    engine.generate('recovered', 'video.mp4', tmp_path / 'recovered.txt')
    engine.release_request()
    assert (tmp_path / 'recovered.txt').read_text() == 'recovered:video.mp4'
