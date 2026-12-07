"""Resident adapter for the repository's actual eval_loxi_edit.py entry point.

Separate its top-level initialization, input preparation and one generation pass
without modifying the source file. This keeps the model and sampling logic in
one place while allowing new inputs to reuse loaded models and compiled graphs.
"""
import ast
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
ENTRY_POINT = ROOT / 'eval_loxi_edit.py'
INPUT_NAMES = {'image', 'cond_image', 'ref_latent', 'video_path', 'fps', 'cond_images'}


def build_program(source, filename):
    """Partition the known CLI layout; fail clearly if its structure changes."""
    tree = ast.parse(source, filename=filename)
    loops = [node for node in tree.body if isinstance(node, ast.While)]
    if len(loops) != 1 or not isinstance(loops[0].test, ast.Constant) or loops[0].test.value is not True:
        raise RuntimeError('eval_loxi_edit.py must have one top-level while True generation loop')
    loop = loops[0]
    if tree.body[-1] is not loop:
        raise RuntimeError('Unexpected statements after the inference loop')
    initialization, inputs = [], []
    for node in tree.body[:-1]:
        names = {target.id for target in node.targets if isinstance(target, ast.Name)} if isinstance(node, ast.Assign) else set()
        if names == {'args'}:
            continue  # Inject fixed serving arguments instead of parsing server argv.
        if names & INPUT_NAMES:
            if len(names) != 1:
                raise RuntimeError('Unexpected input assignment in eval_loxi_edit.py')
            inputs.append(node)
        else:
            initialization.append(node)
    found = {node.targets[0].id for node in inputs}
    if found != INPUT_NAMES:
        raise RuntimeError(f'Unexpected inference inputs: {found}')
    body = list(loop.body)
    tail = body[-1]
    if not (isinstance(tail, ast.If) and isinstance(tail.test, ast.Attribute)
            and isinstance(tail.test.value, ast.Name) and tail.test.value.id == 'args'
            and tail.test.attr == 'once' and len(tail.body) == 1 and isinstance(tail.body[0], ast.Break)):
        raise RuntimeError('Expected args.once termination at end of inference loop')
    body.pop()  # A serving request always executes exactly one pass.
    chunks = [node for node in body if isinstance(node, ast.For)
              and isinstance(node.target, ast.Name) and node.target.id == 'chunk_id']
    if len(chunks) != 1:
        raise RuntimeError('Expected one chunk generation loop')
    chunks[0].body[:0] = ast.parse('if progress:\n    progress(chunk_id, n_chunks)').body

    class StoreDecodedOnCPU(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if (isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == 'gen_video_list' and node.func.attr == 'append'
                    and len(node.args) == 1 and isinstance(node.args[0], ast.Name)
                    and node.args[0].id == 'decoded_latent'):
                node.args[0] = ast.Call(func=ast.Attribute(value=node.args[0], attr='cpu', ctx=ast.Load()), args=[], keywords=[])
            return node

    result = []
    for nodes in (initialization, inputs, body):
        module = ast.Module(body=nodes, type_ignores=[])
        if nodes is body:
            module = StoreDecodedOnCPU().visit(module)
        result.append(compile(ast.fix_missing_locations(module), filename, 'exec'))
    return tuple(result)


class LoxiEditEngine:
    def __init__(self, ckpt_dir=None):
        os.environ['USE_TRT_ENCODER'] = '0'
        os.environ['USE_TRT_DECODER'] = '0'
        initialize, self.prepare, self.infer_once = build_program(ENTRY_POINT.read_text(), str(ENTRY_POINT))
        self.runtime = ModuleType('demo._loxi_runtime')
        self.runtime.__file__ = str(ENTRY_POINT)
        self.runtime.args = SimpleNamespace(
            ckpt_dir=str(Path(ckpt_dir if ckpt_dir is not None else os.environ.get('DEMO_CKPT_DIR', str(ROOT / 'Loxi-Edit'))).expanduser().resolve()),
            height=576, width=768, mxfp8=True, fuse_qkv=True,
            once=True, max_chunks=None, dura_print=False,
            image=None, video=None, output=None,
        )
        sys.modules[self.runtime.__name__] = self.runtime
        try:
            # Preserve the entry point's dependency order: torch must load its
            # shared libraries before importing the MXFP8 CUDA extension.
            exec(initialize, self.runtime.__dict__)
        except BaseException:
            sys.modules.pop(self.runtime.__name__, None)
            raise
        self.persistent_names = set(self.runtime.__dict__)

    def generate(self, image_path, video_path, output_path, progress=None):
        runtime = self.runtime
        runtime.args.image = str(image_path)
        runtime.args.video = str(video_path)
        runtime.args.output = str(output_path)
        with runtime.torch.no_grad():
            runtime.torch.manual_seed(43)
            runtime.vae.model.clear_cache()
            for timestep in runtime.kv_cache.values():
                for layer in timestep.values():
                    for tensor in layer.values():
                        tensor.zero_()
            exec(self.prepare, runtime.__dict__)
            if runtime.cond_images.shape[2] < 5:
                raise ValueError('录制视频至少需要 5 帧')
            runtime.progress = progress
            exec(self.infer_once, runtime.__dict__)

    def release_request(self):
        runtime = self.runtime
        runtime.vae.model.clear_cache()
        image = runtime.__dict__.get('image')
        if image is not None:
            image.close()
        for name in set(runtime.__dict__) - self.persistent_names:
            runtime.__dict__.pop(name, None)
        runtime.args.image = runtime.args.video = runtime.args.output = None


def load(ckpt_dir=None):
    """Called once on the single GPU worker, never for individual requests."""
    return LoxiEditEngine(ckpt_dir=ckpt_dir)
