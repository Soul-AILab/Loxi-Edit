"""Local Loxi-Edit web service. Start with: python -m demo.server"""
import argparse
import importlib
import logging
import os
from pathlib import Path
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

# Set before torch is imported by the resident worker.
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
os.environ['USE_TRT_ENCODER'] = '0'
os.environ['USE_TRT_DECODER'] = '0'
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

DATA = Path(os.environ.get('DEMO_DATA_DIR', str(ROOT / 'demo/runtime'))).resolve()
DATA.mkdir(parents=True, exist_ok=True)
MAX_VIDEO_SECONDS = 5 * 60
MAX_VIDEO_UPLOAD_BYTES = 512 * 1024 * 1024
logger = logging.getLogger('loxi-demo')
jobs = {}
lock = threading.Lock()
gpu_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='loxi-gpu')
gpu_slots = threading.BoundedSemaphore(4)
engine = None
CKPT_DIR = None
model_state = {'state': 'loading', 'message': '模型正在加载，首次推理时编译'}


def update(job_id, **values):
    with lock:
        jobs[job_id].update(values)


def new_job(kind):
    job_id = uuid.uuid4().hex
    (DATA / job_id).mkdir()
    with lock:
        jobs[job_id] = {'id': job_id, 'kind': kind, 'state': 'queued', 'message': '等待处理'}
    return job_id


def run(command, timeout=600):
    result = subprocess.run([str(v) for v in command], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        logger.error('External process failed: %s', result.stderr[-3000:])
        raise RuntimeError('外部处理失败，请查看服务端日志')


def load_engine():
    global engine
    try:
        if os.environ.get('DEMO_SKIP_MODEL') == '1':
            model_state.update(state='disabled', message='模型加载已禁用（接口检查模式）')
            return
        engine = importlib.import_module('demo.resident_engine').load(ckpt_dir=CKPT_DIR)
        model_state.update(state='ready', message='模型已常驻 · 首次推理将完成编译')
    except Exception as error:
        logger.exception('Model initialization failed')
        model_state.update(state='error', message=f'模型加载失败：{error}；请检查推理环境后重启服务')


@asynccontextmanager
async def lifespan(app):
    gpu_pool.submit(load_engine)
    yield
    gpu_pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title='Loxi-Edit Demo', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=ROOT / 'demo/static'), name='static')


@app.get('/')
def index():
    return FileResponse(ROOT / 'demo/static/index.html')


@app.get('/api/health')
def health():
    return {**model_state, 'width': 768, 'height': 576, 'fps': 24}


@app.get('/api/jobs/{job_id}')
def get_job(job_id: str):
    with lock:
        if job_id not in jobs:
            raise HTTPException(404, '任务不存在或服务已重启')
        return dict(jobs[job_id])


@app.get('/media/{job_id}/{filename}')
def media(job_id: str, filename: str):
    if len(job_id) != 32 or any(c not in '0123456789abcdef' for c in job_id):
        raise HTTPException(404)
    if filename not in {'reference.png', 'input.mp4', 'result.mp4'}:
        raise HTTPException(404)
    path = DATA / job_id / filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path)


async def save_upload(upload, path, limit):
    total = 0
    try:
        with path.open('wb') as target:
            while chunk := await upload.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, '上传文件过大')
                target.write(chunk)
        if total == 0:
            raise HTTPException(400, '文件为空')
    finally:
        await upload.close()


@app.post('/api/images')
async def upload_image(image: UploadFile = File(...)):
    job_id = new_job('image')
    folder = DATA / job_id
    try:
        await save_upload(image, folder / 'upload', 25 * 1024 * 1024)
        # Local validation and orientation correction only; this is the reference
        # image fed directly into the inference entry point.
        def normalize():
            with Image.open(folder / 'upload') as source:
                if source.width * source.height > 40_000_000:
                    raise ValueError('图片不能超过 4000 万像素')
                ImageOps.exif_transpose(source).convert('RGB').save(folder / 'reference.png')
        await run_in_threadpool(normalize)
        update(job_id, state='done', message='参考角色图片已就绪',
               image_url=f'/media/{job_id}/reference.png')
        return {'id': job_id}
    except HTTPException:
        update(job_id, state='error', message='上传失败')
        raise
    except Exception:
        logger.exception('Invalid reference image: %s', job_id)
        update(job_id, state='error', message='图片无法读取或尺寸过大')
        raise HTTPException(400, '图片无法读取或尺寸过大')
    finally:
        (folder / 'upload').unlink(missing_ok=True)


def infer(job_id, image_id):
    try:
        if engine is None:
            raise RuntimeError('模型未就绪，请查看服务状态')
        folder = DATA / job_id
        update(job_id, state='processing', message='正在转换录制视频为 768×576 / 24 fps')
        run(['ffmpeg', '-nostdin', '-y', '-i', folder / 'recording', '-t', str(MAX_VIDEO_SECONDS), '-an',
             '-vf', 'scale=768:576:force_original_aspect_ratio=increase,crop=768:576,setsar=1,fps=24',
             '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', folder / 'input.mp4'])
        update(job_id, input_url=f'/media/{job_id}/input.mp4', message='正在推理（首次编译耗时较长）')
        def progress(current, total):
            update(job_id, message=f'正在生成 {current + 1} / {total}', progress=round(current / total * 100))
        try:
            engine.generate(str(DATA / image_id / 'reference.png'), str(folder / 'input.mp4'), str(folder / 'raw.mp4'), progress)
        finally:
            engine.release_request()
        update(job_id, message='正在封装对比视频', progress=99)
        # The inference engine already concatenates driving and generated video.
        run(['ffmpeg', '-nostdin', '-y', '-i', folder / 'raw.mp4', '-an', '-c:v', 'libx264',
             '-pix_fmt', 'yuv420p', '-movflags', '+faststart', folder / 'result.mp4'])
        update(job_id, state='done', message='生成完成 · 左侧为采集视频，右侧为生成视频',
               progress=100, result_url=f'/media/{job_id}/result.mp4')
        model_state.update(message='模型已常驻 · 后续任务复用编译缓存')
    except Exception as error:
        logger.exception('Inference failed: %s', job_id)
        update(job_id, state='error', message=f'生成失败：{error}')
    finally:
        (DATA / job_id / 'recording').unlink(missing_ok=True)
        (DATA / job_id / 'raw.mp4').unlink(missing_ok=True)
        gpu_slots.release()


@app.post('/api/generate')
async def generate(image_id: str = Form(...), video: UploadFile = File(...)):
    image_job = get_job(image_id)
    if image_job['kind'] != 'image' or image_job['state'] != 'done':
        raise HTTPException(400, '请先上传参考角色图片')
    if model_state['state'] in {'error', 'disabled'}:
        raise HTTPException(503, model_state['message'])
    if not gpu_slots.acquire(blocking=False):
        raise HTTPException(429, '推理队列已满，请稍后重试')
    job_id = new_job('video')
    try:
        await save_upload(video, DATA / job_id / 'recording', MAX_VIDEO_UPLOAD_BYTES)
    except BaseException:
        gpu_slots.release()
        update(job_id, state='error', message='上传失败')
        raise
    gpu_pool.submit(infer, job_id, image_id)
    return {'id': job_id}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Loxi-Edit local web demo')
    parser.add_argument(
        '--ckpt_dir', type=Path,
        default=Path(os.environ.get('DEMO_CKPT_DIR', str(ROOT / 'Loxi-Edit'))),
        help='Checkpoint directory (default: DEMO_CKPT_DIR or ./Loxi-Edit)',
    )
    parser.add_argument('--host', default=os.environ.get('DEMO_HOST', '0.0.0.0'),
                        help='Listen address; use 0.0.0.0 for access from other machines')
    parser.add_argument('--port', type=int, default=int(os.environ.get('DEMO_PORT', '7860')),
                        help='Listen port (default: 7860)')
    parser.add_argument('--https', action=argparse.BooleanOptionalAction, default=True,
                        help='Use HTTPS (default); reuse existing certificates or generate once')
    parser.add_argument('--cert-host', action='append', default=[],
                        help='Additional IP/domain for an automatically generated certificate (repeatable)')
    parser.add_argument('--ssl-certfile', '--ssl_certfile', type=Path,
                        default=os.environ.get('DEMO_SSL_CERTFILE') or os.environ.get('RV2V_SSL_CERTFILE'),
                        help='Existing HTTPS certificate file (PEM)')
    parser.add_argument('--ssl-keyfile', '--ssl_keyfile', type=Path,
                        default=os.environ.get('DEMO_SSL_KEYFILE') or os.environ.get('RV2V_SSL_KEYFILE'),
                        help='Existing HTTPS private key file (PEM)')
    args = parser.parse_args(argv)
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error('--ssl-certfile and --ssl-keyfile must be provided together')
    if not args.https and args.ssl_certfile:
        parser.error('Certificate options cannot be combined with --no-https')
    for name in ('ssl_certfile', 'ssl_keyfile'):
        path = getattr(args, name)
        if path is not None:
            path = Path(path).expanduser().resolve()
            if not path.is_file():
                parser.error(f'{name}: file does not exist: {path}')
            setattr(args, name, path)
    return args


def main(argv=None):
    global CKPT_DIR
    args = parse_args(argv)
    CKPT_DIR = str(args.ckpt_dir.expanduser().resolve())
    import uvicorn
    options = {'host': args.host, 'port': args.port}
    if args.https:
        if args.ssl_certfile:
            cert, key = args.ssl_certfile, args.ssl_keyfile
        else:
            from demo.tls import ensure_certificate
            cert, key = ensure_certificate(DATA, args.host, args.cert_host)
        options.update(ssl_certfile=str(cert), ssl_keyfile=str(key))
    uvicorn.run(app, **options)


if __name__ == '__main__':
    main()
