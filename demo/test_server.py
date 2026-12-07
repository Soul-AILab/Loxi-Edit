"""CPU integration checks; substitutes the model and runs real ffmpeg.
Run: pytest -q demo/test_server.py
"""
import io
from pathlib import Path
import subprocess
import time

from fastapi.testclient import TestClient
from PIL import Image
import demo.server as server


def wait_job(client, job_id):
    for _ in range(400):
        job = client.get(f'/api/jobs/{job_id}').json()
        if job['state'] in ('done', 'error'):
            assert job['state'] == 'done', job
            return job
        time.sleep(.05)
    raise AssertionError('Job timed out')


def test_image_and_two_video_jobs(tmp_path, monkeypatch):
    monkeypatch.setenv('DEMO_SKIP_MODEL', '1')
    monkeypatch.setattr(server, 'DATA', tmp_path)
    real_run = server.run
    class Engine:
        calls = 0
        releases = 0
        def generate(self, image, video, output, progress):
            assert Path(image).name == 'reference.png'
            with Image.open(image) as reference:
                assert reference.size == (120, 160)
                assert reference.getpixel((0, 0)) == (255, 0, 0)
            assert Path(image).exists()
            self.calls += 1
            progress(0, 1)
            real_run(['ffmpeg', '-nostdin', '-y', '-i', video,
                      '-filter_complex', '[0:v]split[a][b];[a][b]hstack=inputs=2[out]',
                      '-map', '[out]', '-c:v', 'libx264', output])
        def release_request(self):
            self.releases += 1
    fake = Engine()
    source = tmp_path / 'source.mp4'
    real_run(['ffmpeg', '-nostdin', '-y', '-f', 'lavfi', '-i', 'color=c=blue:s=320x240:r=15',
              '-t', '1', '-c:v', 'libx264', str(source)])
    with TestClient(server.app) as client:
        for _ in range(100):
            if client.get('/api/health').json()['state'] == 'disabled':
                break
            time.sleep(.02)
        monkeypatch.setattr(server, 'engine', fake)
        server.model_state.update(state='ready', message='Test double')
        assert client.get('/').status_code == 200
        assert client.get('/static/app.js').status_code == 200
        assert client.get('/media/invalid/result.mp4').status_code == 404
        picture = io.BytesIO()
        Image.new('RGB', (120, 160), 'red').save(picture, format='PNG')
        response = client.post('/api/images', files={'image': ('actor.png', picture.getvalue(), 'image/png')})
        assert response.status_code == 200, response.text
        image_id = response.json()['id']
        image_job = wait_job(client, image_id)
        assert client.get(image_job['image_url']).status_code == 200
        for _ in range(2):
            response = client.post('/api/generate', data={'image_id': image_id},
                                   files={'video': ('capture.webm', source.read_bytes(), 'video/webm')})
            assert response.status_code == 200, response.text
            job = wait_job(client, response.json()['id'])
            assert client.get(job['result_url']).status_code == 200
            result = tmp_path / job['id'] / 'result.mp4'
            probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                    '-show_entries', 'stream=width,height,r_frame_rate', '-of', 'csv=p=0', str(result)],
                                   capture_output=True, text=True, check=True).stdout.strip()
            assert probe == '1536,576,24/1', probe
        assert fake.calls == fake.releases == 2
        assert client.get(f'/media/{image_id}/dual.png').status_code == 404
        broken = client.post('/api/images', files={'image': ('bad.png', b'invalid', 'image/png')})
        assert broken.status_code == 400
        assert client.get('/api/health').json()['width'] == 768


def test_startup_checkpoint_argument_reaches_resident_loader(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    selected = tmp_path / 'selected-checkpoint'
    monkeypatch.setenv('DEMO_CKPT_DIR', str(tmp_path / 'environment-checkpoint'))
    monkeypatch.delenv('DEMO_SKIP_MODEL', raising=False)
    monkeypatch.setattr(server, 'CKPT_DIR', None)
    monkeypatch.setattr(server, 'model_state', {'state': 'loading'})
    monkeypatch.setattr(server, 'engine', None)
    captured = {}
    fake_engine = object()
    def load(**kwargs):
        captured.update(kwargs)
        return fake_engine
    original_import = server.importlib.import_module
    def import_module(name, *args, **kwargs):
        if name == 'demo.resident_engine':
            return SimpleNamespace(load=load)
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(server.importlib, 'import_module', import_module)
    def serve(app, **kwargs):
        captured.update(kwargs)
        server.load_engine()
    monkeypatch.setitem(sys.modules, 'uvicorn', SimpleNamespace(run=serve))
    # CLI must override the environment and reach the worker's model loader.
    server.main(['--ckpt_dir', str(selected), '--host', '0.0.0.0', '--port', '7861', '--no-https'])
    assert captured['ckpt_dir'] == str(selected.resolve())
    assert captured['host'] == '0.0.0.0'
    assert captured['port'] == 7861
    assert server.engine is fake_engine
    assert server.model_state['state'] == 'ready'
    assert server.parse_args([]).ckpt_dir == tmp_path / 'environment-checkpoint'
    monkeypatch.delenv('DEMO_CKPT_DIR')
    assert server.parse_args([]).ckpt_dir == server.ROOT / 'Loxi-Edit'
