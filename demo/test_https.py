"""Check automatic HTTPS and a real TLS connection without GPU models."""
import json
import os
import socket
import ssl
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler, HTTPSHandler

import pytest
from demo import server, tls


def test_https_default_and_existing_certificate_pair(tmp_path, monkeypatch):
    for name in ('DEMO_SSL_CERTFILE', 'DEMO_SSL_KEYFILE', 'RV2V_SSL_CERTFILE', 'RV2V_SSL_KEYFILE'):
        monkeypatch.delenv(name, raising=False)
    assert server.parse_args([]).https is True
    assert server.parse_args(['--no-https']).https is False
    cert, key = tmp_path / 'cert.pem', tmp_path / 'key.pem'
    cert.touch()
    key.touch()
    with pytest.raises(SystemExit):
        server.parse_args(['--ssl-certfile', str(cert)])
    monkeypatch.setenv('RV2V_SSL_CERTFILE', str(cert))
    monkeypatch.setenv('RV2V_SSL_KEYFILE', str(key))
    args = server.parse_args([])
    assert args.ssl_certfile == cert
    assert args.ssl_keyfile == key
    with pytest.raises(SystemExit):
        server.parse_args(['--no-https'])


def test_real_automatic_https_health_endpoint(tmp_path, monkeypatch):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    data_dir = tmp_path / 'runtime'
    environment = dict(os.environ, DEMO_SKIP_MODEL='1', DEMO_DATA_DIR=str(data_dir))
    for name in ('DEMO_SSL_CERTFILE', 'DEMO_SSL_KEYFILE', 'RV2V_SSL_CERTFILE', 'RV2V_SSL_KEYFILE'):
        environment.pop(name, None)
    log = tmp_path / 'server.log'
    with log.open('w') as output:
        # No HTTPS or certificate flags: plain module startup enables TLS.
        process = subprocess.Popen([
            sys.executable, '-m', 'demo.server', '--ckpt_dir', str(tmp_path / 'weights'),
            '--host', '127.0.0.1', '--port', str(port),
        ], env=environment, cwd=server.ROOT, stdout=output, stderr=subprocess.STDOUT)
        try:
            cert, key = data_dir / 'tls/cert.pem', data_dir / 'tls/key.pem'
            for _ in range(150):
                assert process.poll() is None, log.read_text()
                if cert.is_file():
                    context = ssl.create_default_context(cafile=str(cert))
                    # Bypass machine-wide proxies for this loopback TLS check.
                    opener = build_opener(ProxyHandler({}), HTTPSHandler(context=context))
                    try:
                        with opener.open(f'https://127.0.0.1:{port}/api/health', timeout=.3) as response:
                            data = json.load(response)
                        if data['state'] == 'disabled':
                            break
                    except OSError:
                        pass
                time.sleep(.05)
            else:
                raise AssertionError('HTTPS server did not become ready: ' + log.read_text())
            assert data['width'] == 768
            assert data['fps'] == 24
            before = (cert.read_bytes(), key.read_bytes())
            assert tls.ensure_certificate(data_dir, '127.0.0.1') == (cert, key)
            assert (cert.read_bytes(), key.read_bytes()) == before
            assert key.stat().st_mode & 0o777 == 0o600
            # Reuse the original application's certificate without copying its key.
            legacy_root = tmp_path / 'legacy-project'
            legacy = legacy_root / 'rv2v_web/certs'
            legacy.mkdir(parents=True)
            old_cert, old_key = legacy / 'cert.pem', legacy / 'key.pem'
            old_cert.write_bytes(cert.read_bytes())
            old_key.write_bytes(key.read_bytes())
            monkeypatch.setattr(tls, 'ROOT', legacy_root)
            fresh_data = tmp_path / 'new-demo-runtime'
            assert tls.ensure_certificate(fresh_data, '127.0.0.1') == (old_cert, old_key)
            assert not fresh_data.exists()
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
