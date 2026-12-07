"""Local HTTPS certificate setup; reuse existing files or create once on startup."""
import ipaddress
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent


def _validate(cert, key):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(cert), str(key))
    return cert.resolve(), key.resolve()


def ensure_certificate(data_dir, host, extra_hosts=()):
    directory = Path(data_dir) / 'tls'
    cert, key = directory / 'cert.pem', directory / 'key.pem'
    if cert.is_file() and key.is_file():
        return _validate(cert, key)
    # Reuse the original application's certificate when it is available on the
    # deployment machine; do not copy or print its private key.
    for base in (ROOT / 'rv2v_web', ROOT):
        for folder in ('runtime/tls', 'runtime/https', 'runtime', 'certs', '.certs', 'ssl', ''):
            for cert_name, key_name in (('cert.pem', 'key.pem'), ('server.crt', 'server.key'),
                                        ('server.pem', 'server-key.pem'), ('cert.crt', 'cert.key')):
                previous_cert, previous_key = base / folder / cert_name, base / folder / key_name
                if previous_cert.is_file() and previous_key.is_file():
                    return _validate(previous_cert, previous_key)
    if not shutil.which('openssl'):
        raise RuntimeError('Automatic HTTPS needs openssl; install it or supply --ssl-certfile and --ssl-keyfile')
    names = {'localhost', '127.0.0.1', '::1', socket.gethostname()}
    if host not in ('0.0.0.0', '::'):
        names.add(host)
    names.update(extra_hosts)
    for name in (socket.gethostname(), socket.getfqdn()):
        if name:
            names.add(name)
            try:
                names.update(item[4][0].split('%')[0] for item in socket.getaddrinfo(name, None))
            except OSError:
                pass
    san = []
    for name in sorted(names):
        try:
            san.append(f'IP:{ipaddress.ip_address(name)}')
        except ValueError:
            if not name or any(char not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-' for char in name):
                raise ValueError(f'Invalid certificate hostname: {name!r}')
            san.append(f'DNS:{name}')
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        temporary_cert, temporary_key = Path(temporary) / 'cert.pem', Path(temporary) / 'key.pem'
        result = subprocess.run([
            'openssl', 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-days', '365',
            '-keyout', str(temporary_key), '-out', str(temporary_cert),
            '-subj', '/CN=Loxi-Edit Demo', '-addext', 'subjectAltName=' + ','.join(san),
        ], capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError('HTTPS certificate generation failed: ' + result.stderr[-500:])
        _validate(temporary_cert, temporary_key)
        temporary_key.chmod(0o600)
        temporary_key.replace(key)
        temporary_cert.replace(cert)
    return _validate(cert, key)
