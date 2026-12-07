"""Bounded HTTPS downloads for untrusted vision inputs."""

import http.client
import ipaddress
import socket
import ssl
import time
from urllib.parse import urlsplit

IMAGE_MAX_BYTES = 20 * 1024 * 1024
VIDEO_MAX_BYTES = 100 * 1024 * 1024
CONNECT_TIMEOUT = 5
READ_TIMEOUT = 10
DOWNLOAD_TIMEOUT = 30


def _public_address(address):
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and (ip.sixtofour or ip.teredo):
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not (ip.is_multicast or ip.is_reserved)


def _resolve_url(url):
    if not isinstance(url, str) or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError("Media input must be a public HTTPS URL")
    parts = urlsplit(url)
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or parts.password is not None or parts.fragment or "\\" in url):
        raise ValueError("Media input must be a public HTTPS URL without credentials or fragments")
    host = parts.hostname.encode("idna").decode("ascii")
    port = parts.port or 443
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not addresses or any(not _public_address(item[4][0]) for item in addresses):
        raise ValueError("Media URLs must resolve exclusively to public IP addresses")
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    return host, port, addresses[0][4][0], target


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, port, address):
        super().__init__(host, port, timeout=CONNECT_TIMEOUT,
                         context=ssl.create_default_context())
        self._address = address

    def connect(self):
        # Connect to the validated IP, retaining the original host for TLS/SNI
        # and certificate verification. Never resolve the hostname a second time.
        sock = socket.create_connection((self._address, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


def download_media(url, max_bytes):
    """Download public HTTPS media without redirects, proxies or unbounded reads."""
    host, port, address, target = _resolve_url(url)
    deadline = time.monotonic() + DOWNLOAD_TIMEOUT
    connection = _PinnedHTTPSConnection(host, port, address)
    try:
        connection.request("GET", target, headers={"Accept-Encoding": "identity"})
        sock = connection.sock
        sock.settimeout(READ_TIMEOUT)
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError("Media server must return HTTP 200; redirects are disabled")
            if response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("Compressed HTTP media responses are not supported")
            length = response.getheader("Content-Length")
            if length is not None and not 0 <= int(length) <= max_bytes:
                raise ValueError("Media response exceeds the download size limit")
            data = bytearray()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Media download exceeded its time limit")
                sock.settimeout(min(READ_TIMEOUT, remaining))
                chunk = response.read1(min(64 * 1024, max_bytes + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise ValueError("Media response exceeds the download size limit")
            return bytes(data)
    finally:
        connection.close()
