"""Trust only the Unix socket inherited by this single-listener entry point."""
import ipaddress
import os
import re
import socket
import stat
from pathlib import Path
from urllib.parse import urlsplit

from starlette.responses import JSONResponse
from .policy import require


def configured_origin(value):
    u = urlsplit(value)
    require(u.scheme == "https" and u.hostname and not u.username and not u.password and
            re.fullmatch(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", u.hostname) and
            value == "https://" + u.hostname + (f":{u.port}" if u.port and u.port != 443 else ""),
            "invalid_https_origin")
    return u


class SocketOrigin:
    def __init__(self, app, origin, socket_path):
        self.socket_path = str(socket_path)
        self.app, self.origin = app, origin

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = scope["headers"]
        def single(key):
            values = [v.decode("latin1") for k, v in headers if k == key]
            return values[0] if len(values) == 1 else ""
        try:
            if (sum(k == b"origin" for k, _ in headers) > 1 or sum(k == b"x-csrf-token" for k, _ in headers) > 1 or
                    scope.get("client") is not None or scope.get("server") != (self.socket_path, None) or
                    single(b"host") != self.origin.netloc or single(b"x-forwarded-proto") != "https"):
                raise ValueError()
            peer = str(ipaddress.ip_address(single(b"x-real-ip")))
        except ValueError:
            return await JSONResponse({"detail":"승인된 HTTPS 접속이 필요합니다."}, 403,
                                      headers={"Cache-Control":"no-store"})(scope, receive, send)
        safe = dict(scope, scheme="https", client=(peer, 0), server=(self.origin.hostname, self.origin.port or 443))
        safe["headers"] = [(k,v) for k,v in headers if not k.startswith(b"x-forwarded-") and k not in (b"forwarded",b"x-real-ip")]
        async def private_send(message):
            if message["type"] == "http.response.start" and safe["path"].startswith("/api/"):
                fields = [(k,v) for k,v in message["headers"] if k != b"cache-control"]
                message = dict(message, headers=fields + [(b"cache-control",b"no-store")])
            await send(message)
        return await self.app(safe, receive, private_send)


def serve(path, origin, fake, data):
    import uvicorn
    from .server import create_app
    from . import linux_guard
    path = Path(path)
    parent = path.parent
    require(os.name == "posix" and os.geteuid() != 0 and path == path.resolve() and
            parent.stat().st_uid == os.getuid() and (parent.stat().st_mode & 0o027) == 0,
            "unsafe_socket_directory")
    app = create_app(fake=fake, data_directory=data, proxy_origin=origin)
    linux_guard.install()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        if path.exists():
            require(stat.S_ISSOCK(path.lstat().st_mode) and path.stat().st_uid == os.getuid(), "foreign_socket")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as check:
                try: check.connect(str(path))
                except ConnectionRefusedError: path.unlink()
                else: raise RuntimeError("active_socket")
        sock.bind(str(path))
        os.chmod(path, 0o660)
        sock.listen(128)
        try:
            server = uvicorn.Server(uvicorn.Config(SocketOrigin(app, origin, path),proxy_headers=False,access_log=False))
            server.run(sockets=[sock])
            require(server.started, "service_start_failed")
        finally:
            path.unlink(missing_ok=True)
