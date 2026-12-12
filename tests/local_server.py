"""Owned loopback test process. EOF from the parent requests clean shutdown."""
import socket
import sys
import threading
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"backend"))

import uvicorn
from release_service.server import create_app

data, marker = map(Path, sys.argv[1:3])
app = create_app(fake=True, data_directory=data)
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", access_log=False, proxy_headers=False))
    def stop_on_eof():
        sys.stdin.buffer.read()
        server.should_exit = True
    threading.Thread(target=stop_on_eof, daemon=True).start()
    marker.write_text(str(sock.getsockname()[1]), encoding="ascii")
    server.run(sockets=[sock])
