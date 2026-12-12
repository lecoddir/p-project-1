import argparse
from pathlib import Path
import uvicorn
from .server import create_app


def main():
    p = argparse.ArgumentParser(description="LinkToMap loopback release")
    p.add_argument("--fake", action="store_true", help="offline synthetic provider")
    p.add_argument("--data-directory", type=Path)
    p.add_argument("--port", type=int, default=8821)
    p.add_argument("--tls-cert")
    p.add_argument("--tls-key")
    p.add_argument("--proxy-socket", type=Path)
    args = p.parse_args()
    if args.proxy_socket:
        import os
        from . import proxy
        from .instance import exclusive
        if not os.environ.get("LTM_VOLUME") or args.data_directory is None or args.tls_key or args.tls_cert:
            p.error("proxy requires provisioned volume and explicit data directory")
        origin = proxy.configured_origin(os.environ.get("LTM_ORIGIN", ""))
        with exclusive(args.proxy_socket):
            proxy.serve(args.proxy_socket, origin, args.fake, args.data_directory)
        return
    if not args.fake and not (args.tls_cert and args.tls_key): p.error("HTTPS certificate and key required")
    uvicorn.run(create_app(fake=args.fake, data_directory=args.data_directory),
                host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False,
                ssl_certfile=args.tls_cert,ssl_keyfile=args.tls_key)


if __name__ == "__main__":
    main()
