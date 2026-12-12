"""Exec the fixed loopback entry point; never inherit credentials for offline runs."""
import argparse
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    p.add_argument("--port", type=int, default=8821)
    args, _ = p.parse_known_args()
    if args.fake:
        for name in list(os.environ):
            if any(word in name.upper() for word in ("API_KEY","AUTH_TOKEN","ANTHROPIC","GROQ")):
                os.environ.pop(name)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    backend = Path(__file__).resolve().parent/"backend"
    os.chdir(backend)
    sys.path.insert(0,str(backend))
    from release_service.__main__ import main as serve
    serve()


if __name__ == "__main__":
    main()
