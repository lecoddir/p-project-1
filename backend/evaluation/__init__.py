"""Input-only replay and independent post-prediction scoring (2-A)."""
from pathlib import Path as _Path

_backend = _Path(__file__).resolve().parents[1]
if _backend.parent.name == "inference" and _backend.parent.parent.name == "20261205_222055_5b2_parser":
    import sys as _sys
    _sys.dont_write_bytecode = True
    from .inference_boundary import install as _install
    _install(_backend)
