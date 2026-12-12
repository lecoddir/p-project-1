"""Install the two byte-pinned E5 files used by the LinkToMap release."""
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
BASE = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REVISION}"
FILES = {
    "onnx/model_qint8_avx512_vnni.onnx": (118346824, "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88"),
    "tokenizer.json": (17082730, "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
}


def verify(path, length, expected):
    with path.open("rb") as source:
        if path.stat().st_size != length or hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"E5 asset check failed: {path.name}")


def install(directory):
    for name, (length, expected) in FILES.items():
        target = directory / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                staged = Path(output.name)
            try:
                with urlopen(f"{BASE}/{name}", timeout=90) as response, staged.open("wb") as output:
                    for block in iter(lambda: response.read(1024 * 1024), b""):
                        output.write(block)
                        if output.tell() > length:
                            raise ValueError(f"Unexpected asset size: {name}")
                verify(staged, length, expected)
                try:
                    os.link(staged, target)
                except FileExistsError:
                    pass
            finally:
                staged.unlink(missing_ok=True)
        verify(target, length, expected)
        print(f"{expected}  {name}")


if __name__ == "__main__":
    default = Path(__file__).resolve().parents[1] / "backend/models/intfloat__multilingual-e5-small"
    install(Path(sys.argv[1]) if len(sys.argv) == 2 else default)
