"""Operator-supplied storage identity. Production initialization is a separate action."""
import os
from pathlib import Path
import subprocess
from uuid import UUID
from .policy import require


def base_directory():
    base = Path(os.environ["LTM_VOLUME"])
    require(base.is_absolute() and base.resolve(strict=True) == base and base.is_dir(), "invalid_volume")
    identity = str(UUID(os.environ["LTM_VOLUME_ID"]))
    mark = base / ".linktomap-volume"
    require(mark.is_file() and mark == mark.resolve() and mark.read_text("ascii").strip() == identity, "wrong_volume")
    if os.environ.get("LTM_VOLUME_MODE") == "synthetic":
        require(base.stat().st_uid == os.getuid() and base.stat().st_mode & 0o077 == 0, "unsafe_synthetic_volume")
    else:
        require(os.environ.get("LTM_VOLUME_MODE") == "service" and base.is_mount(), "missing_data_mount")
        fsid = subprocess.check_output(["/usr/bin/findmnt","-n","-o","UUID","--mountpoint",str(base)], text=True).strip()
        require(fsid == identity, "wrong_filesystem_uuid")
    return base


def validate_mode(fake):
    require(os.environ.get("LTM_VOLUME_MODE") == ("synthetic" if fake else "service"), "volume_mode_mismatch")
