import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from types import SimpleNamespace
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"backend"))
for key in list(os.environ):
    if any(x in key for x in ("API_KEY","AUTH_TOKEN","OPENAI","ANTHROPIC","GROQ")):os.environ.pop(key)
from release_service import policy
with tempfile.TemporaryDirectory() as tmp:
    os.environ["DATA_DIR"]=tmp
    policy.safe_environment(True)
    pins=policy.verify_bytes()
    templates=policy.verify_profile(pins)
    from app.graph_engines.proposed.retrieval import LocalE5
    e5=LocalE5()
    turn=SimpleNamespace(question="합성 온도 표를 확인합니다.",answer="기준값은 18입니다.",turn_id="T01")
    vectors=e5.vectors(e5.chunks(turn,"query")).tolist()
    from release_service.accounts import HASH
    import secrets
    sample=secrets.token_urlsafe(22)
    hashed=HASH.hash(sample)
    assert hashed.startswith("$argon2id$") and HASH.verify(hashed,sample)
    data=dict(system=platform.system(),kernel=platform.release(),architecture=platform.machine(),python=sys.version.split()[0],
              cpu_count=os.cpu_count(),assets=pins["assets"],compute=pins["compute_sha256"],prompts=templates,
              synthetic_vectors=vectors,argon2id_verified=True)
    if sys.platform=="linux":
        info=Path("/proc/cpuinfo").read_text().split("\n\n")[0]
        data.update(cpu={l.split(":")[0].strip():l.split(":",1)[1].strip() for l in info.splitlines() if l.startswith(("model name","flags"))},
                    meminfo=[x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith(("MemAvailable","MemTotal"))],
                    disk_available_bytes=shutil.disk_usage(tmp).free)
    Path(sys.argv[1]).write_text(json.dumps(data,indent=2),"utf-8")
