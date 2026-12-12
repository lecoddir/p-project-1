import importlib.metadata as md
import os
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"backend"))
from release_service import policy, volume, storage
from release_service.proxy import configured_origin
from release_service.linux_guard import delegated_root
policy.require(sys.version_info[:2]==(3,12),"python_312_required")
for lock in (root/"deploy/linux/model-requirements.lock",root/"auth-requirements.txt"):
    for line in lock.read_text().splitlines():
        name,version=line.split("==")
        policy.require(md.version(name)==version,"dependency_mismatch:"+name)
for subtree in (root/"backend", root/"frontend/dist", root/"deploy", root/".venv"):
    for item in (subtree,*subtree.rglob("*")):
        if os.access(item,os.W_OK):
            raise SystemExit("service account can modify release: "+str(item))
configured_origin(os.environ["LTM_ORIGIN"])
volume.validate_mode(False)
store=storage.data_path(os.environ["DATA_DIR"])
policy.require((store/".release-id").read_text("ascii")==storage.MARKER+"/service" and (store/"app.db").is_file(),"wrong_store")
policy.safe_environment(False)
pins=policy.verify_bytes()
policy.verify_profile(pins)
delegated_root()
for name,expected in (("LTM_DAILY_UNITS","20"),("LTM_USER_ACTIVE","1"),("LTM_GLOBAL_ACTIVE","1")):
    policy.require(os.getenv(name,expected)==expected,"unapproved_service_limit:"+name)
from fastapi import HTTPException
from release_service import budget
try:
    budget.settings(False)
except HTTPException:
    print("AI billing disabled: missing, invalid or expired operator pricing.")
else:
    print("Pricing format and expiry passed. Operator approval and provider bounds are external records.")
print("Storage identity, compute files, templates and dependency versions verified.")
