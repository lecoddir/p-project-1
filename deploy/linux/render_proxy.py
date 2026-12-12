"""Write an Nginx http{} include to stdout; inputs are operator settings."""
import argparse
import os
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"backend"))
from release_service.proxy import configured_origin

def render(origin,sock,cert,key,limit=20,local_http=None):
    url=configured_origin(origin)
    if not all(re.fullmatch(r"/[a-zA-Z0-9_./-]+",str(p)) and ".." not in Path(p).parts for p in (sock,cert,key)):
        raise ValueError("invalid_nginx_path")
    if not 1<=limit<=64:raise ValueError("invalid_upload_limit")
    if local_http is not None and not 1024<=local_http<=65535:raise ValueError("invalid_local_port")
    addr="127.0.0.1:" if local_http is not None else ""
    values=dict(NAME=url.hostname,AUTHORITY=url.netloc,SOCKET=sock,CERT=cert,KEY=key,
                HTTP=addr+str(local_http or 80),HTTPS=addr+str(url.port or 443),LIMIT=limit*1024+64)
    template=(Path(__file__).resolve().parents[1]/"nginx/linktomap.conf.example").read_text()
    for k,v in values.items():template=template.replace("@"+k+"@",str(v))
    return template

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--local-http",type=int)
    a=p.parse_args()
    print(render(os.environ["LTM_ORIGIN"],os.environ["LTM_SOCKET"],os.environ["LTM_TLS_CERT"],
                 os.environ["LTM_TLS_KEY"],int(os.getenv("MAX_UPLOAD_MB","20")),a.local_http))
