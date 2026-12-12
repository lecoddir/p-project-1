"""Write an Nginx http{} include to stdout; inputs are operator settings."""
import argparse
import ipaddress
import os
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"backend"))
from release_service.proxy import configured_origin

def render(origin,sock,cert,key,limit=20,local_http=None,acme_webroot=None):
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
    if acme_webroot is not None:
        if local_http is not None or url.port is not None or not re.fullmatch(r"/[a-zA-Z0-9_/-]+", acme_webroot) or ".." in Path(acme_webroot).parts:
            raise ValueError("invalid_public_ip_site")
        ipaddress.IPv4Address(url.hostname)
        start = template.index("upstream ")
        location = template.index("    if ($http_host")
        # IP clients may omit SNI. Present the IP SAN on the default TLS virtual host.
        template = template[start:template.index("server {", start)] + f"""server {{
    listen 80 default_server;
    server_name {url.hostname};
    access_log off;
    if ($host != "{url.hostname}") {{ return 421; }}
    location ^~ /.well-known/acme-challenge/ {{
        root {acme_webroot};
        default_type text/plain;
        try_files $uri =404;
        limit_except GET {{ deny all; }}
    }}
    location / {{ return 308 {origin}$request_uri; }}
}}
server {{
    listen 443 ssl default_server;
    server_name {url.hostname};
    ssl_certificate {cert};
    ssl_certificate_key {key};
    ssl_protocols TLSv1.2 TLSv1.3;
""" + template[location:]
    return template

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--local-http",type=int)
    p.add_argument("--acme-webroot", help="Public IPv4 HTTP-01 webroot; HTTPS Origin must use the bare IP")
    a=p.parse_args()
    print(render(os.environ["LTM_ORIGIN"],os.environ["LTM_SOCKET"],os.environ["LTM_TLS_CERT"],
                 os.environ["LTM_TLS_KEY"],int(os.getenv("MAX_UPLOAD_MB","20")),a.local_http,a.acme_webroot))
