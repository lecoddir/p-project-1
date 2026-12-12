"""Loopback acceptance tests. All users and all content are created within this run."""
from collections import Counter
from contextlib import contextmanager,closing
from datetime import datetime,timedelta,timezone
from http.cookies import SimpleCookie
from http.client import HTTPConnection
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT.parents[1]/"service_data"/"8b3"/("test-"+uuid.uuid4().hex)
ENV={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ("API_KEY","AUTH_TOKEN","OPENAI","ANTHROPIC","GROQ","LTM_"))}
INVITE=secrets.token_urlsafe(40)
PW=secrets.token_urlsafe(22)
ENV.update(LTM_INVITE=INVITE,PYTHONDONTWRITEBYTECODE="1",PYTHONIOENCODING="utf-8",
    LTM_SERVICE_PRICES=json.dumps(dict(model="gpt-6-luna",input=2,output=5,cached=1,input_ceiling=128000,
    cap=1000000000,expires=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat(),synthetic=True)))
results=[]
requests=[]
def fake_count():
    marker=DATA/"synthetic-calls.txt"
    return len(marker.read_bytes().splitlines()) if marker.exists() else 0

port=None
def check(name,value):
    results.append({"check":name,"passed":bool(value)})
    if not value: raise AssertionError(name)
def conn():
    c=sqlite3.connect(DATA/"app.db");c.row_factory=sqlite3.Row
    return c
def digest():
    with closing(conn()) as c: return hashlib.sha256("\n".join(c.iterdump()).encode()).hexdigest()
class Client:
    def __init__(self):
        self.jar={}
        self.csrf=""
        self.user=None
    def call(self,method,url,body=None,raw=None,headers=None):
        before=fake_count()
        base=f"http://127.0.0.1:{port}"
        h={"Origin":base,"X-CSRF-Token":self.csrf,"Cookie":"; ".join(f"{k}={v}" for k,v in self.jar.items())}
        if body is not None: raw=json.dumps(body,ensure_ascii=False).encode();h["Content-Type"]="application/json"
        h.update(headers or {})
        http=HTTPConnection("127.0.0.1",port,timeout=135)
        try:
            http.request(method,url,body=raw,headers=h)
            r=http.getresponse()
            for k,v in r.getheaders():
                if k.lower()=="set-cookie":
                    cookie=SimpleCookie(v)
                    for n,c in cookie.items(): self.jar[n]=c.value
            data=r.read()
            if "application/json" in (r.getheader("content-type") or ""):data=json.loads(data)
            requests.append({"method":method,"path":re.sub(r"/[0-9]+(?=/|$)","/{id}",url),
                             "status":r.status,"fake_dispatches":fake_count()-before})
            return r.status,data
        finally:http.close()
    def req(self,method,url,body=None,**kw):
        code,data=self.call(method,url,body,**kw)
        assert 200<=code<300,(method,url,code,str(data)[:100])
        return data
    def me(self):
        d=self.req("GET","/api/auth/me");self.csrf=d["csrf"];self.user=d["user"]
    def login(self,name):
        self.me()
        d=self.req("POST","/api/auth/login",dict(username=name,password=PW))
        self.csrf=d["csrf"];self.user=d["user"]
def signup(c,name,**kw):
    return c.call("POST","/api/auth/register",dict(dict(username=name,password=PW,confirmation=PW,invite=INVITE),**kw))[0]

@contextmanager
def server(label):
    global port
    state=ROOT/".checks"
    state.mkdir(exist_ok=True)
    marker=state/(label+uuid.uuid4().hex+".port")
    with (state/(label+".log")).open("wb") as log:
        p=subprocess.Popen([sys.executable,"-B","-X","utf8",str(ROOT/"tests/local_server.py"),str(DATA),str(marker)],
            stdin=subprocess.PIPE,stdout=log,stderr=log,cwd=ROOT/"backend",env=ENV,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            for _ in range(400):
                if p.poll() is not None: raise RuntimeError("startup_"+label)
                if marker.exists() and marker.read_text().strip():
                    port=int(marker.read_text())
                    try:
                        if Client().call("GET","/api/auth/me")[0]==200:break
                    except OSError:pass
                time.sleep(.1)
            else: raise RuntimeError("readiness")
            yield
        finally:
            p.stdin.close()
            p.wait(timeout=140)
            check(label+" clean exit",p.returncode==0)

def multipart(nid):
    boundary="synthetic-8b2"
    data=(f'--{boundary}\r\nContent-Disposition: form-data; name="node_id"\r\n\r\n{nid}\r\n'
          f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="study.pdf"\r\n'
          f'Content-Type: application/pdf\r\n\r\n%PDF-1.7\n%%EOF\r\n--{boundary}--\r\n').encode()
    return {"raw":data,"headers":{"Content-Type":"multipart/form-data; boundary="+boundary}}

def run():
    a,b=Client(),Client()
    with server("accounts"):
        a.me()
        for label,kw,code in [("wrong invite",{"invite":"incorrect"},403),("confirmation",{"confirmation":PW+"x"},422),
                  ("invalid ID",{"username":"X!"},422),("short password",{"password":"abc"},422)]:
            check(label,signup(a,"UserA",**kw)==code)
        check("register",signup(a,"UserA")==201 and signup(a,"UserB")==201)
        check("canonical duplicate",signup(a,"USERA")==409)
        a.login("USERA");b.login("userb")
        check("canonical login",a.user=="usera")
        check("identical invalid login",bad_login("usera")==bad_login("absent78"))
        for u in (a,b):
            s=u.req("POST","/api/import",{"turns":[{"q":"분리 검증의 첫 질문","a":"합성 답변"},
                  {"q":"첫 질문의 답을 설명해 주세요.","a":"합성 답변"},{"q":"독립 자료 검증","a":"합성 답변"}]})["session_id"]
            u.sid=s
            state=u.req("GET",f"/api/sessions/{s}")
            check(u.user+" real GASP",len(state["nodes"])==3 and state["nodes"][0]["graph_status"]=="resolved")
            u.ids=[n["id"] for n in state["nodes"]]
            u.edge=state["edges"][0]["id"]
            u.file=u.req("POST",f"/api/sessions/{s}/files",**multipart(u.ids[0]))["file"]["id"]
        x=a.req("POST","/api/import",{"turns":[{"q":q,"a":"합성 검사용 답변입니다."} for q in
            ["조건[표식/관측판]=초록. 관측판에 기록해 줘.","독립적으로 우표의 모양을 알려 줘.","T01 및 T02의 결과를 함께 사용해.","어느 것을 가리키는지 모르겠어."]]})["session_id"]
        xs=a.req("GET",f"/api/sessions/{x}")
        ns=xs["nodes"]
        parents=lambda n:{e["source_id"] for e in xs["edges"] if e["target_id"]==n["id"]}
        check("actual GASP ROOT and multi parent",parents(ns[0])=={None} and parents(ns[2])=={ns[0]["id"],ns[1]["id"]})
        check("actual GASP pending",ns[3]["graph_status"]=="pending" and not parents(ns[3]))
        with closing(conn()) as c:
            cp=json.loads(c.execute("SELECT checkpoint FROM service_graph_records WHERE node_id=?",(ns[0]["id"],)).fetchone()[0])
            check("frozen full ledger and dense index",cp["engine_version"]=="2.1.0" and cp.get("without") is None and cp["config_hash"]=="3338bb844fcf013e7fcc7374ce4b071b63ccae542f0212d5ae5dae11a739fce3" and cp["ledger"] and cp["index"])
            check("adaptive verification actually metered",c.execute("SELECT count(*) FROM cost_calls WHERE purpose='verification'").fetchone()[0]>0)
        a.req("DELETE",f"/api/sessions/{x}")
        for who,other in ((a,b),(b,a)):
            sid,nid,eid,fid=other.sid,other.ids[0],other.edge,other.file
            base=f"/api/sessions/{sid}"
            check(who.user+" list SQL", [x["id"] for x in who.req("GET","/api/sessions")]==[who.sid])
            routes=[("GET",base,None),("PATCH",base,{"title":"other"}),("DELETE",base,None),
                    ("POST",base+"/positions",{"nodes":[]}),("GET",base+"/pending",None),
                    ("POST",base+"/ask",{"question":"검사"}),("PATCH",f"/api/nodes/{nid}",{"title":"검사"}),
                    ("POST",f"/api/nodes/{nid}/reanalyze",None),("PUT",base+f"/nodes/{nid}/parents",{"parents":["ROOT"]}),
                    ("POST",base+"/edges",{"source_id":nid,"target_id":other.ids[1]}),
                    ("PATCH",f"/api/edges/{eid}",{}),("DELETE",f"/api/edges/{eid}",None),
                    ("GET",f"/api/files/{fid}",None),("DELETE",f"/api/files/{fid}",None),
                    ("POST",f"/api/files/{fid}/links",{"node_id":nid}),("DELETE",f"/api/files/{fid}/links/{nid}",None),
                    ("POST",base+"/files",None)]
            before=digest()
            for method,url,body in routes:
                kw=multipart(nid) if url.endswith("/files") else {}
                check(who.user+" foreign "+method+" "+url,who.call(method,url,body,**kw)[0]==404)
                check("anonymous "+method+" "+url,Client().call(method,url,body,**kw)[0]==401)
            for method,url,body in [("PUT",f"/api/sessions/{who.sid}/nodes/{who.ids[1]}/parents",{"parents":[nid]}),
                    ("POST",f"/api/sessions/{who.sid}/positions",{"nodes":[{"id":nid,"x":1,"y":2}]}),
                    ("POST",f"/api/files/{who.file}/links",{"node_id":nid}),
                    ("POST",f"/api/sessions/{who.sid}/ask",{"quote":{"node_id":nid,"text":"검증"}})]:
                check("mixed IDs "+method+" "+url,who.call(method,url,body)[0]==404)
            check(who.user+" denied requests unchanged database and ledger",digest()==before)
        s=a.sid;n=a.ids
        check("wrong origin",a.call("PATCH",f"/api/sessions/{s}",{"title":"x"},headers={"Origin":"https://other.invalid"})[0]==403)
        check("CSRF",a.call("DELETE",f"/api/sessions/{s}",headers={"X-CSRF-Token":""})[0]==403)
        check("fixed engine",a.call("POST","/api/sessions",{"engine_id":"ecp_v1"})[0]==422)
        check("root and multiple parents",len(a.req("PUT",f"/api/sessions/{s}/nodes/{n[2]}/parents",{"parents":n[:2]})["edges"])==2)
        a.req("POST",f"/api/sessions/{s}/positions",{"nodes":[{"id":n[2],"x":12,"y":34}]})
        a.req("PATCH",f"/api/sessions/{s}",{"title":"A 전용 검증"})
        raw=a.req("POST",f"/api/sessions/{s}/ask",{"question":"새로운 합성 확인"})
        check("answer SSE and graph handoff", b'"graph"' in raw and b'"answer_done"' in raw)
        with closing(conn()) as c:
            check("Argon2id hash",all(x[0].startswith("$argon2id$v=19$m=65536,t=3,p=2$") and PW not in x[0] for x in c.execute("SELECT password_hash FROM users")))
            with c:c.execute("UPDATE service_limits SET stopped=1")
        bbase=f"/api/sessions/{b.sid}"
        for method,url,body in [("POST",bbase+"/ask",{"question":"예산 확인"}),("POST",f"/api/nodes/{b.ids[0]}/reanalyze",None),
                    ("POST","/api/import",{"turns":[{"q":"합성","a":"합성"}]})]:
            before=digest()
            check("stop "+url,b.call(method,url,body)[0]==503 and before==digest())
        check("reads during stop",len(b.req("GET",bbase)["nodes"])==3)
        check("edit during stop",b.req("PUT",bbase+f"/nodes/{b.ids[1]}/parents",{"parents":["ROOT"]})["node"]["graph_status"]=="manual")
        with closing(conn()) as c,c:c.execute("UPDATE service_limits SET stopped=0")
        revoked=dict(a.jar)
        a.req("POST","/api/auth/logout");a.jar=revoked
        check("revoked cookie rejected",a.call("GET","/api/sessions")[0]==401)
        a.jar={};a.login("UserA")
        # Successful owner operations on distinct fixtures as well as foreign/anonymous denials.
        own=a.req("POST","/api/sessions",{"title":"own api matrix"})["id"]
        check("owner creates and reads",a.req("GET",f"/api/sessions/{own}")["session"]["id"]==own)
        check("status model",a.req("GET","/api/status")["engine"]["label"]=="GASP v2.1 Full")
        check("pending list",isinstance(a.req("GET",f"/api/sessions/{s}/pending"),list))
        check("owner rename node",a.req("PATCH",f"/api/nodes/{n[0]}",{"title":"합성 제목"})["title"]=="합성 제목")
        a.req("PUT",f"/api/sessions/{s}/nodes/{n[2]}/parents",{"parents":[n[0]]})
        edge=a.req("POST",f"/api/sessions/{s}/edges",{"source_id":n[1],"target_id":n[2]})
        check("owner edge edit",len(a.req("PATCH",f"/api/edges/{edge['id']}",{"relation":"compare"})["edges"])==2)
        a.req("DELETE",f"/api/edges/{edge['id']}")
        a.req("POST",f"/api/files/{a.file}/links",{"node_id":n[1]})
        a.req("DELETE",f"/api/files/{a.file}/links/{n[1]}")
        second=a.req("POST",f"/api/sessions/{s}/files",**multipart(n[1]))["file"]["id"]
        a.req("DELETE",f"/api/files/{second}")
        check("owner file removal",a.call("GET",f"/api/files/{second}")[0]==404)
        check("successful reanalysis",a.req("POST",f"/api/nodes/{n[0]}/reanalyze")["node"]["state"]=="done")
        check("same user cross-session",a.call("POST",f"/api/sessions/{own}/ask",{"quote":{"node_id":n[0],"text":"합성"}})[0]==404)
        a.req("DELETE",f"/api/sessions/{own}")
        check("removed own session",a.call("GET",f"/api/sessions/{own}")[0]==404)
        for verb,route,body in [("GET","/api/status",None),("GET","/api/sessions",None),("POST","/api/sessions",{}),
                ("POST","/api/import",{"turns":[{"q":"x","a":"x"}]})]:
            check("unauthenticated "+verb+" "+route,Client().call(verb,route,body)[0]==401)
        check("disabled research routes",all(a.call("GET",url)[0] in (404,405) for url in ("/docs","/redoc","/openapi.json","/api/sample",f"/api/sessions/{s}/export")))

        snapshots=a.req("GET",f"/api/sessions/{s}")
        sums=cost_summary()
    ENV["LTM_INVITE"]=""
    with server("restart"):
        guest=Client();guest.me();check("registration disabled without invite",signup(guest,"UserC")==403)
        guest.login("UserA");check("existing login when signup disabled",guest.user=="usera")
        a.me();check("persistent account",a.user=="usera")
        check("restart exact conversation, locks, attachment, graph and positions",a.req("GET",f"/api/sessions/{s}")==snapshots)
        check("restart funding",cost_summary()==sums)
        a.req("GET",f"/api/files/{a.file}")
        jar=dict(a.jar); a.jar={k:v+"z" for k,v in jar.items()};check("invalid token",a.call("GET","/api/sessions")[0]==401)
        with closing(conn()) as c,c:c.execute("UPDATE auth_sessions SET expires=0")
        a.jar=jar;check("expiry",a.call("GET","/api/sessions")[0]==401)
        check("rate limit",429 in [bad_login("nonuser99")[0] for _ in range(11)])
    (OUT/"transport.json").write_text(json.dumps(sums,indent=2),encoding="utf8")

def bad_login(name):
    x=Client();x.me()
    return x.call("POST","/api/auth/login",dict(username=name,password=PW+"wrong"))

def cost_summary():
    with closing(conn()) as c:
        rows=[dict(r) for r in c.execute("""SELECT purpose,status,count(*) calls,sum(amount) settled_nano,
                    sum(CASE WHEN amount IS NULL THEN reserved ELSE 0 END) retained_nano
                    FROM cost_calls GROUP BY purpose,status""")]
        calls=Counter((DATA/"synthetic-calls.txt").read_text().splitlines())
        assert sum(calls.values())==sum(r["calls"] for r in rows)
        return {"calls":rows,"fake_transport":dict(calls),"external_posts":0}

if __name__=="__main__":
    try:run()
    finally:
        (OUT/"http.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
        (OUT/"request-matrix.json").write_text(json.dumps(requests,indent=2),encoding="utf8")
