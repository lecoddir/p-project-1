"""Open signup acceptance on a new, fake-only fixture with unrelated seeded accounts."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier
import json
import account_checks as t

def body(name, confirmation=None):
    return dict(username=name,password=t.PW,confirmation=confirmation or t.PW)

t.ENV.update(LTM_SIGNUP_MODE="open", LTM_MAX_USERS="15")
t.ENV.pop("LTM_INVITE", None)
a,b=t.Client(),t.Client()
with t.server('open_signup'):
    assert a.req('GET','/api/auth/me')['signup_mode']=='open'
    a.me()
    t.check("mismatched confirmation",a.call("POST","/api/auth/register",body("open_a",t.PW+"x"))[0]==422)
    t.check("without invitation",a.call("POST","/api/auth/register",body("open_a"))[0]==201)
    t.check("normalized duplicate",a.call("POST","/api/auth/register",body("OPEN_A"))[0]==409)
    a.login("OPEN_A")
    sid=a.req("POST","/api/sessions",{"title":"합성 비공개 세션"})["id"]
    a.req("POST",f"/api/sessions/{sid}/ask",{"question":"가상의 모임 예산은 2400원입니다."})
    with closing(t.conn()) as c,c:
        first=c.execute('SELECT password_hash,created FROM users').fetchone()
        assert first[0].startswith('$argon2id$')
        c.executemany('INSERT INTO users(username,password_hash,created) VALUES(?,?,?)',[(f"seed_{i}",*first) for i in range(13)])
    barrier=Barrier(2)
    def race(name):
        client=t.Client();client.me();barrier.wait(timeout=5)
        return name,client.call("POST","/api/auth/register",body(name))[0]
    with ThreadPoolExecutor(2) as pool:outs=list(pool.map(race,['open_b','open_c']))
    t.check("concurrent 15th slot",sorted(n for _,n in outs)==[201,409])
    with closing(t.conn()) as c:t.check("exactly 15 rows",c.execute('SELECT count(*) FROM users').fetchone()[0]==15)
    winner=next(name for name,code in outs if code==201)
    b.me();b.login(winner)
    t.check("foreign session hidden",b.call("GET",f"/api/sessions/{sid}")[0]==404)
    b.req("POST","/api/auth/logout")
    t.check("logout effective",b.call("GET","/api/sessions")[0]==401)
with t.server('open_restart'):
    a=t.Client();a.me();a.login('open_a')
    t.check('login at capacity and persisted QA',len(a.req('GET',f'/api/sessions/{sid}')['nodes'])==1)
    b=t.Client();b.me()
    t.check('capacity persists',b.call('POST','/api/auth/register',body('open_d'))[0]==409)
(t.OUT/'signup.json').write_text(json.dumps(t.results,indent=2))
print("open policy assertions",len(t.results))
