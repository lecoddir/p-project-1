"""Accounts with explicit open or invitation-only signup. Tokens are 256-bit bearer secrets, held only by the browser."""
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import sys
import time
from pathlib import Path
from contextlib import contextmanager
from threading import BoundedSemaphore
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from app import db

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/".auth-deps"))
from argon2 import PasswordHasher, Type
from argon2.exceptions import VerificationError

HASH = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2, hash_len=32, salt_len=16, type=Type.ID)
DUMMY = HASH.hash(secrets.token_urlsafe(32))
HASH_SLOTS=BoundedSemaphore(2)
@contextmanager
def hashing_slot():
    if not HASH_SLOTS.acquire(blocking=False):
        raise HTTPException(429,"잠시 후 다시 시도해 주세요.")
    try: yield
    finally: HASH_SLOTS.release()

PRE_KEY = secrets.token_bytes(32)
LIFE = 7 * 86400
NAME = re.compile(r"[a-zA-Z0-9_]{4,24}\Z", re.ASCII)
SCHEMA = """
CREATE TABLE users(id INTEGER PRIMARY KEY,username TEXT UNIQUE NOT NULL,password_hash TEXT NOT NULL,
 active INTEGER NOT NULL DEFAULT 1,created INTEGER NOT NULL);
CREATE TABLE auth_sessions(fingerprint TEXT PRIMARY KEY,user_id INTEGER NOT NULL REFERENCES users(id),
 created INTEGER NOT NULL,expires INTEGER NOT NULL,revoked INTEGER NOT NULL DEFAULT 0);
CREATE INDEX auth_owner ON auth_sessions(user_id);
CREATE TABLE throttle(bucket TEXT PRIMARY KEY,started INTEGER NOT NULL,attempts INTEGER NOT NULL);
"""
class Credentials(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(max_length=24)
    password: SecretStr = Field(min_length=8, max_length=128)

class Registration(Credentials):
    confirmation: SecretStr = Field(min_length=8, max_length=128)
    invite: SecretStr | None = Field(default=None, min_length=1, max_length=256)

def signup_policy():
    mode = os.getenv("LTM_SIGNUP_MODE", "invite")
    if mode not in ("open", "invite"):
        return "closed", None
    raw_limit = os.getenv("LTM_MAX_USERS", "15" if mode == "open" else "")
    if not raw_limit and mode == "invite":
        return mode, None
    if not re.fullmatch(r"[1-9][0-9]{0,5}", raw_limit):
        return "closed", None
    return mode, int(raw_limit)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

def proof(raw):
    return hmac.digest(raw.encode(), b"LinkToMap csrf v1", "sha256").hex()

def same(a, b):
    return bool(a and b) and secrets.compare_digest(a.encode(), b.encode())

def cookie_name(fake):
    return "ltm-test" if fake else "__Host-ltm"

def stamp():
    return int(time.time())

def throttle(bucket, limit):
    now = stamp()
    with db.connect() as c:
        c.execute("BEGIN IMMEDIATE")
        c.execute("DELETE FROM throttle WHERE started<=?", (now-600,))
        key = digest(bucket)
        c.execute("INSERT INTO throttle VALUES(?,?,1) ON CONFLICT(bucket) DO UPDATE SET attempts=attempts+1",(key,now))
        blocked = c.execute("SELECT attempts FROM throttle WHERE bucket=?", (key,)).fetchone()[0] > limit
    if blocked:
        raise HTTPException(429,"잠시 후 다시 시도해 주세요.")

def lookup(c, fingerprint):
    return c.execute("""SELECT u.id,u.username FROM auth_sessions a JOIN users u ON u.id=a.user_id
        WHERE a.fingerprint=? AND a.expires>? AND a.revoked=0 AND u.active=1""",(fingerprint,stamp())).fetchone()

def principal(request):
    raw = request.cookies.get(cookie_name(request.app.state.test_cookie), "")
    with db.connect() as c:
        user = lookup(c, digest(raw))
    if user is None:
        raise HTTPException(401,"로그인이 필요합니다.")
    return user, raw

def install(app, fake):
    app.state.test_cookie = fake
    router = APIRouter(prefix="/api/auth")
    cookie = cookie_name(fake)
    options = dict(httponly=True,secure=not fake,samesite="strict",path="/")

    @router.get("/me")
    def me(request: Request, response: Response):
        try:
            user, raw = principal(request)
        except HTTPException:
            # Each tab can hold its own signed challenge without racing Set-Cookie on logout.
            message=f"{stamp()+600}.{secrets.token_urlsafe(24)}"
            signature=hmac.digest(PRE_KEY,message.encode(),"sha256").hex()
            return {"user":None,"csrf":message+"."+signature,"signup_mode":signup_policy()[0]}
        return {"user":user["username"],"csrf":proof(raw)}

    def pre(request):
        challenge=request.headers.get("x-csrf-token","")
        try:
            expiry,nonce,signature=challenge.split(".")
            valid=(0<int(expiry)-stamp()<=600 and len(nonce)==32 and
                   same(signature,hmac.digest(PRE_KEY,f"{expiry}.{nonce}".encode(),"sha256").hex()))
        except (ValueError,OverflowError):
            valid=False
        if not valid:
            raise HTTPException(403,"인증 화면을 새로고침해 주세요.")

    @router.post("/register",status_code=201)
    def register(body: Registration,request: Request):
        pre(request)
        throttle("signup/"+request.client.host,12)
        mode, limit = signup_policy()
        code = os.getenv("LTM_INVITE", "")
        if mode == "closed" or (mode == "invite" and len(code) < 32):
            raise HTTPException(403,"회원가입이 중단되었습니다.")
        if mode == "invite" and (body.invite is None or not same(code,body.invite.get_secret_value())):
            raise HTTPException(403,"초대코드를 확인해 주세요.")
        if not NAME.fullmatch(body.username) or body.password != body.confirmation:
            raise HTTPException(422,"아이디 또는 비밀번호 확인을 점검해 주세요.")
        with hashing_slot():
            hashed=HASH.hash(body.password.get_secret_value())
        try:
            with db.connect() as c:
                c.execute("BEGIN IMMEDIATE")
                if limit is not None and c.execute("SELECT count(*) FROM users").fetchone()[0] >= limit:
                    raise HTTPException(409,"가입 가능한 계정 수에 도달했습니다.")
                c.execute("INSERT INTO users(username,password_hash,created) VALUES(?,?,?)",
                          (body.username.lower(),hashed,stamp()))
        except sqlite3.IntegrityError:
            raise HTTPException(409,"사용할 수 없는 아이디입니다.") from None
        return {"ok":True}

    @router.post("/login")
    def login(body: Credentials,request: Request,response: Response):
        pre(request)
        name=body.username.lower()
        throttle("login-net/"+request.client.host,60)
        throttle("login-name/"+name,10)
        with db.connect() as c:
            row=c.execute("SELECT id,password_hash FROM users WHERE username=? AND active=1",(name,)).fetchone()
        try:
            with hashing_slot():
                HASH.verify(row["password_hash"] if row else DUMMY,body.password.get_secret_value())
        except VerificationError:
            row=None
        if not row:
            raise HTTPException(401,"아이디 또는 비밀번호를 확인해 주세요.")
        token=secrets.token_urlsafe(32)
        now=stamp()
        with db.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            cur=c.execute("""INSERT INTO auth_sessions SELECT ?,id,?,?,0 FROM users
                WHERE id=? AND active=1 AND password_hash=?""",
                (digest(token),now,now+LIFE,row["id"],row["password_hash"]))
            if cur.rowcount!=1:
                raise HTTPException(401,"로그인을 다시 시도해 주세요.")
            c.execute("UPDATE auth_sessions SET revoked=1 WHERE fingerprint=?",(digest(request.cookies.get(cookie,"")),))
            c.execute("DELETE FROM throttle WHERE bucket=?",(digest("login-name/"+name),))
        response.set_cookie(cookie,token,max_age=LIFE,**options)
        return {"user":name,"csrf":proof(token)}

    @router.post("/logout")
    def logout(request:Request,response:Response):
        _,raw=principal(request)
        if not same(proof(raw),request.headers.get("x-csrf-token")):
            raise HTTPException(403,"요청 확인 실패")
        with db.connect() as c:
            c.execute("UPDATE auth_sessions SET revoked=1 WHERE fingerprint=?",(digest(raw),))
        response.delete_cookie(cookie,**options)
        return {"ok":True}
    app.include_router(router)

def administer(c,name,action,password=None):
    if not c.in_transaction:
        c.execute("BEGIN IMMEDIATE")
    row=c.execute("SELECT id FROM users WHERE username=?",(name.lower(),)).fetchone()
    if not row:
        raise ValueError("unknown_account")
    if action=="disable":
        c.execute("UPDATE users SET active=0 WHERE id=?", (row[0],))
    elif action=="reset" and password is not None and 8<=len(password)<=128:
        c.execute("UPDATE users SET password_hash=? WHERE id=?",(HASH.hash(password),row[0]))
    else:
        raise ValueError("invalid_account_action")
    c.execute("UPDATE auth_sessions SET revoked=1 WHERE user_id=?",(row[0],))
