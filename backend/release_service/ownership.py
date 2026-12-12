"""Scope every object and payload reference inside the same SQLite transaction as its use."""
from functools import wraps
from inspect import unwrap
from pathlib import Path
import os
import re
import uuid
import zipfile
from fastapi import File, Form, HTTPException, UploadFile
from app import config, db, layout
from . import accounts, storage
from contextvars import ContextVar

identity=ContextVar("request_identity")
tables={"sid":"sessions","nid":"nodes","eid":"edges","fid":"files"}

def missing():
    return HTTPException(404,"대상을 찾을 수 없습니다.")

def owner(c):
    uid,fingerprint=identity.get()
    row=accounts.lookup(c,fingerprint)
    if not row or row["id"]!=uid: raise HTTPException(401,"로그인이 필요합니다.")
    return uid

def belongs(c,uid,table,key):
    if table=="sessions":
        sql="SELECT id FROM sessions WHERE id=? AND user_id=?"
    else:
        sql=f"SELECT s.id FROM {table} t JOIN sessions s ON s.id=t.session_id WHERE t.id=? AND s.user_id=?"
    row=c.execute(sql,(key,uid)).fetchone()
    if not row: raise missing()
    return row[0]

def validate(c,args):
    uid=owner(c)
    ids={belongs(c,uid,table,args[key]) for key,table in tables.items() if key in args}
    if len(ids)>1: raise missing()
    sid=next(iter(ids),None)
    body=args.get("body")
    refs=[]
    for name in ("source_id","target_id","node_id"):
        value=getattr(body,name,None)
        if value is not None: refs.append(("nodes",value))
    if getattr(body,"quote",None): refs.append(("nodes",body.quote.node_id))
    for parent in getattr(body,"parents",[]):
        if parent!="ROOT": refs.append(("nodes",parent))
    for name in ("nodes","files"):
        refs.extend((name,p.id) for p in getattr(body,name,[]))
    if "node_id" in args: refs.append(("nodes",args["node_id"]))
    for table,key in refs:
        if belongs(c,uid,table,key)!=sid: raise missing()
    if sid is not None: storage.inspect_session(c,sid)
    return uid,sid

def sessions():
    with db.connect() as c:
        uid=owner(c)
        rows=c.execute("""SELECT s.*,(SELECT count(*) FROM nodes n WHERE n.session_id=s.id) node_count
               FROM sessions s WHERE s.user_id=? ORDER BY s.updated_at DESC,s.id DESC""",(uid,)).fetchall()
        for row in rows: storage.inspect_session(c,row["id"])
        return [dict(row) for row in rows]

def create(c,uid,title):
    ts=db.now()
    return c.execute("""INSERT INTO sessions(user_id,title,created_at,updated_at,engine_id)
               VALUES(?,?,?,?,'gasp_v1')""",(uid,title,ts,ts)).lastrowid

def scoped(handler):
    @wraps(handler)
    def call(**args):
        with db.manual_graph_edit(),db.connect() as c:
            validate(c,args)
            return unwrap(handler)(**args)
    return call

async def upload(sid:int,node_id:int=Form(...),file:UploadFile=File(...)):
    args={"sid":sid,"node_id":node_id}
    with db.connect() as c: validate(c,args)
    filename=Path((file.filename or "").replace("\\","/")).name[:200]
    suffix=Path(filename).suffix.lower()
    if suffix not in config.ALLOWED_UPLOADS: raise HTTPException(400,"PDF 또는 DOCX 파일을 선택해 주세요.")
    limit=config.MAX_UPLOAD_MB*1024*1024
    size=file.size
    if not isinstance(size,int) or not 0<size<=limit: raise HTTPException(413,"허용된 파일 크기를 확인해 주세요.")
    if suffix==".pdf":
        valid=(await file.read(5))==b"%PDF-"
    else:
        try:
            with zipfile.ZipFile(file.file) as z:
                valid={"[Content_Types].xml","word/document.xml"}.issubset(z.namelist())
        except (ValueError,OSError,zipfile.BadZipFile):
            valid=False
    if not valid: raise HTTPException(400,"파일 형식과 확장자가 일치하지 않습니다.")
    await file.seek(0)
    name=uuid.uuid4().hex+suffix
    target=config.UPLOAD_DIR/name
    stream=target.open("xb")
    try:
        with stream as out:
            written=0
            while chunk:=await file.read(1<<18):
                written+=len(chunk)
                if written>limit: raise HTTPException(413,"첨부 크기 초과")
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if os.name == "posix":
            directory=os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
            try: os.fsync(directory)
            finally: os.close(directory)
        with db.manual_graph_edit(),db.connect() as c:
            validate(c,args)
            node=db.get_node(node_id)
            pos=layout.place_beside((node["pos_x"] or 0,node["pos_y"] or 0,"qa"),db.occupied_boxes(sid),"file")
            item=db.create_file(sid,filename,name,config.ALLOWED_UPLOADS[suffix],written,pos)
            db.link_file(item["id"],node_id)
        return {"file":item,"link":{"file_id":item["id"],"node_id":node_id}}
    except BaseException:
        target.unlink(missing_ok=True)
        raise

def managed_file(name):
    if not re.fullmatch(r"[0-9a-f]{32}\.(?:pdf|docx)",name):
        raise RuntimeError("invalid_attachment_name")
    path=config.UPLOAD_DIR/name
    if path.resolve()!=path: raise RuntimeError("invalid_attachment_storage")
    return path

def reconcile_files():
    # Exclusive startup, after WAL recovery. Only this marked store owns these UUID filenames.
    with db.connect() as c:
        referenced={r[0] for r in c.execute("SELECT stored_name FROM files")}
    if any(not managed_file(name).is_file() for name in referenced):
        raise RuntimeError("missing_attachment")
    for path in config.UPLOAD_DIR.iterdir():
        if path.name not in referenced and re.fullmatch(r"[0-9a-f]{32}\.(?:pdf|docx)",path.name):
            managed_file(path.name).unlink()

def delete(sid:int):
    with db.manual_graph_edit(),db.connect() as c:
        validate(c,{"sid":sid})
        paths=[managed_file(n) for n in db.delete_session(sid)]
    for path in paths: path.unlink(missing_ok=True)
    return {"ok":True}

def remove(fid:int):
    with db.manual_graph_edit(),db.connect() as c:
        _,sid=validate(c,{"fid":fid})
        path=managed_file(db.get_file(fid)["stored_name"])
        db.delete_file(fid)
        db.touch_session(sid)
    path.unlink(missing_ok=True)
    return {"ok":True}

def download(fid:int):
    from urllib.parse import quote
    from starlette.responses import StreamingResponse
    with db.manual_graph_edit(), db.connect() as c:
        validate(c,{"fid":fid})
        item=c.execute("SELECT * FROM files WHERE id=?",(fid,)).fetchone()
        path=managed_file(item["stored_name"])
        if not path.is_file(): raise missing()
        try:
            stream=path.open("rb")
        except FileNotFoundError:
            raise missing() from None
        if os.name=="nt":
            # Windows may reject unlink while this reader is open. Snapshot before
            # releasing the transaction and stream the anonymous copy after commit.
            import shutil
            import tempfile
            copy=tempfile.TemporaryFile()
            try:
                with stream:
                    shutil.copyfileobj(stream,copy)
                copy.seek(0)
            except BaseException:
                copy.close()
                raise
            stream=copy
        class Download(StreamingResponse):
            async def __call__(self, scope, receive, send):
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    stream.close()
        return Download(iter(lambda: stream.read(65536), b""),media_type=item["mime"],
                        headers={"Content-Disposition":"attachment; filename*=UTF-8''" + quote(item["filename"],safe=""),
                                 "Content-Length":str(os.fstat(stream.fileno()).st_size)})
