"""Long operations retain one immutable authorization after the answer is handed off."""
import asyncio
import contextlib
from fastapi import HTTPException
from app import db, main as handlers
from . import accounts, budget, ownership

class AuthorizedStream:
    def __init__(self, response,job,identity):
        self.response,self.job,self.identity=response,job,identity

    async def serve(self,scope,receive,send):
        binding=budget.active_job.set(self.job)
        async def watch():
            while True:
                await asyncio.sleep(.2)
                with db.connect() as c:
                    if not accounts.lookup(c,self.identity[1]): return
        async def deliver(message):
            if message["type"]=="http.response.body" and message.get("body"):
                with db.connect() as c:
                    if not accounts.lookup(c,self.identity[1]): raise asyncio.CancelledError()
            await send(message)
        task=asyncio.create_task(self.response(scope,receive,deliver))
        watcher=asyncio.create_task(watch())
        try:
            await asyncio.wait((task,watcher),return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (task,watcher):
                if not t.done(): t.cancel()
            await asyncio.gather(task,watcher,return_exceptions=True)
            # analyze_node owns the lease after the complete answer and work are committed.
            with db.connect() as c:
                node=c.execute("SELECT state,answer FROM nodes WHERE id=?",(self.response.nid,)).fetchone()
            if not node or not node["answer"] or node["state"]=="error":
                budget.finish(self.job,"answer_interrupted")
            budget.active_job.reset(binding)

def install_analysis():
    original=handlers.analyze_node
    def analyze(nid,*args,**kwargs):
        job=budget.active_job.get()
        with budget.transaction() as c:
            row=c.execute("SELECT kind FROM cost_jobs WHERE id=? AND nid=? AND status='active'",(job,nid)).fetchone()
        if not row: raise RuntimeError("missing_graph_authorization")
        status="failed"
        try:
            value=original(nid,*args,**kwargs)
            node=value.get("node") or {}
            status=node.get("graph_status") or "finished"
            return value
        finally:
            if row[0]=="ask": budget.finish(job,status)
    handlers.analyze_node=analyze

async def ask(sid,body,fake):
    if not body.question.strip() and not body.quote: raise HTTPException(400,"질문을 입력해 주세요.")
    with budget.transaction() as c:
        uid,_=ownership.validate(c,{"sid":sid,"body":body})
        job=budget.reserve(c,uid,sid,"ask",1,fake,ownership.identity.get()[1])
    try:
        response=await handlers.ask(sid,handlers.AskIn(**body.model_dump()))
        budget.bind(job,response.nid)
        # Starlette dispatch recognizes Response instances.
        from starlette.responses import Response
        stream=AuthorizedStream(response,job,ownership.identity.get())
        class Protected(Response):
            async def __call__(self,scope,receive,send):
                await stream.serve(scope,receive,send)
        return Protected()
    except BaseException:
        budget.finish(job,"admission_failed")
        raise

async def reanalyze(nid:int,fake:bool):
    with budget.transaction() as c:
        uid,sid=ownership.validate(c,{"nid":nid})
        if c.execute("SELECT 1 FROM edges WHERE target_id=? AND locked=1",(nid,)).fetchone():
            raise HTTPException(409,"사용자가 확정한 연결입니다.")
        row=c.execute("SELECT answer,state FROM nodes WHERE id=?",(nid,)).fetchone()
        if not row[0] or row[1] in ("answering","error"): raise HTTPException(400,"완성된 답변이 필요합니다.")
        job=budget.reserve(c,uid,sid,"reanalyze",1,fake,ownership.identity.get()[1])
    async def work():
        binding=budget.active_job.set(job)
        try:
            budget.bind(job,nid)
            value=await handlers.reanalyze(nid)
            budget.finish(job,(value.get("node") or {}).get("graph_status") or "finished")
            return value
        finally:
            budget.finish(job,"failed")
            budget.active_job.reset(binding)
    task=asyncio.create_task(work())
    handlers._background.add(task)
    task.add_done_callback(handlers._background.discard)
    return await asyncio.shield(task)

def import_turns(body,fake):
    with budget.transaction() as c:
        uid=ownership.owner(c)
        sid=ownership.create(c,uid,body.title or "가져온 대화")
        job=budget.reserve(c,uid,sid,"import",len(body.turns),fake,ownership.identity.get()[1])
    binding=budget.active_job.set(job)
    try:
        ids={}
        for seq,t in enumerate(body.turns,1):
            quote=None
            if t.quote and t.quote.source in ids: quote={"node_id":ids[t.quote.source],"text":t.quote.text}
            node=db.create_node(sid,t.q,quote=quote,answer=t.a,state="analyzing",title=(t.title or "")[:60],summary=(t.summary or "")[:120])
            ids[seq]=node["id"]
            budget.bind(job,node["id"])
            handlers.analyze_node(node["id"])
        budget.finish(job,"finished")
        return {"session_id":sid}
    finally:
        budget.finish(job,"failed")
        budget.active_job.reset(binding)
