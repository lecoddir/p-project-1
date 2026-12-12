"""Meter the actual provider boundary, including child processes, before each send."""
import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace
from app.providers.openai_client import Settings, official_sdk
from pathlib import Path
from app import config, service_graph
from app.providers.service_responses import ServiceResponses
from evaluation.process_guard import GuardedProcess
from . import budget, policy

def standard_client():
    client = official_sdk(Settings.from_env({**os.environ, "ANSWER_MODEL": policy.MODEL}))

    async def create(**body):
        return await client.responses.create(**body, service_tier="default")

    return SimpleNamespace(responses=SimpleNamespace(create=create), close=client.close)


def metered(base,path,job,nid):
    class Meter(base):
        async def request(self,purpose,body,remaining):
            call=budget.admit(path,job,nid,purpose,body)
            try:
                if self.mode == "openai" and self.sdk is None:
                    self.sdk = standard_client()
                value=await super().request(purpose,body,remaining)
            except BaseException:
                budget.uncertain(path,call)
                raise
            budget.settle(path,call,value.get("usage"))
            return value
    return Meter

class FakeAnswer(ServiceResponses):
    async def request(self,purpose,body,remaining):
        from .offline import record
        policy.require(self.mode=="fake" and self.sdk is None,"invalid_fake")
        record(Path(os.environ["LTM_JOB_DATABASE"]).parent,purpose)
        text=json.dumps({"answer":"합성 검사용 답변입니다.","title":"합성 대화","summary":"로컬 검증 응답"},ensure_ascii=False)
        return {"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":text}]}],
                "usage":{"input_tokens":24,"output_tokens":16,"input_tokens_details":{"cached_tokens":0}}}

def answer_child(channel,payload):
    msg=channel.recv()
    path=Path(os.environ["LTM_JOB_DATABASE"])
    mode=os.environ["LINKTOMAP_SERVICE_TRANSPORT"]
    if mode=="fake":
        sys.addaudithook(policy.loopback_only)
    provider=metered(FakeAnswer if mode=="fake" else ServiceResponses,path,msg["job"],msg["nid"])(mode)
    async def invoke():
        try: return await provider.answer(msg["messages"],msg["system"])
        finally: await provider.close()
    channel.send({"value":asyncio.run(invoke())})

async def answer(messages,system,*,baseline=False):
    job=budget.active_job.get()
    with budget.transaction() as c:
        j=c.execute("SELECT nid FROM cost_jobs WHERE id=? AND status='active'",(job,)).fetchone()
    if baseline or not j or not j[0]: raise RuntimeError("unbound_answer")
    end=time.monotonic()+service_graph.REQUEST_SECONDS
    env=service_graph.worker_env(provider=config.SERVICE_RELATION_TRANSPORT=="openai")
    env["LTM_JOB_DATABASE"]=str(config.DB_PATH)
    proc=GuardedProcess(target="release_service.transport:answer_child",env=env,cwd=config.BACKEND_DIR,deadline=end)
    try:
        proc.start()
        value=await proc.request(dict(job=job,nid=j[0],messages=messages,system=system),timeout=max(.001,end-time.monotonic()))
        return value["value"]
    finally:
        if not proc.close()["tree_terminated"]: raise RuntimeError("answer_tree_unverified")

def install():
    from app import llm
    from . import workers
    service_graph.official_answer=answer
    original_env=service_graph.worker_env
    def worker_env(*,provider=False):
        env=original_env(provider=provider)
        env.pop("LTM_INVITE",None)
        for key in ("LTM_VOLUME", "LTM_VOLUME_ID", "LTM_VOLUME_MODE"):
            if key in os.environ:
                env[key] = os.environ[key]
        if budget.active_job.get():
            env["LTM_APPROVED_JOB"]=budget.active_job.get()
        return env
    service_graph.worker_env=worker_env
    if config.ANSWER_MOCK:
        # Exercise the same guarded answer process and strict response parser in synthetic mode.
        async def stream(messages):
            value=await answer(messages,"한국어로 질문에 정확하게 답하세요. 인용이 있으면 그 부분을 설명하세요. 지도 연결을 판단하지 마세요.")
            yield value["answer"]
            yield f"[[제목: {value['title']}]][[요약: {value['summary']}]]"
        llm.stream_answer_only=stream
