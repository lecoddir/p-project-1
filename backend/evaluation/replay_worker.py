"""Stateful, supervised engine worker. Only its parent writes prediction journals."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import importlib
import inspect
import sys


def _factory(spec):
    module,name=spec["target"].split(":",1)
    value=importlib.import_module(module)
    for part in name.split("."):value=getattr(value,part)
    return value


def serve(channel,payload):
    from .runner import freeze, metadata_for, no_network
    from app.graph_engines.interface import EngineRequest, Turn
    from collections.abc import MutableMapping
    from app import config
    engine=None
    loop=asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def parent_metadata(*args,**kwargs):
        return channel.call({"event":"metadata","args":args,"kwargs":kwargs})

    async def evidence_rpc(stage, body, timeout):
        import time
        from app.graph_engines.proposed.engine import TransientTransport
        reply = channel.call({"event": stage, "body": body, "deadline": time.monotonic()+timeout})
        if reply["kind"] == "transient":
            raise TransientTransport()
        if reply["kind"] == "error":
            from app.graph_engines.proposed.evidence import Invalid
            raise Invalid(reply["category"], **reply.get("details",{}))
        return reply["value"]

    async def invoke(value):
        return await value if inspect.isawaitable(value) else value

    try:
        with no_network(payload.get("offline",True)), redirect_stdout(sys.stderr):
            while True:
                message=channel.recv()
                if message is None:break
                try:
                    op=message["op"]
                    if op=="init":
                        for key,value in message["settings"].items():setattr(config,key,value)
                        from pathlib import Path
                        config.JUDGE_WEIGHTS=Path(message["weights_path"])
                        spec=message["factory"]
                        options=dict(spec["kwargs"])
                        if message.get("evidence_rpc"):
                            options["transport"] = evidence_rpc
                        if message.get("parent_metadata"):options["metadata_provider"]=parent_metadata
                        engine=loop.run_until_complete(invoke(_factory(spec)(*spec["args"],**options)))
                        channel.send({"ok":True})
                    elif op=="restore":
                        store=getattr(engine,"metadata_by_turn",None)
                        if isinstance(store,MutableMapping):
                            for row in message["metadata"]:store[row["turn_id"]]=row["metadata"]
                        channel.send({"ok":True})
                    elif op=="predict":
                        raw=message["request"]
                        request=EngineRequest(session_id=raw["session_id"],turn_id=raw["turn_id"],
                            question=raw["question"],answer=raw["answer"],prefix=tuple(Turn(**row) for row in raw["prefix"]),
                            previous_graph=tuple(freeze(row) for row in raw["previous_graph"]),config=freeze(raw["config"]))
                        context = message.get("state_context", {})
                        result=loop.run_until_complete(engine.predict(request, **context))
                        channel.send({"result":result,"metadata":metadata_for(engine,request.turn_id)})
                    else:raise ValueError("unknown_worker_operation")
                except BaseException as exc:
                    channel.send({"worker_error":type(exc).__name__,"cancelled":isinstance(exc,asyncio.CancelledError)})
    finally:
        loop.close()
