"""Evaluation-only team adapters. The service registry never imports this module."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from .dataset_loader import require
from .team_isolation import MODELS, Jail, check_bundle, file_sha

VERSIONS = {"team_inseong_l1":"submission-B-ver3-L1+bridge.1",
            "team_eunpyo_lgbm_e5":"submission-C-LightGBM-E5+bridge.1"}


def positions(request):
    return [t.turn_id for t in request.prefix] + [request.turn_id]


def native_id(position):
    return f"T{position:03d}"


def mapped_parents(raw, ids):
    require(type(raw) is list and all(type(v) is str for v in raw), "malformed native parents")
    keys = {native_id(i):v for i,v in enumerate(ids,1)}
    mapped=[]
    missing={}
    for value in raw:
        if value=="ROOT":
            mapped.append(value)
        elif value in keys:
            mapped.append(keys[value])
        else:
            # An unmappable native label can look like a perfectly valid common ID.
            marker="__unmapped_native__"+value
            while marker in ids or marker in missing.values():
                if missing.get(value)==marker:break
                marker="_"+marker
            missing[value]=marker
            mapped.append(marker)
    return mapped,missing


def convert(request,engine_id,out):
    ids=positions(request)
    require(out["native_id"]==native_id(len(ids)), "native target mismatch")
    states={"ok":"resolved","review":"pending","failed":"error"}
    status=states[out["status"]]
    parents,missing=mapped_parents(out["parents"],ids)
    diagnostics=dict(raw_native_id=out["native_id"],raw_parents=list(out["parents"]),raw_status=out["status"],
                     native=out["diagnostics"],unmapped=missing,
                     id_mapping={"position":len(ids),"common_id":request.turn_id,
                                 "native_id":out["native_id"],"db_id":out["diagnostics"].get("physical_id")})
    return dict(engine_id=engine_id,session_id=request.session_id,turn_id=request.turn_id,
                parents=parents,status=status,review_required=status=="pending",diagnostics=diagnostics,
                timing={"native_ms":out["native_ms"]},usage={"attempts":[],"unknown_usage":False,
                "external_calls":0,"external_cost_usd":0,"external_tokens_used":False,"local_encoder_tokens":None})


def prefix_digest(previous,turn):
    h=hashlib.sha256(bytes.fromhex(previous))
    h.update(json.dumps([turn.session_id,turn.turn_id,turn.question,turn.answer],ensure_ascii=False,separators=(",",":")).encode())
    return h.hexdigest()


class TeamEngine:
    def __init__(self,engine_id,signature,transport):
        self.engine_id=engine_id
        self.signature=signature
        self.transport=transport
        self.metadata_by_turn={}
        self.session_id=None
        self.seen=[]
        self.digest="00"*32
        self.initialization=transport.receive()
        require(self.initialization["ready"],"native initialization failed")

    async def predict(self,request):
        from app.graph_engines.interface import Turn
        ids=positions(request)
        if self.session_id is None:
            msg={"op":"session"}
            if request.prefix:
                saved=self.metadata_by_turn[request.prefix[-1].turn_id]
                for t in request.prefix:self.digest=prefix_digest(self.digest,t)
                require((saved["engine"],saved["identity"],saved["session_id"],saved["prefix_digest"])==
                        (self.engine_id,self.signature,request.session_id,self.digest),"native checkpoint ownership mismatch")
                msg.update(checkpoint=saved["checkpoint"],position=len(request.prefix))
            init=self.transport.ask(msg)
            self.session_seconds=init["session_init_seconds"]
            self.seen=list(ids[:-1])
            self.session_id=request.session_id
        require(self.session_id==request.session_id and self.seen==ids[:-1],"session or native prefix mismatch")
        # No metadata, graph, path, future text or downstream labels enter the untrusted model.
        row={"turn_id":native_id(len(ids)),"user":request.question,"assistant":request.answer}
        out=self.transport.ask({"op":"turn","position":len(ids),"row":row})
        result=convert(request,self.engine_id,out)
        self.digest=prefix_digest(self.digest,Turn(request.session_id,request.turn_id,request.question,request.answer))
        self.seen.append(request.turn_id)
        self.metadata_by_turn.clear()
        self.metadata_by_turn[request.turn_id]={"engine":self.engine_id,"identity":self.signature,
            "session_id":request.session_id,"prefix_digest":self.digest,"checkpoint":out["checkpoint"]}
        if self.session_seconds is not None:
            result["timing"].update(model_init_seconds=self.initialization["model_init_seconds"],session_init_seconds=self.session_seconds)
            result["diagnostics"]["settings"]=self.initialization["settings"]
            self.session_seconds=None
        return result


def create_team_engine(engine_id,bundle,identity):
    model,vendor=check_bundle(bundle,engine_id,identity)
    return TeamEngine(engine_id,identity,Jail(model,vendor,engine_id))


def supervised_worker(channel,payload):
    from .team_isolation import bind_lifetime
    from .replay_worker import serve
    bind_lifetime(payload["owner_pid"])
    serve(channel,payload)


async def run_team(input_dir,output_dir,engine_id,bundle,*,resume=False,session_ids=None):
    from .runner import run_replay
    require(engine_id in MODELS,"evaluation-only team ID")
    bundle=Path(bundle).resolve()
    signature=file_sha(bundle/"identity.json")
    spec={"target":"evaluation.team_engine:create_team_engine","args":[engine_id,str(bundle),signature],"kwargs":{}}
    return await run_replay(input_dir,output_dir,mode="team-synthetic",offline=True,engine_id=engine_id,
        engine_factory=spec,config={"adapter_version":VERSIONS[engine_id],"bundle_sha256":signature},
        init_timeout=120,turn_timeout=120,run_timeout=900,resume=resume,session_ids=session_ids)


def main():
    parser=argparse.ArgumentParser(description="Replay the pinned independent 7-A2 synthetic inputs in a prepared Linux namespace.")
    parser.add_argument("engine",choices=sorted(MODELS))
    parser.add_argument("inputs",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    asyncio.run(run_team(args.inputs,args.output,args.engine,args.bundle,resume=args.resume))


if __name__=="__main__":main()

