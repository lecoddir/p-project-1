"""Trusted admission and offline factories for 7-A3. No external provider entry point."""
import json
import os
from pathlib import Path
from .dataset_loader import require
from .team_isolation import APPROVED_BUNDLES, MODELS

BASE = "baseline_openai_replay"
MODELS_ORDER = (BASE, "ecp_v1", "mhrp_v1", "gasp_v1", *MODELS)
VERSION = "linktomap-eval100-v1.0.0"
INPUT_PIN = "33f6ed16f2b20acc49ce8a88db5c59f1633d84cbb327d1109951c524fc35330a"
# An operator-reviewed deployment must pin the full external grant (including exact roots).
# This preparation distribution does not contain an activation key, digest or provider.
ISSUED_GRANT_SHA256 = None

def admit_official(grant_bytes):
    from .dataset_loader import sha
    require(ISSUED_GRANT_SHA256 is not None, "official evaluation disabled: no operator grant")
    require(isinstance(grant_bytes,bytes) and sha(grant_bytes)==ISSUED_GRANT_SHA256,"unissued grant")
    grant = json.loads(grant_bytes)
    fields = {"campaign","dataset","input_sha256","zip_sha256","code_sha256","engine_config_sha256",
              "bundle_sha256","models","repeat_ids","order_sha256","input_root","output_root","scoring_root",
              "post_limit","nano_usd_limit","external_fields","external_consent_sha256","provider","approved"}
    from .dataset_loader import FINAL_ZIP_SHA256
    require(set(grant)==fields and grant["approved"] is True and grant["dataset"]==VERSION and
            grant["zip_sha256"]==FINAL_ZIP_SHA256 and grant["input_sha256"]==INPUT_PIN and
            tuple(grant["models"])==MODELS_ORDER and grant["bundle_sha256"]==APPROVED_BUNDLES,
            "grant basis mismatch")
    require(isinstance(grant["repeat_ids"],list) and grant["repeat_ids"] in ([1],[1,2],[1,2,3])
            and all(type(grant[k]) is int and grant[k]>0 for k in ("post_limit","nano_usd_limit"))
            and all(isinstance(grant[k],str) and len(grant[k])==64 and all(c in "0123456789abcdef" for c in grant[k])
                    for k in ("code_sha256","engine_config_sha256","order_sha256","external_consent_sha256"))
            and grant["provider"]=={"model":"gpt-6-luna","effort":"none","tier":"default","store":False,
                                    "background":False,"tools":[],"external_concurrency":1}
            and grant["external_fields"]==["current_qa","selected_prior_qa","own_metadata_graph_conditions"],
            "invalid grant scope")
    roots=[Path(grant[k]) for k in ("input_root","output_root","scoring_root")]
    require(all(p.is_absolute() for p in roots) and all(not p.resolve().is_relative_to(q.resolve())
            for i,p in enumerate(roots) for j,q in enumerate(roots) if i!=j),"overlapping grant roots")
    return grant

def baseline_with_onnx():
    from app.graph_engines.registry import create_engine
    from app.judge import Judge
    return CheckpointedBaseline(create_engine(BASE,offline=True,local_judge=Judge()))

class CheckpointedBaseline:
    """Retain the exact quantized-batch output; re-encoding a prefix can change a review flag."""
    def __init__(self,engine):
        self.engine=engine
        self.metadata_by_turn=engine.metadata_by_turn
        self.fresh=True

    async def predict(self,request):
        import base64
        import numpy as np
        cache=self.engine._embeddings
        if self.fresh:
            for turn in request.prefix:
                item=self.metadata_by_turn[turn.turn_id]
                for key,encoded in item["campaign_vector_delta"].items():
                    require(key not in cache,"duplicate baseline vector checkpoint")
                    vectors=tuple(np.frombuffer(base64.b64decode(v,validate=True),dtype="<f4").copy() for v in encoded)
                    require(len(vectors)==2 and all(v.shape==(384,) and np.isfinite(v).all() for v in vectors),
                            "invalid baseline vector checkpoint")
                    cache[key]=vectors
            self.fresh=False
        before=set(cache)
        result=await self.engine.predict(request)
        extra={}
        for key in sorted(set(cache)-before):
            pair=cache[key]
            require(all(v.dtype==np.float32 and v.shape==(384,) for v in pair),"baseline vector layout")
            extra[key]=[base64.b64encode(v.astype("<f4",copy=False).tobytes()).decode("ascii") for v in pair]
        self.metadata_by_turn.setdefault(request.turn_id,{})["campaign_vector_delta"]=extra
        return result

def window_spec(engine):
    require(engine in MODELS_ORDER,"unknown campaign model")
    options={"uses_local_onnx":engine in (BASE,"mhrp_v1","gasp_v1")}
    if engine in MODELS:
        require(os.name=="posix","native team models require verified WSL bundle")
        bundle=Path("/tmp")/("linktomap-7a2-"+str(os.getuid()))/MODELS[engine]
        args=[engine,str(bundle),APPROVED_BUNDLES[engine]]
        target="evaluation.team_engine:create_team_engine"
        options.update(bundle_sha256=APPROVED_BUNDLES[engine])
    elif engine==BASE:
        target="evaluation.campaign_spec:baseline_with_onnx"
        args=[]
    else:
        target="app.graph_engines.registry:create_engine"
        args=[engine]
    return {"target":target,"args":args,"kwargs":{}},options

def validate_window(engine,factory,config,sessions,count,offline):
    expect,settings=window_spec(engine)
    require(offline is True and factory==expect and config==settings and type(count) is int and 1<=count<=60
            and isinstance(sessions,list) and len(sessions)==1,"pinned synthetic campaign window required")

def observe_wire(manifest,key,value):
    from .process_guard import MAX_MESSAGE_BYTES
    envelope=({"__guard_request__":True,"value":value} if key=="predict_request" else {"__guard_result__":value})
    size=len(json.dumps(envelope,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode())+1
    require(size<=MAX_MESSAGE_BYTES,"guard limit")
    maxima=manifest.setdefault("predict_wire_peak_bytes",{})
    maxima[key]=max(maxima.get(key,0),size)

