"""Inside the private PID/mount/network namespace only. Host protocol is JSON lines."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib


def pack_bytes(value):
    return base64.b64encode(zlib.compress(value, 1)).decode("ascii")


def unpack_bytes(value):
    blob = zlib.decompressobj()
    raw = blob.decompress(base64.b64decode(value, validate=True), 16*1024*1024)
    if not blob.eof or blob.unused_data or blob.unconsumed_tail:
        raise ValueError("invalid bounded checkpoint")
    return raw


def encode_array(a):
    return [a.dtype.str, list(a.shape), pack_bytes(a.tobytes(order="C"))]


def decode_array(record):
    import numpy as np
    dtype, shape, data = record
    if np.dtype(dtype).kind not in "biuf":
        raise ValueError("invalid checkpoint dtype")
    return np.frombuffer(unpack_bytes(data), dtype=dtype).reshape(shape).copy()


def edges_and_node(db, node):
    edges = db.edges_for_target(node["id"])
    detail = node.get("judge_detail") or {}
    if isinstance(detail,str):
        detail = json.loads(detail)
    return {"physical_id":node["id"],"position":node["seq"],
            "ui_edges":[{k:e.get(k) for k in ("source_id","kind","status","origin")} for e in edges],
            "path":"L1" if detail.get("experiment")=="L1" and detail.get("mode")=="model" else "fallback_or_failure",
            "selected_candidates":[x["seq"] for x in detail.get("candidates",[]) if x.get("selected")]}


class Inseong:
    def __init__(self):
        from queue import Queue
        from threading import Thread
        import run_baseline
        self.commands, self.results = Queue(), Queue()
        class Endpoint:
            recv = self.commands.get
            send = self.results.put
        thread = Thread(target=run_baseline.worker,args=(Endpoint(),"/model/backend","/work/db","model"),daemon=True)
        thread.start()
        status, settings = self.results.get()
        if status!="ready" or settings["variant"]!="L1" or settings["mode"]!="model":
            raise RuntimeError("native L1 initialization failed")
        from app import config, db, main
        self.db,self.config,self.judge=db,config,main.holder.judge
        self.settings=settings

    def reset(self):
        self.sid=self.db.create_session("A001")["id"]

    def snapshot(self):
        # All native DB rows and ordered pair/chunk LRU entries survive a restart.
        path=Path("/work/native_snapshot.db")
        if path.exists():path.unlink()
        with self.db.connect() as c:
            c.execute("VACUUM INTO ?",(str(path),))
        return {"db":pack_bytes(path.read_bytes()),
                "pairs":[[list(k),encode_array(v)] for k,v in self.judge.pairs.items()],
                "parts":[[k,encode_array(v)] for k,v in self.judge.parts.items()]}

    def restore(self, state):
        from collections import OrderedDict
        for suffix in ("-wal","-shm"):
            Path(str(self.config.DB_PATH)+suffix).unlink(missing_ok=True)
        self.config.DB_PATH.write_bytes(unpack_bytes(state["db"]))
        self.judge.pairs=OrderedDict((tuple(k),decode_array(v)) for k,v in state["pairs"])
        self.judge.parts=OrderedDict((k,decode_array(v)) for k,v in state["parts"])
        self.sid=next(r["id"] for r in self.db.list_sessions() if r["title"]=="A001")

    def turn(self, position, row):
        self.commands.put(("turn","A001",row))
        kind, response=self.results.get()
        if kind!="result":
            raise RuntimeError("native worker protocol")
        pred, timer=response
        with self.db.connect() as conn:
            rec=conn.execute("SELECT id FROM nodes WHERE session_id=? AND seq=?",(self.sid,position)).fetchone()
        node=self.db.get_node(rec["id"])
        diag=edges_and_node(self.db,node)
        diag["cache_sizes"]=[len(self.judge.pairs),len(self.judge.parts)]
        return {"parents":pred["parents"],"status":pred["status"],"native_id":pred["turn_id"],
                "native_ms":timer["elapsed_ms"],"diagnostics":diag}


class Eunpyo:
    def __init__(self):
        import textwrap
        code=Path("/model/predict_e5.py").read_bytes()
        if hashlib.sha256(code).hexdigest()!="7200c426cf07fe7eb332518ebf4eceda92183c620bc5e7b86750b47148a9bab3":
            raise ValueError("native source pin")
        lines=code.decode("utf-8-sig").splitlines(keepends=True)
        def block(start,end):
            return textwrap.dedent("".join(lines[start-1:end]))
        env={}
        # Whole-input I/O and the outer loops are the only replaced boundaries.
        exec(compile(block(6,9)+block(12,15)+block(20,40),"/model/predict_e5.py","exec"),env)
        self.globals=env
        self.new_cache=compile(block(44,44),"<native session>","exec")
        self.step=compile(block(47,61),"<native turn>","exec")
        self.decision=compile(block(59,59),"<native threshold and argmax>","exec")
        self.settings={"classifier":type(env["clf"]).__name__,"threshold_hex":float(env["thr"]).hex(),
                       "ngram_range":list(env["vec"].ngram_range),"analyzer":env["vec"].analyzer,
                       "classifier_n_jobs":env["clf"].get_params().get("n_jobs"),
                       "booster_num_threads":env["clf"].booster_.params.get("num_threads")}
        if self.settings["threshold_hex"]!=(0.49999999999999994).hex() or self.settings["classifier"]!="LGBMClassifier" or self.settings["analyzer"]!="char_wb" or self.settings["ngram_range"]!=[2,4]:
            raise ValueError("native model identity mismatch")

    def reset(self):
        values={}
        exec(self.new_cache,self.globals,values)
        self.st=values["st"]

    def snapshot(self):
        state={k:self.st[k] for k in ("user","assistant","alen")}
        for key in ("tok_u","tok_a"):state[key]=[sorted(v) for v in self.st[key]]
        for key in ("Eu","Ea"):state[key]=[encode_array(v) for v in self.st[key]]
        for key in ("U","A"):
            state[key]=[[list(v.shape),encode_array(v.data),encode_array(v.indices),encode_array(v.indptr)] for v in self.st[key]]
        return state

    def restore(self,state):
        from scipy.sparse import csr_matrix
        self.st={k:list(state[k]) for k in ("user","assistant","alen")}
        for k in ("tok_u","tok_a"):self.st[k]=[set(x) for x in state[k]]
        for k in ("Eu","Ea"):self.st[k]=[decode_array(v) for v in state[k]]
        for k in ("U","A"):
            self.st[k]=[csr_matrix(tuple(decode_array(a) for a in v[1:]),shape=tuple(v[0])) for v in state[k]]

    def turn(self,position,row):
        values=dict(st=self.st,i=position-1,t=row,s={"session_id":"A001"},out_turns=[],timings=[])
        # Comprehensions in the original top-level loop resolve against one shared namespace.
        env=dict(self.globals,**values)
        exec(self.step,env)
        pred=env["out_turns"][0]
        diag={"cache_size":len(self.st["Eu"]),"embedding_dtype":self.st["Eu"][-1].dtype.str}
        if "X" in env:
            x=env["X"]; p=env["p"]
            diag.update(feature_dtype=x.dtype.str,feature_shape=list(x.shape),feature_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                        probabilities=p.tolist(),all_below=bool((p<env["thr"]).all()))
        return {"parents":pred["parents"],"native_id":pred["turn_id"],"status":"ok",
                "native_ms":env["timings"][0][2],"diagnostics":diag}


def oracle(engine_id, rows):
    """Runs the original CLI once. Local temp retention permits a read-only DB observation."""
    import runpy
    import tempfile
    import contextlib
    start=time.perf_counter()
    root=Path("/work/oracle")
    root.mkdir()
    data=root/"input/A001/input.json"
    data.parent.mkdir(parents=True)
    data.write_text(json.dumps({"session_id":"A001","turns":rows},ensure_ascii=False))
    if engine_id=="team_inseong_l1":
        native_temp=tempfile.TemporaryDirectory
        class Kept:
            def __enter__(self):return str(root/"sqlite")
            def __exit__(self,*args):pass
        def temp(*a,**kw):
            return Kept() if kw.get("prefix")=="linktomap_eval_" else native_temp(*a,**kw)
        tempfile.TemporaryDirectory=temp
        script="/model/run_baseline.py"
        sys.argv=[script,"--backend","/model/backend","--input",str(root/"input"),"--out",str(root/"out"),"--mode","model"]
        if len(rows)>=5:
            with contextlib.redirect_stdout(sys.stderr):runpy.run_path(script,run_name="__main__")
            res=json.loads((root/"out/predictions.json").read_bytes())["sessions"][0]["turns"]
            timings=json.loads((root/"out/run_log.json").read_bytes())["sessions"][0]["turns"]
            settings=json.loads((root/"out/run_meta.json").read_bytes())["settings"]
            source="submitted_cli"
        else:
            # The CLI's file validator rejects fewer than five turns. The CLI's
            # original worker accepts exactly this short prefix, with no filler.
            import run_baseline, multiprocessing
            proc,pipe,settings=run_baseline.start(multiprocessing.get_context("spawn"),"/model/backend",str(root/"sqlite"),"model")
            res,timings=[],[]
            try:
                for row in rows:
                    pipe.send(("turn","A001",row))
                    kind,(result,timer)=pipe.recv()
                    if kind!="result":raise RuntimeError("short oracle worker")
                    res.append(result);timings.append(timer)
            finally:run_baseline.stop(proc,pipe)
            source="submitted_sqlite_worker_below_cli_minimum"
        tempfile.TemporaryDirectory=native_temp
        if settings["variant"]!="L1":raise ValueError("oracle non-L1")
        sys.path.insert(0,"/model/backend")
        os.environ["DATA_DIR"]=str(root/"sqlite")
        from app import db
        with db.connect() as conn:
            ids=[r["id"] for r in conn.execute("SELECT id FROM nodes ORDER BY seq")]
        for r,physical,t in zip(res,ids,timings,strict=True):
            r["diagnostics"]=edges_and_node(db,db.get_node(physical))
            r["native_ms"]=t["elapsed_ms"]
    else:
        source="submitted_cli_with_passive_feature_observation"
        script="/model/predict_e5.py"
        sys.argv=[script,str(data),str(root/"out.json"),str(root/"time.json")]
        # Passive tracing only at the native feature return and native parent-selection line.
        observed={}
        def trace(frame,event,arg):
            if frame.f_code.co_filename!=script:return None
            if event=="line" and frame.f_lineno==60:
                loc=frame.f_locals
                diag={"cache_size":len(loc["st"]["Eu"]),"embedding_dtype":loc["st"]["Eu"][-1].dtype.str}
                if loc["i"]:
                    x=loc["X"];p=loc["p"]
                    diag.update(feature_dtype=x.dtype.str,feature_shape=list(x.shape),feature_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                                probabilities=p.tolist(),all_below=bool((p<loc["thr"]).all()))
                observed[loc["t"]["turn_id"]]=diag
            return trace
        sys.settrace(trace)
        try:
            with contextlib.redirect_stdout(sys.stderr):runpy.run_path(script,run_name="__main__")
        finally:sys.settrace(None)
        res=json.loads((root/"out.json").read_bytes())[0]["turns"]
        timers=json.loads((root/"time.json").read_bytes())["per_turn"]
        for r,t in zip(res,timers,strict=True):
            r.update(status="ok",native_ms=t["ms"],diagnostics=observed[r["turn_id"]])
    return {"rows":res,"oracle_wall_seconds":time.perf_counter()-start,"oracle_path":source}


def serve():
    import contextlib
    engine_id,purpose=sys.argv[1:]
    # The bridge also fails closed if launched directly, even before model imports.
    if os.getpid()!=1 or not Path("/model").is_dir() or Path("/mnt").exists() or os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("isolated namespace required")
    sys.path.insert(0,"/model")
    os.chdir("/model")
    out=sys.stdout
    def emit(obj):
        print(json.dumps(obj,ensure_ascii=False,allow_nan=False),file=out,flush=True)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            start=time.perf_counter()
            engine=None
            if purpose in ("adapter","fallback","trace-adapter"):
                engine=Inseong() if engine_id=="team_inseong_l1" else Eunpyo()
            elif purpose=="decision" and engine_id=="team_eunpyo_lgbm_e5":
                engine=Eunpyo()
            emit({"ready":True,"model_init_seconds":time.perf_counter()-start,
                  "settings":engine.settings if engine else {}})
            processed=0
            initialized=False
            for line in sys.stdin.buffer:
                r=json.loads(line)
                if purpose=="probe":
                    if r.get("op")=="hold":
                        child=os.fork()
                        if child==0:
                            time.sleep(8)
                            os._exit(0)
                        emit({"child_started":True})
                        time.sleep(8)
                        os.waitpid(child,0)
                    emit({"empty_environment":not any(k in os.environ for k in ("OPENAI_API_KEY","ANTHROPIC_API_KEY","WSL_INTEROP")),
                          "mounted_roots":sorted(x.name for x in Path("/").iterdir())})
                elif purpose=="decision":
                    import numpy as np
                    p=np.array(r["probabilities"],dtype=np.float64)
                    env=dict(engine.globals,cands=list(range(-1,len(p)-1)),p=p)
                    exec(engine.decision,env)
                    emit({"selected":env["sel"],"threshold":env["thr"].hex(),"classifier_called":False})
                elif purpose in ("oracle","trace-oracle"):
                    result=oracle(engine_id,r["rows"])
                    if purpose=="trace-oracle":
                        result["features"]=[json.loads(line) for line in Path("/work/l1-heads.jsonl").read_bytes().splitlines()]
                    emit(result)
                    break
                elif r["op"]=="session" and not initialized:
                    start=time.perf_counter()
                    if "checkpoint" in r:
                        state=json.loads(unpack_bytes(r["checkpoint"]))
                        engine.restore(state)
                        processed=r["position"]
                    else:engine.reset()
                    initialized=True
                    emit({"session_init_seconds":time.perf_counter()-start})
                elif r["op"]=="turn" and initialized and r["position"]==processed+1:
                    processed+=1
                    if purpose=="fallback" and processed==2:
                        def injected_failure(*args):
                            raise RuntimeError("synthetic injected local inference error")
                        engine.judge.decide=injected_failure
                    native=engine.turn(processed,r["row"])
                    if purpose=="trace-adapter" and processed>1:
                        native["diagnostics"]["feature_trace"]=json.loads(Path("/work/l1-heads.jsonl").read_bytes().splitlines()[-1])
                    native["checkpoint"]=pack_bytes(json.dumps(engine.snapshot(),ensure_ascii=False,separators=(",",":")).encode())
                    emit(native)
                else:raise ValueError("unexpected native operation")
    except BaseException as exc:
        emit({"failure":type(exc).__name__})
        return 1
    return 0


if __name__=="__main__":
    sys.exit(serve())

