"""Mounted as sitecustomize only for the separate, offline L1 feature trace."""
import hashlib
import json
import sys
import threading


def observe(frame,event,result):
    if event!="return" or frame.f_code.co_name!="predict" or frame.f_code.co_filename!="/model/backend/app/listwise.py":
        return
    import numpy as np
    data=frame.f_locals
    def signature(value):
        arr=np.asarray(value)
        return [arr.dtype.str,list(arr.shape),hashlib.sha256(arr.tobytes(order="C")).hexdigest()]
    row={"features":signature(data["x"]),"heads":{key:[signature(a) for a in val] for key,val in data["h"].items()},
         "selection":signature(result),"combined_rank":signature(data["score"]) if "score" in data else None}
    with open("/work/l1-heads.jsonl","a",encoding="utf-8") as out:
        out.write(json.dumps(row,separators=(",",":"))+"\n")


if __name__=="sitecustomize":
    sys.setprofile(observe)
    threading.setprofile(observe)

