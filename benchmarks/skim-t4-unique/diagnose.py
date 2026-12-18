"""Post-test comparison using the identical sorted groups and unmodified adapter."""
import csv
import torch
from unique import queue
from test_unique import sha
from adapter import load,run
from t4 import grouped
import skim_fast
torch.set_num_threads(4)
with torch.inference_mode():
    data=queue()
    x=[row[1] for row in data]
    m,p=load("skim","skim")
    with open("clips.csv") as f:
        checks=list(csv.DictReader(f))
    idx=sorted(range(len(x)),key=lambda i:len(x[i]))
    for method in ("batch","cpu_features"):
        if method=="batch":
            out=[None]*len(x)
            for k in range(0,len(idx),64):
                group=idx[k:k+64]
                for i,o in zip(group,grouped(m,p,[x[i] for i in group]),strict=True):out[i]=o
        else:
            skim_fast.frontend=skim_fast.runtime._prepare_model_inputs
            out=skim_fast.pipeline(m,p,x)
        for key in ("base_hash","candidate_hash"):
            print(method,key,[data[i][0] for i,row in enumerate(checks) if sha(out[i])!=row[key]])
    for i,row in enumerate(checks):
        if row["text_equal"]=="False":
            a=run("skim",m,p,[x[i]])[0]
            print("LABEL",row["id"],sha(a)==row["base_hash"],sha(out[i])==row["candidate_hash"],[(u["text"],v["text"]) for u,v in zip(a[2],out[i][2]) if u["text"]!=v["text"]])
