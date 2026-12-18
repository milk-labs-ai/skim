"""Compare unmodified packaged Skim with T4 batch one on exactly 256 recordings."""
import csv, hashlib, json, time, statistics
from pathlib import Path
import torch
from adapter import load,run
from evaluate import words,errors
from unique import queue
import skim_fast

def sha(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    print("DEVICE",torch.cuda.get_device_name(),torch.__version__)
    assert 'T4' in torch.cuda.get_device_name()
    h=hashlib.sha256(Path("skim_fast.py").read_bytes()).hexdigest()
    assert h=="055796274724567e431011882b65814e75f8a03e853122356ce2c64b8387c01f"
    samples=queue()
    x=[a for _,a,_ in samples]
    refs=[words(t) for _,_,t in samples]
    secs=sum(map(len,x))/16000
    n=sum(map(len,refs))
    m,p=load("skim","skim")
    print("LOADED",n,h)
    gold=[]
    for i,a in enumerate(x):
        gold.append(run("skim",m,p,[a])[0])
        if (i+1)%16==0:print("REFERENCE",i+1,flush=True)
    def counts(rows):
        return [errors(ref,words(o[0])) for ref,o in zip(refs,rows,strict=True)]
    ge=counts(gold)
    print("BASE",sum(ge),n,sha(gold))
    with open("passes.csv","w",newline="") as f,open("clips.csv","w",newline="") as cf:
        w=csv.writer(f,lineterminator="\n")
        c=csv.writer(cf,lineterminator="\n")
        w.writerow("pass elapsed_s rtfx peak_bytes baseline_edits edits words text_diff route_diff word_diff digest".split())
        c.writerow("id words base_edits edits base_route route text_equal words_equal base_hash candidate_hash".split())
        times=[]
        for r in range(7):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            out=skim_fast.pipeline(m,p,x,64)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            peak=torch.cuda.max_memory_allocated()
            edits=counts(out)
            diffs=[[samples[i][0] for i,(a,b) in enumerate(zip(gold,out,strict=True)) if a[k]!=b[k]] for k in range(3)]
            if r==0:
                warm=out
                for i,(a,b) in enumerate(zip(gold,out)):
                    c.writerow([samples[i][0],len(refs[i]),ge[i],edits[i],a[1],b[1],a[0]==b[0],a[2]==b[2],sha(a),sha(b)])
                    if a!=b:
                        moved=[(j,l["timestamp"],z["timestamp"]) for j,(l,z) in enumerate(zip(a[2],b[2])) if l!=z]
                        print("DIFF",samples[i][0],a[0]==b[0],a[1],b[1],len(a[2]),len(b[2]),moved[:5])
                cf.flush()
            else:
                times.append(elapsed)
                if out!=warm:print("UNSTABLE",r)
            line=[r,elapsed,secs/elapsed,peak,sum(ge),sum(edits),n,*map(len,diffs),sha(out)]
            print("PASS",line,flush=True)
            w.writerow(line)
            f.flush()
        print("SUMMARY",secs/statistics.median(times),secs/max(times),secs/min(times))
if __name__=="__main__":main()
