import os, time, hashlib, json, csv
from pathlib import Path
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
assert len(os.sched_getaffinity(0))==4
import torch
from milk_asr import Skim,__version__
from unique import queue
from fast_cpu import process,fold
from evaluate import errors,words

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert __version__=="0.5.3"
    print("HOST",next(x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),torch.__version__)
    data=queue()
    idx=sorted(range(256),key=lambda i:len(data[i][1]))
    engine=Skim(device="cpu",model_id=str(Path("skim").resolve()),local_files_only=True)
    model=fold(engine.model)
    def call(xs,on):
        return process(model,engine.processor,xs,4,True,timestamps=on)
    warm=[data[i][1] for i in idx[120:124]]
    for on in [False,True]:call(warm,on)
    results={k:[None]*256 for k in [True,False]}
    times={True:0.,False:0.}
    with open('cpu_pairs.csv','w',newline='') as f:
        w=csv.writer(f, lineterminator="\n")
        w.writerow(['batch','audio_s','first','on_s','off_s','text_diff','route_diff'])
        for j in range(64):
            group=idx[4*j:4*j+4]
            xs=[data[i][1] for i in group]
            order=(True,False) if j%4 in (0,3) else (False,True)
            row={}
            for on in order:
                start=time.perf_counter()
                out=call(xs,on)
                row[on]=time.perf_counter()-start
                times[on]+=row[on]
                for i,o in zip(group,out,strict=True):
                    results[on][i]=o
                    if not on:assert o[2]==[]
            diffs=[sum(results[True][i][k]!=results[False][i][k] for i in group) for k in (0,1)]
            w.writerow([j,sum(map(len,xs))/16000,'on' if order[0] else 'off',row[True],row[False],*diffs])
            f.flush()
            if (j+1)%8==0: print('BATCHES',j+1,times,flush=True)
    refs=[words(t) for _,_,t in data]
    for on,rows in results.items():
        text=[r[:2] for r in rows]
        print("RESULT",on,times[on],sum(errors(ref,words(o[0])) for ref,o in zip(refs,rows)),sum(map(len,refs)),hashlib.sha256(json.dumps(text,sort_keys=True).encode()).hexdigest(),hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
if __name__=="__main__":main()
