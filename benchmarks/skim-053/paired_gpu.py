import torch,hashlib,json,time
from adapter import load
from skim_fast import pipeline
from unique import queue
from evaluate import words,errors

def digest(out):
    return hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    assert "T4" in torch.cuda.get_device_name()
    print('DEVICE',torch.cuda.get_device_name(),torch.__version__)
    data=queue()
    xs=[x for _,x,_ in data]
    refs=[words(t) for _,_,t in data]
    m,p=load("skim","skim")
    sec=sum(map(len,xs))/16000
    expected=None
    for j in range(7):
        for on in ((True,False) if j in (0,1,4,5) else (False,True)):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            out=pipeline(m,p,xs,timestamps=on)
            torch.cuda.synchronize()
            t=time.perf_counter()-start
            peak=torch.cuda.max_memory_allocated()
            if not on:assert all(not row[2] for row in out)
            if expected is None:expected=out
            diff=[sum(a[k]!=b[k] for a,b in zip(expected,out,strict=True)) for k in (0,1)]
            edits=sum(errors(a,words(b[0])) for a,b in zip(refs,out,strict=True))
            print('MEASURE',json.dumps(dict(pair=j,timestamps=on,elapsed=t,rtfx=sec/t,peak=peak,errors=edits,words=sum(map(len,refs)),text_changes=diff[0],route_changes=diff[1],text_route_hash=digest([o[:2] for o in out]),output_hash=digest(out))),flush=True)
if __name__=='__main__':main()
