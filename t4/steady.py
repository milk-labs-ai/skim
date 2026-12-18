"""Steady-state paired latency on the same batch after warmups."""
import sys
import statistics
import time
from adapter import load, run, torch
from corpus import load as audio

@torch.inference_mode()
def main(name):
    torch.set_num_threads(4)
    print("DEVICE",name,torch.cuda.get_device_name())
    assert 'T4' in torch.cuda.get_device_name()
    rows=audio()
    m,p=load(name,name)
    ids=sorted(range(1,65),key=lambda i:abs(len(rows[i][1])-96000))[:32]
    print("WINDOW",name,ids)
    for size in (1,2,4,8,16,32):
        xs=[rows[i][1] for i in ids[:size]]
        seconds=sum(map(len,xs))/16000
        a=run(name,m,p,xs,reuse=False)
        assert a==run(name,m,p,xs,reuse=True)
        times=[[],[]]
        peak=[[],[]]
        for j in range(4):
            for k in (j%2,1-j%2):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
                result=run(name,m,p,xs,reuse=bool(k))
                torch.cuda.synchronize()
                times[k].append(time.perf_counter()-start)
                peak[k].append(torch.cuda.max_memory_allocated())
                assert result==a
        t,u=map(statistics.median,times)
        print("STEADY",name,size,seconds,t,u,seconds/t,seconds/u,t/u,max(peak[0]),max(peak[1]),times)
if __name__=="__main__":
    main(sys.argv[1])
