"""Fixed workload, real beam routing and timestamps. No caching between calls."""
import json,statistics,time,sys,gc
import torch
from adapter import Capture,load,run
from corpus import load as audio
from evaluate import errors,words
import pyarrow.parquet as pq
from milk_asr import policy,runtime

def grouped(m,p,xs):
    view=Capture(m)
    first=runtime.transcribe_batch(view,p,xs,details=True)
    retry_ids=[i for i,r in enumerate(first) if policy.needs_beam(r)]
    retry={}
    if retry_ids:
        beams=policy.decode(m,p,[xs[i] for i in retry_ids],"verbatim",policy.BEAMS,details=True)
        retry=dict(zip(retry_ids,beams,strict=True))
    selected=[policy.select(p,r,retry.get(i)) for i,r in enumerate(first)]
    enc,feat,mask=view.inputs
    logits=m.get_alignment_logits(enc,feat,mask)
    aligned=p.align_word_timestamps([t for t,_ in selected],logits,mask,language="en")
    if any(a["alignment_error"] or a["unaligned_words"] for a in aligned):
        raise RuntimeError("Incomplete alignment")
    return [(t,r,a["chunks"]) for (t,r),a in zip(selected,aligned,strict=True)]

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    print('GPU',torch.cuda.get_device_name(),torch.__version__)
    assert "T4" in torch.cuda.get_device_name()
    data=audio()
    ids=sorted(sorted(range(1,len(data)),key=lambda i:len(data[i][1]))[:64])
    m,p=load("skim","skim")
    refs=pq.read_table("speech.parquet",columns=["text"]).column(0).to_pylist()
    ref=[words(refs[i]) for i in ids]
    seconds=sum(len(data[i][1]) for i in ids)/16000
    print('QUEUE',ids,seconds)
    def measure(case):
        size,sort,group,copies=case
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        queue=ids*copies
        order=list(range(len(queue)))
        if sort:order.sort(key=lambda j:len(data[queue[j]][1]))
        results=[None]*len(queue)
        for i in range(0,len(queue),size):
            idx=order[i:i+size]
            xs=[data[queue[j]][1] for j in idx]
            out=grouped(m,p,xs) if group else run("skim",m,p,xs)
            for j,r in zip(idx,out,strict=True):results[j]=r
        torch.cuda.synchronize()
        return results,time.perf_counter()-start,torch.cuda.max_memory_allocated()
    baseline,elapsed,_=measure((1,False,False,1))
    print('REFERENCE',elapsed,sum(errors(a,words(b[0])) for a,b in zip(ref,baseline)),sum(map(len,ref)))
    def compare(cases):
        records={}
        for r in range(5):
            order=list(cases)
            if r in [2,4]:order.reverse()
            if r==3:order=order[1:]+order[:1]
            if r==4:order=order[-1:]+order[:-1]
            for name in order:
                if r and name not in records:continue
                case=cases[name]
                copies=case[-1]
                try:
                    result,t,mem=measure(case)
                    if not r:
                        diffs=[[i for i,(a,b) in enumerate(zip(baseline*copies,result,strict=True)) if a[k]!=b[k]] for k in range(3)]
                        edits=sum(errors(a,words(b[0])) for a,b in zip(ref*copies,result))
                        records[name]=[result,dict(name=name,case=case,seconds=seconds*copies,edits=edits,words=sum(map(len,ref))*copies,diffs=diffs,peak=mem,times=[])]
                        print("WARM",name,t,[len(x) for x in diffs],edits,mem)
                    else:
                        previous,row=records[name]
                        if previous!=result:raise ValueError('Unstable outputs')
                        row['times'].append(t)
                        row['peak']=max(row['peak'],mem)
                        print("TIME",name,r,t,seconds*copies/t)
                except Exception as e:
                    print("FAIL",name,type(e).__name__,str(e)[:300])
                    records.pop(name,None)
                    gc.collect()
                    torch.cuda.empty_cache()
        for _,row in records.values():
            row['rtfx']=row['seconds']/statistics.median(row['times'])
            row['minimum']=row['seconds']/max(row['times'])
            print("GPU_RESULT",json.dumps(row))
    compare(dict(fifo32=(32,False,False,1),sort32=(32,True,False,1),fifo64=(64,False,False,1),group64=(64,False,True,1),group32=(32,True,True,1),group16=(16,True,True,1)))
    compare(dict(load64=(64,True,True,4),load128=(128,True,True,4),load256=(256,True,True,4)))
if __name__=='__main__':main()
