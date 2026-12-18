"""Regenerate the paired benchmark summary from CPU and T4 measurements."""
import json,statistics,csv,hashlib
from pathlib import Path
manifest=Path('manifest.csv')
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='47a0e4721450e7c191a4f555d69065cd373fbcc6da432533585a415aeb6ed334'
rows=list(csv.DictReader(manifest.open()))
assert len(rows)==len(set(r["pcm_sha256"] for r in rows))==256
sec=sum(int(r["samples"]) for r in rows)/16000
summary=[]
def add(device,on,off,edits,n):
    print(device,on,off,sec/on,sec/off,on/off,1-off/on,edits,n)
    summary.append([device,sec,on,off,sec/on,sec/off,100*(on/off-1),100*(1-off/on),edits,n,100*edits/n])
pairs=list(csv.DictReader(open('cpu_pairs.csv')))
assert len(pairs)==64 and sum(r['first']=='on' for r in pairs)==32
assert abs(sum(float(r['audio_s']) for r in pairs)-sec)<1e-6
assert not any(int(r[k]) for r in pairs for k in ('text_diff','route_diff'))
cpu=[r.split() for r in Path('cpu.log').read_text().splitlines() if r.startswith('RESULT ')]
assert len(cpu)==2 and cpu[0][3:6]==cpu[1][3:6]
assert cpu[0][6]=='839b6c90b60a495b2a9f2518544b7057a2764e555e54a3b40416c74e6a9d90c4'
print("CPU off faster",sum(float(r['off_s'])<float(r['on_s']) for r in pairs))
add('CPU',float(cpu[0][2]),float(cpu[1][2]),int(cpu[0][3]),int(cpu[0][4]))
gpu=[json.loads(s[8:]) for s in Path("t4.log").read_text().splitlines() if s.startswith("MEASURE ")]
assert len(gpu)==14 and len({(r['pair'],r['timestamps']) for r in gpu})==14
assert len({r['text_route_hash'] for r in gpu})==1
assert all(r['text_changes']==r['route_changes']==0 for r in gpu)
assert len({(r['errors'],r['words']) for r in gpu})==1
assert all(r["output_hash"]=="c3dc572b479acb8e51e03d95ac11d66f1baf327f04e80890b533961ab97f532d" for r in gpu if r['timestamps'])
with open("t4_pairs.csv","w",newline="") as f:
    w=csv.DictWriter(f,lineterminator="\n",fieldnames=list(gpu[0]))
    w.writeheader()
    w.writerows(gpu)
durations=[]
for mode in [True,False]:
    group=[r for r in gpu if r['pair']>0 and r['timestamps']==mode]
    assert len(group)==6
    durations.append(statistics.median(r['elapsed'] for r in group))
    print("T4",mode,min(r['rtfx'] for r in group),max(r['rtfx'] for r in group),max(r['peak'] for r in group))
add('T4',*durations,gpu[0]['errors'],gpu[0]['words'])
with open('summary.csv','w',newline='') as f:
    w=csv.writer(f, lineterminator="\n")
    w.writerow("device audio_s on_s off_s on_rtfx off_rtfx throughput_gain_pct elapsed_reduction_pct edits words wer_pct".split())
    w.writerows(summary)
