"""Validate the recorded paired sweep. Run from this directory."""
import csv
import math
from pathlib import Path

def check():
    rows=list(csv.DictReader(Path("sweep.csv").open()))
    assert len(rows)==24
    by_key={(r["model"], int(r["batch"]), int(r["reuse"])):r for r in rows}
    for model in ("skim","one"):
        for size in (1,2,4,8,16,32):
            a,b=(by_key[model,size,k] for k in [0,1])
            for r in (a,b):
                assert int(r["reference_words"])==1023
                assert int(r["errors"]) == (31 if model == "skim" else 25)
                assert int(r["text_vs_single"]) == int(r["route_vs_single"]) == 0
                expected = [0,0,1,0,0,1] if model == "skim" else [0,2,2,1,1,1]
                assert int(r["word_output_vs_single"]) == expected[size.bit_length()-1]
                assert math.isclose(float(r["wer_pct"]),100*int(r["errors"])/1023)
                assert math.isclose(float(r["audio_s_per_s"])*float(r["elapsed_s"]),421.994875)
                assert all(int(r[key])==0 for key in r if key.endswith("_vs_same_batch"))
            assert a["errors"]==b["errors"]
    print("All same-batch reuse comparisons match.")

if __name__=="__main__":
    check()
