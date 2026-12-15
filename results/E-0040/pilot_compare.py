"""Registered PH07 deterministic comparisons on untouched pilot names of both banks."""
from collections import Counter
import json
import multiprocessing
import time
import traceback
from run import DATA,HERE,append,bank,dev_job,entries,get_split,init_worker,save,sha,torch
from summarize import pair


def main():
    assert (DATA/"PH05-complete.json").exists()
    torch.set_num_threads(1)
    split=get_split()
    ref=entries(DATA/"PH00-pilot.jsonl")
    all_rows={k:bank(k) for k in ("T00","T01")}
    scores={}
    previous={"PH00":ref}
    for tag,f,ablate in (("PH07s","supervised.pt",False),("PH07r","frozen.pt",False),("PH07a","frozen.pt",True)):
        with (DATA/(tag+"-started.json")).open("x",encoding="utf-8") as file:
            json.dump(dict(start=time.time(),weights=sha(DATA/f),protocol=sha(HERE/"protocol-pilot.md"),
                           code=sha(HERE/"pilot_compare.py")),file)
        try:
            jobs=[(all_rows[k][n],f,ablate) for k in ("T00","T01") for n in split[k]["pilot"]]
            rows=[]
            with multiprocessing.get_context("spawn").Pool(4,initializer=init_worker) as pool:
                for row in pool.imap(dev_job,jobs):
                    append(tag+"-pilot.jsonl",row)
                    rows.append(row)
            assert [r["name"] for r in rows]==[r["name"] for r in ref]
            previous[tag]=rows
            scores[tag]={k:dict(Counter(r["status"] for r in rows if r["bank"]==k)) for k in ("T00","T01")}
            save(tag+"-complete.json",dict(end=time.time(),scores=scores[tag]))
        except BaseException:
            save(tag+"-failed.json",dict(end=time.time(),traceback=traceback.format_exc()))
            raise
    contrasts={}
    for b,a in (("PH00","PH07s"),("PH07s","PH07r"),("PH00","PH07r"),("PH07a","PH07r")):
        contrasts[b+" -> "+a]={}
        for k in ("T00","T01"):
            index=lambda tag:{r["name"]:r for r in previous[tag] if r["bank"]==k}
            contrasts[b+" -> "+a][k]=pair(index(b),index(a))
    save("PH07-comparison.json",dict(scores=scores,pairs=contrasts))
    print(scores)


if __name__=="__main__":
    main()
