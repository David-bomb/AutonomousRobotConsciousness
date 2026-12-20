"""Какие исходы в дополнительном учебном банке меняет ровно одна команда."""
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
from protocol import HERE,course,digest,read
from service_postskills48 import OUT,source,mask
import sys

def complete(rec,need):
    return not need or (("F" not in need or rec["refuels"]>0) and ("R" not in need or rec["repairs"]>0))

def rowsummary(row,tape,trials,cache,local):
    need=row["required"]
    name=row["name"]
    assert tape["name"]==name and "train" in name
    got=tape["success"]
    if got:assert complete(tape,need)
    stats=Counter(maps=1,won=got,failed=1-got,had_required=int(complete(tape,need)),
                  alternatives=len(trials),visits=int(bool(tape["services"])))
    matching=cache["index"]==local
    obs=cache["head"][matching][:,552:615].reshape(-1,9,7)
    visible=obs[:,:,5:].sum((1,2))>0
    at=obs[:,4,5:].sum(1)>0
    before=~np.maximum.accumulate(visible)
    q=cache["q"][matching]
    a=cache["action"][matching]
    gap=q.max(1,keepdims=True)-q
    runner=np.argsort(-q,axis=1,kind="stable")[:,1]
    assert len(trials)==7*len(a)
    assert np.array_equal(np.arange(len(a)),cache["step"][matching])
    assert np.array_equal(np.argwhere(mask(cache)[matching]),np.array([p[:2]for p in trials]))
    early=False
    win=[]
    lose=[]
    for i,c,t in trials:
        assert t["name"]==name and t["commands"].startswith(tape["commands"][:i]+str(c))
        assert t["steps"]==len(t["commands"])
        early=early or complete(t,need)
        if t["success"]:
            assert complete(t,need) and .85<=t["actual_return"]<=1.
            win.append((i,c))
        else:
            assert t["actual_return"]==0.
            lose.append((i,c))
    stats.update(alternative_wins=len(win))
    if got:
        stats.update(original_risk=int(bool(lose)),harmful=len(lose))
    else:
        def anycase(fn):return int(any(fn(i,c)for i,c in win))
        stats.update(rescue=int(bool(win)),successful_changes=len(win),possible_required=int(early),got_service_only=int(early and not win),
            first=anycase(lambda i,c:i==0),later=anycase(lambda i,c:i>0),visible=anycase(lambda i,c:visible[i]),
            before=anycase(lambda i,c:before[i]),only_before=int(bool(win)and all(before[i]for i,c in win)),
            on=anycase(lambda i,c:at[i]),gap10=anycase(lambda i,c:gap[i,c]<=.10),
            standard=anycase(lambda i,c:i==0 or c==runner[i] or gap[i,c]<=.50))
    return stats

def aggregate(n):
    assert n in (200,400,600,800,1000)
    rows,tapes=source()
    rec=read(OUT/"registration.json")
    assert rec["code"]==digest(HERE/"service_postskills48.py")
    totals=defaultdict(Counter)
    files={}
    for start in range(0,n,20):
        f=OUT/f"{start:04d}.npz"
        files[f.name]=digest(f)
        with np.load(f,allow_pickle=False)as data:
            cache={k:data[k]for k in data.files}
        for i in range(start,start+20):
            g=OUT/f"{i:04d}.json.gz"
            saved=json.loads(gzip.decompress(g.read_bytes()))
            files[g.name]=digest(g)
            row=rows[i]
            assert saved["task"]==row["task_id"]
            s=rowsummary(row,tapes[i],saved["records"],cache,i)
            tags=["all",row["family"],"need-"+row["required"],"level-"+str(row["band"])]
            if row["required"]:tags.extend(["mandatory","mandatory-"+str(row["band"])])
            for k in tags:totals[k].update(s)
    if n==1000:
        ref=read(OUT/"result.json")
        assert files==ref["files"] and ref["registration"]==digest(OUT/"registration.json")
        for a,b in (("won","original"),("rescue","rescue_parents"),("successful_changes","rescue_win"),("alternatives","alternatives")):
            assert totals["all"][a]==ref["counts"][b]
    result=dict(driver=digest(Path(__file__)),registration=digest(OUT/"registration.json"),prefix=n,files=files,counts=totals,
        scope="One alteration before the first repeat of the full observation. Count parents, not steps. For mandatory maps possible_required means some alternative collected each required type, not necessarily in a useful order or before a successful finish. No claim about feasibility after multiple changes.")
    course.register(OUT/f"analysis-{n}.json",result)
    for k in ("all","mandatory"):print(k,dict(totals[k]),flush=True)
if __name__=="__main__":aggregate(int(sys.argv[1]))
