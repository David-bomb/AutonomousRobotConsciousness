"""В какие моменты возможно восстановить проигранный обязательный учебный маршрут одной командой."""
from collections import Counter
import gzip
import json
from pathlib import Path
import torch

from service_short_choices import OUT,checked,inspect_ride
from service_short_returns import ROOT,SOURCE,source,verified
from protocol import HERE,course,read,digest


def label(a,b,yes,no):
    assert a or b
    return "both" if a and b else yes if a else no


def summarize(steps,seen):
    return dict(view=label(any(not seen[j] for j in steps),any(seen[j] for j in steps),"before_only","seen_only"),
        time=label(0 in steps,any(j>0 for j in steps),"first_only","later_only"),
        earliest=min(steps),latest=max(steps),nsteps=len(steps))


def measure(mode):
    rows,tapes=source(mode)
    z,(_,_,rew),_=verified(mode)
    kept=checked(mode)
    chosen={v["index"]:v for v in read(OUT/mode/"selected.json")["records"]}
    x=z["head"]
    local=x[:,552:615].reshape(-1,9,7)[:,:,5:].sum((1,2))>0
    idx=z["index"]
    valid=(rew>0).any(1)&~(z["won"]>0)
    counts=Counter()
    records=[]
    for i,(row,t)in enumerate(zip(rows,tapes,strict=True)):
        if not row["required"]:continue
        counts["maps"]+=1
        if t["success"]:
            counts["original"]+=1
            continue
        ii=torch.where(idx==i)[0]
        assert torch.equal(z["step"][ii],torch.arange(len(ii)))
        eligible=torch.where(valid[ii])[0].tolist()
        seen=local[ii].int().cummax(0).values.bool().tolist()
        if not eligible:
            counts["unresolved"]+=1
            assert i not in chosen
            continue
        rec=json.loads(gzip.decompress((ROOT/mode/f"{i:04d}.json.gz").read_bytes()))
        assert rec["task"]==row["task_id"]
        wins=[(j,a,v) for j,a,v in rec["records"] if v["success"]]
        assert [(j,a)for j,a,v in wins]==[tuple(k)for k in torch.nonzero(rew[ii]>0).tolist()]
        pure=set()
        sel=chosen[i]
        change=sel["change"]
        in_kept=(kept["index"]==i)&(kept["change"]>0)
        assert int(in_kept.sum())==1 and int(kept["step"][in_kept])==change
        assert seen[change]==bool(kept["seen"][in_kept])
        for j,a,v in wins:
            conflict,_,info=inspect_ride(row,v,j,a)
            assert bool(info[j][5])==seen[j] and bool(info[j][6])==bool(local[ii[j]])
            counts["wins"]+=1
            counts["conflicts"]+=int(conflict)
            if not conflict:pure.add(j)
        assert change in pure and pure<=set(eligible)
        counts["possible"]+=1
        counts["chosen_before"]+=int(not seen[change])
        counts["chosen_first"]+=int(change==0)
        counts["chosen_near"]+=int(local[ii[change]])
        counts["no_contact_on_prefix"]+=int(not any(seen))
        e=dict(index=i,group=row["group"],selected=change,first_sighting=next((k for k,s in enumerate(seen) if s),None),
            all=summarize(eligible,seen),consistent=summarize(pure,seen))
        for mode_key in ("all","consistent"):
            for kind in ("view","time"):counts[mode_key+"_"+kind+"_"+e[mode_key][kind]]+=1
        records.append(e)
    expected=read(OUT/mode/"result.json")["counts"]
    assert counts["maps"]==400 and counts["maps"]==counts["original"]+counts["unresolved"]+counts["possible"]
    for k in ("before","first","near"):assert counts["chosen_"+k]==expected["mandatory_"+k]
    for k in ("original","possible","unresolved"):assert counts[k]==expected["mandatory_"+k]
    print(mode,dict(counts))
    return dict(source=digest(ROOT/mode/"result.json"),choices=digest(OUT/mode/"result.json"),counts=counts,records=records)


if __name__=="__main__":
    torch.set_num_threads(1)
    course.register(OUT/"timing.json",dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),
        design="Only mandatory training tasks. A single substitution before the first repeated public state. "
        "Seen includes the current window. Consistent excludes conflicting choices on identical observations "
        "in one completed ride. No claim of necessity under more changes or different policies.",
        banks={m:measure(m)for m in ("short","long")}))
