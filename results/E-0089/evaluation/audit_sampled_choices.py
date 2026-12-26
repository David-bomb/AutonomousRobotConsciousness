"""Recheck actions on every saved L frame and summarize the registered W/L sampling across all geometries."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from audit_lock import HERE,BR,read,rows,sha

def main():
    run=BR/"runs"
    folders=[run/"LR01p",*sorted(run.glob("LR01t-*"))]
    assert len(folders)==11
    counts=Counter();classes=defaultdict(Counter);views=defaultdict(list);fold=defaultdict(set)
    for folder in folders:
        summary=read(HERE/(folder.name+"-audit.json"))
        index=rows(folder/"index.jsonl")
        assert sha(folder/"index.jsonl")==summary["index_sha256"] and summary["maps"]==len(index)
        for ix in index:
            raw=read(folder/ix["trace"]);role=raw["role"];name=raw["name"]
            assert name not in fold[role];fold[role].add(name)
            with np.load(folder/ix["data"]) as data:
                slots=data["L_slot"];prices=data["L_price"]
                for j,frame in enumerate(raw["L"]["frames"]):
                    t=frame["step"];e=raw["L"]["episode"]
                    chosen=np.array(frame["public"]);wt=frame["weights"];legal=np.array(frame["legal"],dtype=bool)
                    src=e["origins"][t];c=prices[slots==j]
                    if src=="O":
                        chosen=np.where((c==0).any(1),(c==0).argmax(1),chosen)
                    else:
                        assert src=="P"
                    votes=np.bincount(chosen,weights=wt,minlength=8)
                    score=.6*votes+.4*np.eye(8)[frame["base"]]+.02*legal/legal.sum()
                    a=frame["finish"] if frame["finish"]>=0 else np.argmax(np.where(legal,score,-1.))
                    assert int(a)==int(e["moves"][t])
                    counts[role+"_"+src+"_L_frames"]+=1
                for arm in ("W","L"):
                    sr=raw[arm]
                    classes[role][arm+"_SUCCESS"]+=sr["episode"]["status"]=="SUCCESS"
                    classes[role][arm+"_ticks"]+=sr["episode"]["steps"]
                    classes[role][arm+"_duplicate_frame_slots"]+=4-sr["distinct_frames"]
                    views[role,arm].append(sr["episode"]["unique"])
                    counts[arm+"_frames"]+=len(sr["frames"])
    assert [len(fold[k]) for k in ("fit","tune","held")]==[960,100,200] and sum(map(len,fold.values()))==len(set().union(*fold.values()))
    q={role+"/"+arm:np.quantile(v,[.1,.5,.9]).tolist() for (role,arm),v in views.items()}
    result=dict(maps=sum(map(len,fold.values())),frame_counts=dict(counts),paired={k:dict(v) for k,v in classes.items()},
                unique_trip_views_p10_p50_p90=q)
    with (HERE/"LR01t-audit.json").open("x",encoding="utf-8") as file:json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
