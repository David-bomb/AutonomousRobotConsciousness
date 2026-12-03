"""Pair full dev outcomes and archive a reproducibility manifest from recorded runs."""
import json
from pathlib import Path
import numpy as np
import torch
from run_rooms import HERE,ROOT,RUN,DEV,lines,read,digest,save,codes,selected,new_head,teacher_path

def compare(base,other):
    keys=("name","family","moves","status","success")
    b={r["name"]:{k:r[k] for k in keys} for r in base}
    groups={}
    for fam in sorted({r["family"] for r in other})+["all"]:
        rr=[r for r in other if r["family"]==fam or fam=="all"]
        gained=[r["name"] for r in rr if r["success"]>b[r["name"]]["success"]]
        lost=[r["name"] for r in rr if r["success"]<b[r["name"]]["success"]]
        groups[fam]=dict(gained=gained,lost=lost,delta=len(gained)-len(lost),
              changed_trajectories=sum(r["moves"]!=b[r["name"]]["moves"] for r in rr))
    return groups

def main():
    u=read(RUN/"Q05/selected.json")["packet"];candidate=f"Q05/u{u}"
    paths=["Q00-r1","Q03","Q05/u6","Q05/u12","Q06"]
    all_rows={p:lines(RUN/p/"dev.jsonl") for p in paths}
    pairs={f"{a} to {b}":compare(all_rows[a],all_rows[b]) for a,b in
           (("Q00-r1","Q03"),("Q00-r1",candidate),("Q03",candidate),("Q06",candidate))}
    terminations={p:{s:sum(r["status"]==s for r in rows) for s in sorted({r["status"] for r in rows})}
                  for p,rows in all_rows.items()}
    save(HERE/"paired.json",dict(comparisons=pairs,terminations=terminations))
    stages=[f"Q04T/episodes-{n:02}.json" for n in range(2,13)]
    eps=[r for p in ["Q04P/episodes-01.json",*stages] for r in read(RUN/p)]
    hold=set(read(RUN/"Q01/split.json")["hold"])
    assert len(eps)==len({r["name"] for r in eps})==120 and not hold.intersection(r["name"] for r in eps)
    probabilities=read(RUN/"Q02P/delta.json")
    with np.load(RUN/"Q01/hold.npz") as a:
        before=a["y"].sum(1);after=(a["y"]&a["m"]).sum(1)
        with torch.no_grad():
            net=new_head(teacher_path())
            actions=net(*(torch.from_numpy(a[k]) for k in ("x","b","m"))).argmax(-1).numpy()
        idx=np.arange(len(actions));actual=a["y"][idx,actions];base=a["y"][idx,a["old"]]
        permap={}
        for name in sorted(hold):
            mask=a["case"]==name
            permap[name]=dict(n=int(mask.sum()),base=int(base[mask].sum()),teacher=int(actual[mask].sum()),
                              gained=int((mask&~base&actual).sum()),lost=int((mask&base&~actual).sum()))
        save(HERE/"held-by-map.json",permap)
        available=dict(requested=sum(m["requested"] for m in read(RUN/"Q01/hold-maps.json")),
                       n_observed=len(before),admitting_optimal=int((after>0).sum()),
                       prehist=np.bincount(before,minlength=9).tolist(),
                       posthist=np.bincount(after,minlength=9).tolist())
    out=dict(hold=available,teacher_pilot=probabilities,rl_pilot=read(RUN/"Q04P/delta-01.json"),
             teacher=read(RUN/"Q02T/selected.json"),phases={p:read(RUN/p/"summary.json") for p in paths},
             train_episodes=len(eps),held_maps_in_rl=0)
    save(HERE/"summary.json",out)
    files=codes()
    for path in (DEV,selected(),RUN/candidate/"dev.jsonl",HERE/"replay_dev.py",HERE/"paired.json"):
        files[str(path.relative_to(ROOT)).replace("\\","/")]=digest(path)
    save(HERE/"handoff-manifest.json",dict(code_and_data=files,dev_reference=f"runs/{candidate}/dev.jsonl",
          weights=selected().relative_to(HERE).as_posix(),score=out["phases"][candidate]["success"],
          run=candidate,inference="one fresh policy per episode, float32 CPU, first Move argmax"))
    print(candidate,[(p,out["phases"][p]["success"]) for p in paths])

if __name__=="__main__":main()
