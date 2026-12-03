"""Audit all six registered threshold tables, own-control state and the dev tie rule."""
import json
from pathlib import Path
import numpy as np
import torch
from check_geometry import HERE,BR,R
from audit_lock import sha,read,rows
from roads89 import Model

def main():
    run=BR/"runs"
    dev=rows(R/"E-0018/data/dev.jsonl");names=[r["name"] for r in dev]
    scores={}; tables={};selected={}
    fixed=torch.load(R/"E-0041/runs/Y05/frozen.pt",weights_only=True,map_location="cpu")
    initial=torch.load(run/"LR00/initial.pt",weights_only=True,map_location="cpu")
    for folder in ("LR00","LR04-W","LR04-L"):
        logs=rows(run/folder/"scores.jsonl"); assert len(logs)==(1 if folder=="LR00" else 3)
        sort=[]
        for s in logs:
            tag=s["tag"];rs=rows(run/folder/(tag+".jsonl"))
            assert [r["name"] for r in rs]==names and len(names)==100
            assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in rs)
            wins=sum(r["success"] for r in rs);steps=sum(r["steps"]*r["success"] for r in rs)
            assert wins==s["success"] and steps==s["win_steps"]
            scores[folder+"/"+tag]=wins;tables[folder+"/"+tag]=rs
            if folder!="LR00":sort.append((wins,-steps,int(tag.split("-")[1])))
        if folder=="LR00":continue
        arm=folder[-1];w,neg,t=max(sort);s=read(run/folder/"selection.json")
        assert s["success"]==w and round(100*s["threshold"])==t
        file=run/folder/"selected.pt";state=torch.load(file,weights_only=True,map_location="cpu")
        assert sha(file)==s["sha"] and abs(float(state["threshold"])-t/100)<1e-6
        cost=torch.load(run/("LR02t-"+arm)/"selected.pt",weights_only=True,map_location="cpu")
        for k,v in state.items():
            if k.startswith("costs."):assert torch.equal(v,cost[k.removeprefix("costs.")])
            elif k.startswith("service."):assert torch.equal(v,fixed[k.removeprefix("service.")])
            elif k.startswith("physical."):assert torch.equal(v,initial[k])
        selected[arm]=dict(threshold=t,score=w,successful_steps=-neg,weights_sha256=sha(file))
    paired={}
    for x,y in [("LR04-W/gate-060","LR04-L/gate-060"),*[
            ("LR00/original",f"LR04-{a}/gate-{selected[a]['threshold']:03}") for a in ("W","L")],
            (f"LR04-W/gate-{selected['W']['threshold']:03}",f"LR04-L/gate-{selected['L']['threshold']:03}")]:
        z=list(zip(tables[x],tables[y]))
        paired[x+" -> "+y]=dict(gain=sum(u["success"]<v["success"] for u,v in z),loss=sum(u["success"]>v["success"] for u,v in z),
                                changed=sum(u["moves"]!=v["moves"] for u,v in z))
    report=dict(scores=scores,selected=selected,paired=paired)
    with (HERE/"LR04-audit.json").open("x",encoding="utf-8") as file:json.dump(report,file,indent=2)
    print(json.dumps(report))
if __name__=="__main__":
    torch.set_num_threads(1)
    main()
