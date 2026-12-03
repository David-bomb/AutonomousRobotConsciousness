"""Train on actions of an earlier partially observed navigator, with paired terminal outcomes."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
import site
import sys
import numpy as np
import torch
from torch.nn import functional as F
from policy import HERE,ROOT,MOVES
from rescue_model import reference,features,Rescue
from search import late_fields
from maze.environment import Environment,Status
from maze.levels import Level

def teaching_policy():
    # The archive uses SciPy from the user's matching Python 3.13 installation.
    try:import scipy.sparse
    except ImportError:
        sys.path.append(site.getusersitepackages())
        import scipy.sparse
    from maze.two_step import two_step_controller
    return two_step_controller("unseen-return")

def collect(count):
    start=11000;source=ROOT/"results/E-0016/sequence/spatial/large.jsonl"
    rows=[json.loads(x) for x in source.read_bytes().splitlines()[start:start+count]]
    out=HERE/"teaching-data"/f"{start}-{count}";out.mkdir(parents=True,exist_ok=True)
    plan=dict(start=start,count=count,teacher="maze.two_step.two_step_controller('unseen-return') during training",
              deployment="observation and two previous ranges only; teacher action absent",geometry=[r["geometry"] for r in rows])
    reg=out/"registration.json"
    if reg.exists():assert json.loads(reg.read_bytes())==plan
    else:reg.write_text(json.dumps(plan,indent=2),encoding="utf8")
    for i,row in enumerate(rows):
        ledger=out/(row["name"]+".json");sample=ledger.with_suffix(".npz")
        if sample.exists() and ledger.exists():continue
        level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
        xs=[];ms=[];acs=[];sources=[];runs=[]
        for expert in (False,True):
            ctrl=teaching_policy();env=Environment(level,health_period=2);pair=(None,None);actions=[];activated=None
            while env.status==Status.RUNNING:
                v=env.view;late=late_fields(v)
                if late is None:
                    ctrl.phase=1-env.steps%2
                    ref,mask,*_=reference(v,pair);a=int(ref.argmax());b=MOVES.index(ctrl.choose(v))
                    if mask.sum()>1 and mask[b]:
                        if a!=b:
                            x,m=features(v,pair);xs.append(x.astype("f2"));ms.append(m);acs.append([a,b]);sources.append(int(expert))
                    chosen=b if expert else a
                else:
                    if activated is None:activated=env.steps
                    chosen=int(late.argmax())
                pair=(v.fuel_distance,v.repair_distance);actions.append(chosen);env.step(MOVES[chosen])
            runs.append(dict(outcome=env.status.name,steps=env.steps,activated=activated,refuels=env.refuels,
                             repairs=env.repairs,actions=bytes(actions).hex()))
        ledger.write_text(json.dumps(dict(id=row["name"],geometry=row["geometry"],runs=runs),separators=(",",":")),encoding="utf8")
        np.savez_compressed(sample,x=xs,m=ms,actions=acs,source=sources)
        if (i+1)%10==0:print(i+1,flush=True)
    logs=[json.loads((out/(r["name"]+".json")).read_bytes())["runs"] for r in rows]
    meta=dict(maps=count,wins=[sum(g[k]["outcome"]=="SUCCESS" for g in logs) for k in (0,1)],
              changes=[sum(g[k]["outcome"]=="SUCCESS" and g[1-k]["outcome"]!="SUCCESS" for g in logs) for k in (0,1)])
    (out/"summary.json").write_text(json.dumps(meta,indent=2),encoding="utf8");print(meta)

def fit(count):
    out=HERE/"teaching-data"/f"11000-{count}";xs=[];ms=[];targets=[];weights=[]
    for f in sorted(out.glob("*.npz")):
        trips=json.loads(f.with_suffix(".json").read_bytes())["runs"];wins=[t["outcome"]=="SUCCESS" for t in trips]
        if not any(wins):continue
        with np.load(f) as z:
            if not len(z["x"]):continue
            src=z["source"];act=z["actions"]
            # Teacher actions are direct demonstrations when the actual teacher trip succeeds.
            use=np.repeat(True,len(src)) if wins[0]!=wins[1] else (src==1)
            xs.append(z["x"][use]);ms.append(z["m"][use]);targets.append(act[use,1 if wins[1] else 0])
            weights.extend([1. if wins[0]!=wins[1] else .12]*int(use.sum()))
    x=torch.from_numpy(np.concatenate(xs)).float();m=torch.from_numpy(np.concatenate(ms)).bool()
    y=torch.from_numpy(np.concatenate(targets)).long();w=torch.tensor(weights)
    torch.manual_seed(831017);torch.set_num_threads(1);net=Rescue(x.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.0005)
    idxfull=torch.where(w>.5)[0];assert len(idxfull)
    for i in range(700):
        ids=torch.cat([idxfull[torch.randint(len(idxfull),(48,))],torch.randint(len(x),(48,))])
        logits=net(x[ids],m[ids]);q=(x[ids,:,0]+logits).masked_fill(~m[ids],-1.e6)
        loss=(F.cross_entropy(q,y[ids],reduction="none")*w[ids]).mean()+.03*logits[m[ids]].square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    dst=HERE/"observe-student.pt";torch.save(dict(dim=x.shape[-1],state=net.state_dict()),dst)
    dst.with_suffix(".json").write_text(json.dumps(dict(maps=count,states=len(x),paired_contrasts=len(idxfull),
        sha256=sha256(dst.read_bytes()).hexdigest()),indent=2),encoding="utf8")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"]);p.add_argument("--maps",type=int,default=120)
    a=p.parse_args();globals()[a.action](a.maps)
