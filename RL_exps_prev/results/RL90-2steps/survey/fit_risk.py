"""Estimate probe-robust continuation and shortest feasible action at five uncertainty levels."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
from fit_head import HERE,ROOT,MOVES,prior,teach
from risk_model import Risk
from maze.environment import Environment,Status
from maze.levels import Level

def collect():
    lib=ct.CDLL(str(HERE/"risk_teacher.dll"));f=lib.risk_labels
    f.argtypes=[ct.c_char_p,ct.c_char_p,*([ct.c_int]*6),np.ctypeslib.ndpointer(np.int32)]
    f.restype=None
    rows={r["name"]:r for r in map(json.loads,(ROOT/"results/E-0016/sequence/train.jsonl").read_bytes().splitlines())}
    for sample in ("samples1","samples2"):
        out=HERE/"risk-data"/sample;out.mkdir(parents=True,exist_ok=True)
        for i,existing in enumerate(sorted((HERE/"head-data"/sample).glob("*.npz"))):
            dst=out/existing.name
            if dst.exists():continue
            with np.load(existing) as prev:size=len(prev["x"])
            if not size:continue
            row=rows[existing.stem];grid=row["grid"]
            level=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*grid]));w=len(grid[0]);h=len(grid)
            truth="".join(grid).encode();env=Environment(level,health_period=2);teacher=teach.Teacher(level)
            history=set();pairs=(None,None);risk=[]
            with np.load(HERE.parent/"sensor"/sample/existing.name) as file:actions=file["actions"].tolist()
            for a in [*actions,-1]:
                v=env.view
                if env.status!=Status.RUNNING or prior.complete(v.memory):break
                if (v,pairs) not in history and len(teacher.edges[env.position])>1:
                    history.add((v,pairs))
                    if (teacher.scores(env)<teach.INF).any():
                        q=np.empty((8,5),np.int32)
                        f(truth,"".join(v.memory).encode(),w,h,v.position[1]*w+v.position[0],v.fuel,v.health,env.steps%2,q)
                        risk.append(q)
                if a<0:break
                pairs=(v.fuel_distance,v.repair_distance);env.step(MOVES[a])
            if len(risk)!=size:raise ValueError((existing,len(risk),size))
            np.savez_compressed(dst,q=np.asarray(risk,np.int16))
            if (i+1)%100==0:print(sample,i+1,flush=True)

def fit(steps):
    rows=[[],[],[]];hold=[[],[],[]]
    for f in sorted((HERE/"risk-data").glob("*/*.npz")):
        group=hold if int(sha256(f.stem.encode()).hexdigest()[:6],16)%12==0 else rows
        with np.load(f) as a,np.load(HERE/"head-data"/f.parent.name/f.name) as b:
            group[0].append(b["x"]);group[1].append(b["mask"]);group[2].append(a["q"])
    torch.manual_seed(631297);torch.set_num_threads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    x,m,q=[torch.from_numpy(np.concatenate(c)).to(device) for c in rows]
    xv,mv,qv=[torch.from_numpy(np.concatenate(c)).to(device) for c in hold]
    viable=(q<16000);alive=(q.masked_fill(~m[:,:,None],16000).amin(1)<16000)
    contested=((viable.any(2)&~viable.all(2)&m).any(1)|((~viable[:,:,0])&m).any(1)).nonzero().flatten()
    net=Risk(x.shape[-1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.01)
    for step in range(steps):
        ids=torch.cat([torch.randint(len(x),(128,),device=device),contested[torch.randint(len(contested),(64,),device=device)]])
        active=m[ids];target=q[ids];ok=viable[ids];z=net(x[ids].float(),active)
        absolute=F.binary_cross_entropy_with_logits(z[:,:,:5][active],ok[active].float())
        best=ok&(target==target.amin(1,keepdim=True));classes=best.float()/best.sum(1,keepdim=True).clamp_min(1)
        logp=z[:,:,5:].masked_fill(~active[:,:,None],-1.e4).log_softmax(1)
        loss=absolute-.7*(classes*logp).sum(1)[alive[ids]].mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.inference_mode():
        net.eval();pred=torch.cat([net(xv[i:i+256].float(),mv[i:i+256]) for i in range(0,len(xv),256)])
        acc=((pred[:,:,:5][mv]>0)==(qv[mv]<16000)).float().mean(0).cpu().tolist()
    out=HERE/"fork-risk.pt";torch.save(dict(dim=x.shape[-1],state=net.cpu().state_dict()),out)
    meta=dict(train=len(x),holdout=len(xv),contested=len(contested),steps=steps,seed=631297,
              held_action_viability_accuracy=acc,sha256=sha256(out.read_bytes()).hexdigest())
    out.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf8");print(meta)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"]);p.add_argument("--steps",type=int,default=1000)
    a=p.parse_args();collect() if a.action=="collect" else fit(a.steps)
