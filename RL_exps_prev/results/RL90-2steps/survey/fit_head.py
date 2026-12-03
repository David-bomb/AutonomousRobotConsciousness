"""Imitation and viability supervision for actions at genuine early trajectory prefixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
import torch
from torch.nn import functional as F
from path_model import data,Rank
from policy import HERE,ROOT,MOVES,prior
from maze.levels import Level
from maze.environment import Environment,Status
from importlib import import_module
teach=import_module("results.RL-2steps.shared.teacher")

def one(job):
    row,actions,output=job
    env=Environment(Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]])),health_period=2)
    t=teach.Teacher(env.level)
    xs=[];ms=[];qs=[];gs=[];history=set();pair=(None,None)
    for a in [*actions,-1]:
        v=env.view
        if env.status!=Status.RUNNING or prior.complete(v.memory): break
        if (v,pair) not in history and len(t.edges[env.position])>1:
            history.add((v,pair));x,m,_=data(v,pair);q=t.scores(env)
            if (q<teach.INF).any():
                xs.append(x.astype("f2"));ms.append(m);qs.append(q);gs.append(t.gradients(env))
        if a<0: break
        pair=(v.fuel_distance,v.repair_distance);env.step(MOVES[a])
    np.savez_compressed(output,x=xs,mask=ms,q=qs,g=gs)
    return len(xs)

def collect(args):
    train=ROOT/"results/E-0016/sequence/train.jsonl"
    # Auxiliary maps never entered the path template library.
    rows={r["name"]:r for r in map(json.loads,train.read_bytes().splitlines())}
    for source in args.samples:
        folder=HERE.parent/"sensor"/source
        out=HERE/"head-data"/source;out.mkdir(exist_ok=True,parents=True)
        jobs=[]
        for file in sorted(folder.glob("*.npz")):
            if file.stem not in rows: continue
            target=out/file.name
            if target.exists():continue
            with np.load(file) as inp: acts=list(map(int,inp["actions"]))
            jobs.append((rows[file.stem],acts,target))
        with ProcessPoolExecutor(args.workers) as pool:
            for i,_ in enumerate(pool.map(one,jobs),1):
                if i%25==0: print(source,i,len(jobs),flush=True)

def fit(args):
    torch.manual_seed(217399);torch.set_num_threads(1)
    pieces={k:[] for k in ("x","mask","q","g")};names=set()
    for source in args.samples:
        for f in sorted((HERE/"head-data"/source).glob("*.npz")):
            with np.load(f) as p:
                if not len(p["x"]):continue
                for k in pieces: pieces[k].append(p[k])
            names.add(f.stem)
    dev="cuda" if torch.cuda.is_available() else "cpu"
    x,m,q,g=[torch.from_numpy(np.concatenate(v)).to(dev) for v in pieces.values()]
    viable=q<teach.INF;best=viable&(q==q.amin(1)[:,None])
    net=Rank(x.shape[-1]).to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.0007)
    danger=torch.where((~viable&m).any(1))[0]
    for step in range(args.steps):
        pick=torch.cat([torch.randint(len(x),(144,),device=dev),danger[torch.randint(len(danger),(48,),device=dev)]])
        active=m[pick];logits=net(x[pick].float(),active);target=best[pick].float()
        value=F.binary_cross_entropy_with_logits(logits[:,:,0][active],viable[pick][active].float())
        action=-(target/target.sum(1,keepdim=True)*logits[:,:,1].masked_fill(~active,-1.e4).log_softmax(1)).sum(1).mean()
        gradient=F.cross_entropy(logits[:,:,2:].reshape(-1,8,2,3)[active].reshape(-1,3),g[pick][active].long().flatten())
        loss=value+.65*action+gradient
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    target=HERE/args.model
    torch.save(dict(n=x.shape[-1],state=net.cpu().state_dict()),target)
    metrics=dict(maps=len(names),states=len(x),danger=len(danger),steps=args.steps,seed=217399,
                 features=x.shape[-1],loss=float(loss.detach()),sha256=sha256(target.read_bytes()).hexdigest())
    target.with_suffix(".json").write_text(json.dumps(metrics,indent=2),encoding="utf8")
    print(metrics)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["collect","fit"])
    p.add_argument("--samples",nargs="+",default=["samples1","samples2"]);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--steps",type=int,default=1000);p.add_argument("--model",default="path-head.pt");args=p.parse_args()
    globals()[args.action](args)
