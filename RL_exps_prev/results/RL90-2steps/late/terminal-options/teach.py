"""Train only on actually reached late snapshots and physically taken teacher continuations."""
import argparse,json
from functools import lru_cache
from banks import HERE,bank,save
from common import MOVES,np,torch,prefix,advance,parent_action,Status
from collect import Teacher
from trials import records
from route_policy import region
from option_actor import features,Head
from maze.grid import destination,wave
from torch.nn import functional as F
def anchors():
    samples=[]
    for split,n in (("original",600),("fit",550)):
        for r in records(split)[:n]:
            seq=bytes.fromhex(r["base"]["actions"])
            for s in (r["difficult"][::2] if r["difficult"] else r["successful"][:2]):
                t=s["step"];samples.append((split,r["index"],seq[:t],seq[t:t+20],bool(r["difficult"])))
    for r in map(json.loads,(HERE/"original-aug.jsonl").read_bytes().splitlines()):
        samples.append(("original",r["index"],bytes.fromhex(r["prefix"]),bytes.fromhex(r["base"]["actions"])[:20],True))
    return samples
@lru_cache(2)
def maps(split):return bank(split)
def collect():
    arr=[];masks=[];labels=[];groups=[];samples=anchors()
    for ix,(split,i,history,basepath,hard) in enumerate(samples):
        r=maps(split)[i];e,h=prefix(r,history);tt=Teacher(e.level)
        goalfield={p:d for p,d,_ in wave(e.level.grid,[e.level.goal])}
        for k in range(24 if hard else 9):
            if e.status!=Status.RUNNING:break
            v=e.view;cost=tt.scores(e);best=cost.min()
            if best>=10**8:break
            parent=int(basepath[0]) if k==0 and basepath else parent_action(v,h)
            opt=np.flatnonzero(cost==best);a=parent if parent in opt else int(opt[0])
            reg=region(v)
            if reg is not None and (not reg[0] or k%5==0) and min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)<=35:
                x,m=features(v,h,parent)
                if m.sum()>1 and (k<3 or k%3==0 or a!=parent):
                    p=v.position;dg=goalfield[p]
                    next_points=[destination(e.level.grid,p,move) for move in MOVES]
                    grad=[int(q is not None and goalfield[q]<dg) for q in next_points]
                    arr.append(x);masks.append(m);labels.append(np.stack((cost<10**8,cost==best,grad),1))
                    groups.append(r["geometry"])
            h=advance(e,a)
        if (ix+1)%80==0:print("teacher",ix+1,len(arr),flush=True)
    np.savez_compressed(HERE/"teacher-data.npz",x=np.array(arr),m=np.array(masks),y=np.array(labels,np.float32),groups=np.array(groups))
    save(HERE/"teacher-data.json",dict(roots=len(samples),sources=len(set(groups)),states=len(arr)))
def fit():
    d=np.load(HERE/"teacher-data.npz");x=torch.from_numpy(d["x"]);m=torch.from_numpy(d["m"]);y=torch.from_numpy(d["y"])
    groups=d["groups"];uniq=sorted(set(groups));rng=np.random.default_rng(7911288);rng.shuffle(uniq);test=np.isin(groups,uniq[:max(12,len(uniq)//6)])
    seed=7911288;torch.manual_seed(seed);net=Head(x.shape[-1],3)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012);train=np.flatnonzero(~test)
    for epoch in range(20):
        if epoch==12:
            for g in opt.param_groups:g["lr"]*=.3
        for ix in np.array_split(rng.permutation(train),max(1,len(train)//100)):
            q=net(x[ix],m[ix]);w=1.+(y[ix,:,0].sum(1)<m[ix].sum(1))[:,None,None].float()
            loss=(F.binary_cross_entropy_with_logits(q,y[ix],reduction="none")*m[ix,:,None]*w).sum()/(m[ix].sum()*3)
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        ii=np.flatnonzero(test);q=net(x[ii],m[ii]).sigmoid();brier=float(((q-y[ii])**2)[m[ii]].mean())
    torch.save(dict(dim=x.shape[-1],outputs=3,weights=net.state_dict()),HERE/"teacher-head.pt")
    save(HERE/"teacher-fit.json",dict(train_states=len(train),hold_states=len(ii),hold_geometries=sum(1 for s in uniq if s in set(groups[ii])),brier=brier,seed=seed))
    print("teacher fit",len(train),len(ii),brier,flush=True)
if __name__=="__main__":collect();fit()
