"""Fit a linear action head and small option selectors to physical train returns."""
import argparse
from collections import Counter
from itertools import combinations
import json
from shared import HERE,MOVES,np,torch,make_env,clone,pair,rows,truth_kind
from trained import EXPERTS,context
from options import design

def read(filename):
    return [json.loads(z) for z in (HERE/filename).read_bytes().splitlines()]

def write(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")

def state_rows(rec,base,points,env):
    h=(None,None)
    for step,a in enumerate(base["actions"]):
        v=env.view
        if step in points:yield step,env,h
        if step>=max(points):break
        env.step(MOVES[int(a)]);h=pair(v)

def fit_action(raw,lookup,prefix):
    xx=[];ww=[];group=[]
    counts=Counter()
    for rec in raw:
        branch={r["step"]:r for r in rec["branches"]}
        if not branch:continue
        for step,e,h in state_rows(rec,rec["baseline"],branch,make_env(lookup[rec["geometry"]])):
            v=e.view;k=truth_kind(e)
            p=branch[step];x,l=design(v,h,p["own"])
            target=1 if k=="F" else 0
            dist=pair(v)[target]
            budget=2*v.health-1 if k=="F" else v.fuel
            scores={}
            hard=budget-dist<=6
            for a,out in p["outcomes"].items():
                a=int(a)
                alt=clone(e);alt.step(MOVES[a])
                nxt=pair(alt.view)[target]
                closest=nxt
                for s in out["actions"][1:]:
                    if closest==0:break
                    alt.step(MOVES[int(s)]);closest=min(closest,pair(alt.view)[target])
                success=out["status"]=="SUCCESS"
                second=out["refuels"]>0 and out["repairs"]>0
                # The small dense terms resolve choices where both episodes failed.
                vhat=(float(success)+.13*second+.04*max(0.,1-closest/max(1,dist))
                      +(.035 if hard else .009)*float(nxt<dist))
                scores[a]=vhat
                counts["branches"]+=1
            counts["states"]+=1
            counts["mixed_finish"]+=len({o["status"]=="SUCCESS" for o in p["outcomes"].values()})>1
            for a,b in combinations(scores,2):
                diff=scores[a]-scores[b]
                if abs(diff)<1e-7:continue
                xx.append((x[a]-x[b])*np.sign(diff));ww.append(abs(diff))
                group.append(rec["geometry"])
    gcount=Counter(group)
    x=torch.tensor(np.asarray(xx),dtype=torch.float32)
    weight=torch.tensor([w/(gcount[g]**.5) for w,g in zip(ww,group)],dtype=torch.float32)
    init=torch.zeros(x.shape[1]);init[0]=.65;init[1]=.32
    theta=torch.nn.Parameter(init.clone())
    optim=torch.optim.Adam([theta],lr=.04)
    for _ in range(180):
        z=x@theta
        loss=(torch.nn.functional.softplus(-z)*weight).sum()/weight.sum()+.035*(theta-init).square().sum()
        optim.zero_grad();loss.backward();optim.step()
    coef=theta.detach().tolist()
    counts["comparisons"]=len(xx);counts["maps_informative"]=len(gcount)
    for name,kinds,slack in (("all",["F","R"],None),("repair",["R"],8),("both",["F","R"],8)):
        write(prefix+"-"+name+".json",dict(type="action",threshold=.75,coef=coef,kinds=kinds,slack=slack,training=dict(counts)))
    print("action",dict(counts),flush=True)

def fit_option(raw,lookup,prefix):
    data=[]
    for r in raw:
        ref=r["reference"];fst=ref["first"]
        if not fst:continue
        e=make_env(lookup[r["geometry"]])
        for a in ref["actions"][:fst["step"]]:e.step(MOVES[int(a)])
        k=fst["kind"];z=context(e.view,k)
        def value(t):
            return float(t["status"]=="SUCCESS")+.06*float(t["second"] is not None)
        delta=np.asarray([value(r["results"][o])-value(ref) for o in EXPERTS])
        data.append((k,z,delta,r["geometry"]))
    for variant,penalty,min_gain,depth in (("broad",.7,.6,1),("robust",1.75,1.4,1),("local",1.15,.75,2)):
        rules=[]
        for kind in ("R","F"):
            z=np.array([s for k,s,d,g in data if k==kind])
            delta=np.array([d for k,s,d,g in data if k==kind])
            if not len(z):continue
            thresholds=[[-1,0,2,5,10,20],[0,6,15,30],[-3,2,8,20],[10,20,35,50],[],[15,25,40,60]]
            tests=[(j,lo,hi) for j,vals in enumerate(thresholds) for b in vals for lo,hi in [(-999,b),(b,999)]]
            bounds=[()]+[(b,) for b in tests]
            if depth==2:bounds+=list(p for p in combinations(tests,2) if p[0][0]!=p[1][0])
            best=None
            for cuts in bounds:
                mask=np.ones(len(z),dtype=bool)
                for j,lo,hi in cuts:mask&=(lo<=z[:,j])&(z[:,j]<=hi)
                if mask.sum()<3:continue
                values=delta[mask]
                gains=np.maximum(values,0).sum(0);losses=np.maximum(-values,0).sum(0)
                for j,(gain,loss) in enumerate(zip(gains,losses)):
                    score=gain-penalty*loss-.32*len(cuts)
                    key=(score,-loss,int(mask.sum()),-j)
                    if gain>=min_gain and score>0 and (best is None or key>best[0]):
                        best=(key,dict(kind=kind,expert=EXPERTS[j],bounds=list(cuts),training_gain=float(gain),training_loss=float(loss),support=int(mask.sum())))
            if best:rules.append(best[1])
        write(prefix+"-"+variant+".json",dict(type="option",rules=rules,training_maps=len(data)))
        print(variant,rules,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["act","option"]);p.add_argument("source");p.add_argument("prefix")
    p.add_argument("--limit",type=int)
    args=p.parse_args();lookup={r["geometry"]:r for r in rows("fit")[0]}
    (fit_action if args.mode=="act" else fit_option)(read(args.source)[:args.limit],lookup,args.prefix)
