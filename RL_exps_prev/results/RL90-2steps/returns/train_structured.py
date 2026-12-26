"""Estimate the action-value head from physical paired counterfactual returns."""
import argparse
from collections import Counter
import hashlib
import json
from trips import HERE, Environment, Level, MOVES, Status, banks, clone, pair, torch, np
from structured import bands, itinerary_bands, mission_bands, viable
from torch.nn import functional as F

def milestones(env,actions,handover):
    branch=clone(env)
    reached=float(branch.refuels>0 or branch.repairs>0)
    viable_pair=float(branch.refuels>0 and branch.repairs>0)
    reserve=0.
    limit=len(actions) if handover is None or handover<env.steps else min(len(actions),handover-env.steps+1)
    for a in actions[:limit]:
        b_f,b_r=branch.refuels,branch.repairs
        v=branch.step(MOVES[int(a)])
        if branch.refuels>b_f or branch.repairs>b_r:
            reached=1.
            margin=(2*v.health-branch.steps%2-v.repair_distance if branch.refuels>b_f
                    else v.fuel-v.fuel_distance)
            if margin>=0 and branch.status in (Status.RUNNING,Status.SUCCESS):
                viable_pair=1.
            reserve=max(reserve,float(np.clip((margin+4)/12.,0,1)))
            if branch.refuels and branch.repairs:
                viable_pair=1.
            if viable_pair and reserve==1:
                break
    return reached,viable_pair,reserve

def collect(limit,tag,extra,second,mission,hard):
    rows={r["geometry"]:r for r in banks("fit")}
    records=[json.loads(s) for s in (HERE/"branches.jsonl").read_bytes().splitlines()][:limit]
    if extra:
        records.extend(json.loads(s) for s in (HERE/"branches2.jsonl").read_bytes().splitlines()[:extra])
    X,L,Y,O,G,V=[],[],[],[],[],[]
    for rec in records:
        row=rows[rec["geometry"]]
        level=Level.parse("\n".join((row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"])))
        env=Environment(level,health_period=2)
        hist=(None,None)
        points={q["step"]:q for q in rec["branches"]}
        if not points:
            continue
        for step,a in enumerate(rec["baseline"]["actions"]):
            v=env.view
            if step in points:
                q=points[step]
                x,legal=(mission_bands if mission else itinerary_bands if second else bands)(v,hist,hard)
                virtual=viable(v,hist)
                label=np.zeros((8,5 if mission else 2),np.float32)
                assert set(q["outcomes"])==set(str(i) for i in np.flatnonzero(legal))
                valid_handover=(not mission or rec["baseline"]["activated"] is None or
                                rec["baseline"]["activated"]>=step)
                for idx, (status, activated, actions) in q["outcomes"].items():
                    label[int(idx),:2]=(status=="SUCCESS",activated is not None and valid_handover)
                    if mission:
                        label[int(idx),2:]=milestones(env,actions,activated)
                    if status=="SUCCESS":
                        assert virtual[int(idx)], (row["name"],step,idx)
                X.append(x)
                L.append(legal)
                Y.append(label)
                O.append(q["own"])
                G.append(row["geometry"])
                V.append(virtual)
            if step>=max(points):
                break
            env.step(MOVES[int(a)])
            hist=pair(v)
    np.savez_compressed(HERE/(tag+".npz"),x=X,l=L,y=Y,o=O,g=G,v=V)
    return len(records)

def fit(tag,n,hard):
    path=HERE/(tag+".npz")
    data=np.load(path)
    x=torch.tensor(data["x"])
    y=torch.tensor(data["y"])
    l=torch.tensor(data["l"])
    o=torch.tensor(data["o"])
    vi=torch.tensor(data["v"])
    g=list(data["g"])
    # A state-level terminal comparison is the primary signal. Handover only
    # separates otherwise equal terminal outcomes and receives smaller weight.
    value=y[:,:,0]+.08*y[:,:,1]
    if y.shape[2]==5:
        value+=.04*y[:,:,2]+.13*y[:,:,3]+.05*y[:,:,4]
    delta=value[:,:,None]-value[:,None,:]
    pairs=l[:,:,None]&l[:,None,:]
    pos=(delta>.04)&pairs
    counts=Counter(geom for geom,z in zip(g,pos.any((1,2))) if z)
    weights=(pos*torch.abs(delta))/(1+pos.sum((1,2))[:,None,None]).sqrt()
    weights*=torch.tensor([1/(1+counts[t])**.45 for t in g])[:,None,None]
    init=[.30,.40,.65,.48,.18,.25,.12,.12]*2+[.08,.1,0.]
    if x.shape[-1]>19:
        init.extend([.65,.45,.40,.40,.35,.18,.20]*2)
    if x.shape[-1]>33:
        init.extend([.35,.30,.12,.10,0.,-.25,.10]*2+[.17,0.,-.15])
    init=np.asarray(init,np.float32)
    prior=torch.from_numpy(init)
    coef=torch.nn.Parameter(prior.clone())
    opt=torch.optim.Adam([coef],lr=.035)
    for epoch in range(160):
        q=x@coef
        differences=q[:,:,None]-q[:,None,:]
        loss=(F.softplus(-differences)*weights).sum()/weights.sum()
        reg=.035*(coef-prior).square().sum()+.005*coef[-2:].square().sum()
        opt.zero_grad()
        (loss+reg).backward()
        opt.step()
        with torch.no_grad():
            coef[:17].clamp_(0.,4.)
            coef[19:33].clamp_(0.,4.)
    q=(x@coef).detach()
    diagnostics={}
    for threshold in (.2,.5,1.,1.4,1.8):
        ranked=q.clone()
        ranked[torch.arange(len(q)),o]+=threshold
        # Safe bound only changes an action when at least one feasible option exists.
        ranked.masked_fill_(~l,-1.e8)
        ranked.masked_fill_(~vi&(vi&l).any(1)[:,None],-1.e8)
        picks=ranked.argmax(1)
        diff=y[torch.arange(len(q)),picks,0]-y[torch.arange(len(q)),o,0]
        diagnostics[threshold]=dict(gains=int((diff>0).sum()),losses=int((diff<0).sum()),
                                    changed=int((picks!=o).sum()))
    pack=dict(weights=coef.detach().tolist(),threshold=1.,maps=n,points=len(q),
              features_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),train=diagnostics,
              terminal_comparisons=int((delta>.5).logical_and(pairs).sum()),loss=loss.item())
    if hard:
        pack["hard"]=True
    (HERE/(tag+".json")).write_text(json.dumps(pack,indent=2))
    print(pack,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("limit",type=int)
    ap.add_argument("tag")
    ap.add_argument("--extra",type=int,default=0)
    ap.add_argument("--itinerary",action="store_true")
    ap.add_argument("--mission",action="store_true")
    ap.add_argument("--hard",action="store_true")
    args=ap.parse_args()
    n=collect(args.limit,args.tag,args.extra,args.itinerary,args.mission,args.hard)
    fit(args.tag,n,args.hard)
