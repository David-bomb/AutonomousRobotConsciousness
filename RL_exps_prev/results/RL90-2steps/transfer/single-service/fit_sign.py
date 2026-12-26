"""Learn post-contact action ranks from actual terminal and next-sensor outcomes."""
import argparse
from collections import Counter
from itertools import combinations
import json
from shared import HERE,MOVES,np,torch,make_env,clone,pair,rows,stage
from sign import evidence
from fit import read,write

def extract(args):
    fitrows={r["geometry"]:r for r in rows("fit")[0]}
    large={r["geometry"]:r for r in rows("large")[0]} if args.teacher else {}
    features=[];finishes=[];handover=[];descent=[];legal=[];maps=[];groups=[];emb=[];perm=[]
    for source,lookup,records in ([("wave4",fitrows,read(args.real)[:args.real_limit])]+([("teacher",large,read(args.teacher)[:args.teacher_limit])] if args.teacher else [])):
        for n,rec in enumerate(records):
            table={b["step"]:b for b in rec["branches"]}
            if not table:continue
            e=make_env(lookup[rec["geometry"]]);h=(None,None)
            actions=rec["prefix"] if source=="teacher" else rec["baseline"]["actions"]
            for step in range(max(table)+1):
                v=e.view
                if step in table:
                    k=stage(v)
                    assert k is not None
                    if args.latent:
                        from sign_more import fields
                        x,l,sure,possible=fields(v,h,k)
                    else:x,l,sure,possible=evidence(v,h,k)
                    t=int(k=="F")
                    y=np.zeros(8);b=np.zeros(8);sg=np.zeros(8)
                    for a,out in table[step]["outcomes"].items():
                        a=int(a);c=clone(e);c.step(MOVES[a])
                        y[a]=out["status"]=="SUCCESS";b[a]=out["refuels"]>0 and out["repairs"]>0
                        sg[a]=pair(c.view)[t]<pair(v)[t]
                    features.append(x);legal.append(l);finishes.append(y);handover.append(b);descent.append(sg)
                    maps.append(rec["geometry"]);groups.append(source)
                    if args.latent:
                        from latent import embedding
                        rep,m=embedding(v,h,k);emb.append(rep);perm.append(m)
                if step<len(actions):
                    e.step(MOVES[int(actions[step])]);h=pair(v)
    p=dict(x=np.asarray(features,np.float32),l=np.asarray(legal),y=np.asarray(finishes,np.float32),
           b=np.asarray(handover,np.float32),sg=np.asarray(descent,np.float32),g=np.asarray(maps),kind=np.asarray(groups))
    if args.latent:p.update(rep=np.asarray(emb),perm=np.asarray(perm))
    np.savez_compressed(HERE/(args.out+".npz"),**p)
    return p

def train(args):
    z=extract(args)
    xs=[];ws=[];gs=[];counts={};si=[];left=[];right=[];signs=[]
    for source in ("wave4","teacher"):
        mask=z["kind"]==source
        counts[source]=dict(states=int(mask.sum()),maps=len(set(z["g"][mask])),branches=int(z["l"][mask].sum()),
                            mixed_terminal=sum(len(set(a[b]))>1 for a,b in zip(z["y"][mask],z["l"][mask])))
    for i,(x,l,y,b,sg,g,kind) in enumerate(zip(z["x"],z["l"],z["y"],z["b"],z["sg"],z["g"],z["kind"])):
        for a,c in combinations(np.flatnonzero(l),2):
            dv=y[a]-y[c]+.08*(b[a]-b[c])
            for delta,weight in ((dv,1.8 if kind=="wave4" else .8),(sg[a]-sg[c],.22)):
                if abs(delta)>1.e-7:
                    xs.append((x[a]-x[c])*np.sign(delta));ws.append(abs(delta)*weight);gs.append(g)
                    if args.latent:
                        si.append(i);left.append(z["perm"][i,a]);right.append(z["perm"][i,c]);signs.append(np.sign(delta))
    number=Counter(gs)
    w=torch.tensor([val/number[g]**.5 for val,g in zip(ws,gs)],dtype=torch.float32)
    x=torch.tensor(np.asarray(xs),dtype=torch.float32)
    prior=torch.zeros(x.shape[1]);prior[:4]=torch.tensor([1.,.7,.75,.3])
    param=torch.nn.Parameter(prior.clone());opt=torch.optim.Adam([param],lr=.045)
    for _ in range(200):
        loss=(torch.nn.functional.softplus(-(x@param))*w).sum()/w.sum()+.015*(param-prior).square().sum()
        opt.zero_grad();loss.backward();opt.step()
    for tag,kinds,slack in (("r",["R"],8),("b",["R","F"],8),("wide",["R","F"],18)):
        obj=dict(type="sign",kinds=kinds,slack=slack,coef=param.detach().tolist(),threshold=.5,certify=True,training=counts,more=args.latent)
        write(args.out+"-"+tag+".json",obj)
    if args.latent:
        center=z["rep"].mean(0);rep=z["rep"]-center
        _,s,axes=np.linalg.svd(rep,full_matrices=False)
        basis=axes[:18].T*(np.sqrt(len(rep))/s[:18])
        projected=torch.tensor(rep@basis,dtype=torch.float32)
        head=torch.nn.Parameter(torch.zeros(18,8));bias=torch.nn.Parameter(torch.zeros(8))
        opt=torch.optim.Adam([head,bias],lr=.018)
        sg=torch.tensor(signs,dtype=torch.float32);fixed=(x@param.detach())
        for _ in range(120):
            zeta=projected@head+bias
            dv=sg*(zeta[si,left]-zeta[si,right])
            loss=(torch.nn.functional.softplus(-fixed-dv)*w).sum()/w.sum()+.035*head.square().sum()+.03*bias.square().sum()
            opt.zero_grad();loss.backward();opt.step()
        for tag,kinds in (("latent-r",["R"]),("latent-b",["R","F"])):
            write(args.out+"-"+tag+".json",dict(type="sign",kinds=kinds,slack=12,threshold=.5,certify=True,more=True,
                  coef=param.detach().tolist(),training=counts,center=center.tolist(),
                  basis=basis.tolist(),head=head.detach().tolist(),bias=bias.detach().tolist()))
    print(json.dumps(counts),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--real",default="fit-branches.jsonl");p.add_argument("--teacher")
    p.add_argument("--real-limit",type=int);p.add_argument("--teacher-limit",type=int)
    p.add_argument("--latent",action="store_true");p.add_argument("--out",default="pathrank");train(p.parse_args())
