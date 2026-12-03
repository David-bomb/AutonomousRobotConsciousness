"""Learn which action reduces the exit distance and physically completes a fuel-only route."""
import argparse
import json
from shared import HERE,MOVES,np,torch,rows,make_env,pair,destination
from teacher import Topology
from service_goal import features
from fit import read,write

def collect(source,out):
    mapset={r["geometry"]:r for r in rows("large")[0]}
    x=[];l=[];y=[];ids=[]
    for rec in read(source):
        if not rec["branches"]:continue
        row=mapset[rec["geometry"]];env=make_env(row)
        top=Topology(env);distance=top.dist[env.level.goal]
        for b in rec["branches"]:
            env.reset();h=(None,None)
            for a in b["prefix"]:
                v=env.view;env.step(MOVES[int(a)]);h=pair(v)
            v=env.view;f,mask=features(v,h);target=np.zeros((8,3))
            for a,t in b["outcomes"].items():
                a=int(a);q=destination(env.level.grid,env.position,MOVES[a])
                target[a]=[distance[q]<distance[env.position],t["only_f_success"],t["status"]=="SUCCESS"]
            x.append(f);l.append(mask);y.append(target);ids.append(rec["geometry"])
    np.savez_compressed(HERE/(out+".npz"),x=np.asarray(x,np.float32),l=l,y=np.asarray(y,np.float32),g=ids)

def train(source,out):
    torch.manual_seed(410087);rng=np.random.default_rng(410087)
    collect(source,out);z=np.load(HERE/(out+".npz"))
    x=torch.tensor(z["x"]);m=torch.tensor(z["l"]);y=torch.tensor(z["y"])
    g=z["g"];train=np.array([int(t[:6],16)%8!=0 for t in g]);ii=np.flatnonzero(train)
    valid=np.flatnonzero(~train);net=torch.nn.Sequential(torch.nn.Linear(x.shape[-1],48),torch.nn.SiLU(),torch.nn.Linear(48,3))
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015)
    history=[];best=-1
    for step in range(1,801):
        ix=rng.choice(ii,min(112,len(ii)),replace=False)
        logits=net(x[ix]);legal=m[ix];target=y[ix]
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits[legal],target[legal],reduction="none").mean(0)@torch.tensor([1.,.70,.30])
        dif=target[:,:,None,:]-target[:,None,:,:]
        weights=(dif>.5)*legal[:,:,None,None]*legal[:,None,:,None]
        rank=torch.nn.functional.softplus(logits[:,None,:,:]-logits[:,:,None,:])
        cost=(rank*weights).sum((0,1,2))/weights.sum((0,1,2)).clamp_min(1)
        obj=loss+cost@torch.tensor([.75,.6,.35])
        optim.zero_grad();obj.backward();optim.step()
        if step%50==0:
            with torch.no_grad():
                pred=net(x[valid]);yv=y[valid];lv=m[valid]
                choice=(pred[:,:,0]+.25*pred[:,:,1]+.1*pred[:,:,2]).masked_fill(~lv,-1e7).argmax(1)
                got=yv[torch.arange(len(choice)),choice]
                mixed=((yv*lv[:,:,None]).amax(1)>(yv+(~lv[:,:,None])*2).amin(1))
                hit=[float(got[:,j][mixed[:,j]].mean()) if mixed[:,j].any() else 1. for j in range(3)]
                score=.5*hit[0]+.35*hit[1]+.15*hit[2];history.append(dict(step=step,mixed_hit=hit))
                if score>best:
                    best=score
                    write(out+".json",dict(w1=net[0].weight.T.tolist(),b1=net[0].bias.tolist(),w2=net[2].weight.T.tolist(),
                       b2=net[2].bias.tolist(),best_step=step,score=score,train_maps=len(set(g[train])),
                       validation_maps=len(set(g[~train])),states=len(g),source=source))
    write(out+"-learning.json",history);print("goal",len(g),len(set(g)),best,flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("source");a.add_argument("out")
    v=a.parse_args();train(v.source,v.out)
