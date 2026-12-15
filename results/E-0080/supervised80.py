"""S01. Модели одной и той же условной задачи на общей физической разметке."""
import numpy as np
import torch
from store80 import (HERE,append,end,gpu,load_net,save_net,start,write)
from sensor_policy import MaskNet,Gate,encode

REVEALS={"both":"FR","onlyF":"F","onlyR":"R","none":""}

def dataset(split,device):
    with np.load(HERE/f"L01-{split}.npz") as f:
        return {k:torch.from_numpy(f[k]).to(device) for k in f.files}

def diagnostics(net,x,p,data,head):
    losses,picked,maps,member=[],[],[],[]
    with torch.inference_mode():
        for ids in torch.arange(len(x),device=x.device).split(256):
            z=net(x[ids],p[ids],data["moves"][ids],head)
            labels=data["labels"][ids]
            loss=torch.nn.functional.cross_entropy(z,labels,reduction="none")
            prob=z.softmax(1)
            best=(prob@net.bits).argmax(1)
            losses.extend(loss.cpu().tolist())
            picked.extend(best.cpu().tolist())
            maps.extend((z.argmax(1)==labels).cpu().tolist())
            member.extend((((labels+1)>>best)&1).cpu().tolist())
    return dict(nll=np.array(losses),action=np.array(picked),exact=np.array(maps),hit=np.array(member))

def train_head(net,x,p,data,head,steps,params,lr,seed,tag):
    opt=torch.optim.AdamW(params,lr=lr)
    device=x.device
    rng=torch.Generator(device=device).manual_seed(seed)
    sums=[]
    for step in range(1,steps+1):
        ids=torch.randint(len(x),(128,),device=device,generator=rng)
        z=net(x[ids],p[ids],data["moves"][ids],head)
        loss=torch.nn.functional.cross_entropy(z,data["labels"][ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sums.append(loss.detach())
        if step%100==0:
            append(HERE/"S01-fit.jsonl",dict(tag=tag,head=head,update=step,
                  loss=torch.stack(sums).mean().item()))
            sums.clear()
    return net

def main():
    clock=start("S01",dict(initial=8020,fit=8021,extra=8022,bootstrap=8049,
                              updates=[1400,800,800],batch=128))
    device=gpu()
    fit,held=dataset("fit",device),dataset("held",device)
    results={}
    torch.manual_seed(8020)
    save_net(Gate(),"G01-gate0.pt")
    for tag,reveal in REVEALS.items():
        torch.manual_seed(8020)
        model=MaskNet().to(device)
        if tag=="both":
            save_net(model,"S01-initial.pt")
        x,p=encode(fit["raw"],fit["readings"],fit["kind"],reveal)
        hx,hp=encode(held["raw"],held["readings"],held["kind"],reveal)
        train_head(model,x,p,fit,"unary",1400,list(model.body.parameters())+list(model.unary.parameters()),
                   .0015,8021,tag)
        for part in (model.unary, model.body):
            part.requires_grad_(False)
        for head,layer in (("joint",model.pair),("delta",model.delta)):
            train_head(model,x,p,fit,head,800,layer.parameters(),.001,8022,tag)
        save_net(model,"S01-"+tag+".pt")
        for head in ("unary","joint","delta"):
            key=tag+"-"+head
            results[key]=diagnostics(model,hx,hp,held,head)
            print(key,np.mean(results[key]["nll"]),np.mean(results[key]["hit"]),flush=True)
    view={k:v.cpu().numpy() for k,v in held.items() if k not in ("raw","readings")}
    stats={}
    for key,vals in results.items():
        stats[key]={}
        for label,valid in (("all",np.ones(len(view["kind"]),bool)),("F",view["kind"]==0),("R",view["kind"]==1)):
            stats[key][label]={k:float(np.mean(z[valid])) for k,z in vals.items() if k!="action"}
            stats[key][label]["n"]=int(valid.sum())
    paired={}
    for a,b in ([("both-unary","both-joint"),("both-delta","both-joint")] +
                [(tag+"-joint","both-joint") for tag in ("none","onlyF","onlyR")]):
        rng=np.random.default_rng(8049)
        ga=view["groups"]
        groups=np.unique(ga)
        draw=rng.choice(groups,size=(2000,len(groups)),replace=True)
        for kind,valid in (("all",np.ones(len(ga),bool)),("F",view["kind"]==0),("R",view["kind"]==1)):
            den=np.bincount(ga[valid],minlength=ga.max()+1)[draw].sum(1)
            rec={"changed_actions":int((results[a]["action"][valid]!=results[b]["action"][valid]).sum())}
            for k in ("nll","hit","exact"):
                delta=results[b][k].astype(float)-results[a][k].astype(float)
                group=np.bincount(ga[valid],weights=delta[valid],minlength=ga.max()+1)
                boot=group[draw].sum(1)/den
                rec[k]=dict(mean=float(delta[valid].mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
            paired[f"{a} -> {b} {kind}"]=rec
    with (HERE/"S01-held-predictions.npz").open("xb") as f:
        np.savez_compressed(f,**view,**{f"{k}.{d}":v for k,rec in results.items() for d,v in rec.items()})
    end("S01",clock,dict(summary=stats,paired=paired,device=torch.cuda.get_device_name(0),
                         peak=torch.cuda.max_memory_allocated()))
if __name__=="__main__":
    main()

