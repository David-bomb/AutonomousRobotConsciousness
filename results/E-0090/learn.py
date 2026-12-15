"""Paired terminal-return updates on the admitted, fixed-target physical policy."""
import copy
import math
import shutil
import numpy as np
import torch
from run import OUT,load,read,save,rows,append,sha,pool,bank,split,checkpoint,dev,ride

def reward(r):
    return r["success"]+.04*((r["refuels"]>0)+(r["repairs"]>0))-.0005*min(r["steps"],400)
def paired(job):
    case,weight,seed=job;base=ride(case,"before.pt","fixed")[0];row,hist=ride(case,weight,"fixed",seed)
    return dict(**row,control=base,seed=seed,advantage=reward(row)-reward(base),sampled_return=reward(row),baseline_return=reward(base)),hist
def update(net,opt,episodes,pilot):
    samples=[];advantages=[]
    for r,h in episodes:
        samples.extend(h);advantages.extend([r["advantage"]/math.sqrt(r["steps"])/len(episodes)]*len(h))
    x,b,a=map(np.asarray,zip(*samples));adv=np.asarray(advantages,np.float32)
    ids=np.flatnonzero((b>-999).sum(-1)>1)
    probe=ids[np.linspace(0,len(ids)-1,min(len(ids),256),dtype=int)] if len(ids) else [0]
    def logits(m,idx):return m(torch.as_tensor(x[idx],device="cuda"),torch.as_tensor(b[idx],device="cuda"))/.45
    def back(m,o,scale):
        o.zero_grad(set_to_none=True)
        for i in range(0,len(a),192):
            sl=slice(i,i+192)
            lp=logits(m,sl).log_softmax(-1).gather(-1,torch.as_tensor(a[sl,None],device="cuda")).squeeze(-1)
            (-(lp*torch.as_tensor(adv[sl],device="cuda")*scale).sum()).backward()
        norm=torch.nn.utils.clip_grad_norm_(m.head.parameters(),1.)
        o.step();return float(norm)
    flat=lambda m:torch.cat([p.detach().flatten() for p in m.head.parameters()])
    with torch.no_grad():old=flat(net).clone();oldprob=logits(net,probe).softmax(-1)
    zg=zw=zp=None
    if pilot:
        twin=copy.deepcopy(net);o2=torch.optim.AdamW(twin.head.parameters(),lr=.0012,weight_decay=.0001)
        o2.load_state_dict(copy.deepcopy(opt.state_dict()));zg=back(twin,o2,0.)
    grad=back(net,opt,1.)
    with torch.no_grad():
        prob=logits(net,probe).softmax(-1);new=flat(net)
        if pilot:zw=(new-flat(twin)).norm().item();zp=(prob-logits(twin,probe).softmax(-1)).abs().max().item()
    return dict(grad=grad,device=str(new.device),n=len(a),nonzero=sum(r["advantage"]!=0 for r,h in episodes),
                shift=(new-old).norm().item(),delta=(prob-oldprob).abs().max().item(),changed=int((prob.argmax(-1)!=oldprob.argmax(-1)).sum()),
                zero_grad=zg,matched_zero_weight=zw,matched_zero_prob=zp,probe=len(probe),peak=torch.cuda.max_memory_reserved())
def reinforce(stage):
    start,stop=(1,2) if stage=="AM03p" else (3,12)
    torch.manual_seed(90003);names=split()["rl"];cases=bank("T01")
    weight="before.pt" if start==1 else "AM03p-u02.pt"
    m=load(weight,"cuda");opt=torch.optim.AdamW(m.head.parameters(),lr=.0012,weight_decay=.0001)
    if start==3:opt.load_state_dict(torch.load(OUT/"AM03p-u02-opt.pt",map_location="cuda",weights_only=True))
    best=-1 if start==1 else read("AM03-selected.json")["score"]
    with pool() as ex:
        for i in range(start,stop+1):
            jobs=[(cases[n],weight,int(np.random.SeedSequence([90003,i,j]).generate_state(1)[0])) for j,n in enumerate(names[(i-1)*16:i*16])]
            episodes=[]
            for rec,h in ex.imap(paired,jobs):
                append(stage+"-train.jsonl",dict(batch=i,**rec));episodes.append((rec,h))
            stat=update(m,opt,episodes,i<=2);tag=f"{stage}-u{i:02}";weight=tag+".pt"
            checkpoint(m,weight);torch.save(opt.state_dict(),OUT/(tag+"-opt.pt"))
            append(stage+"-updates.jsonl",dict(batch=i,**stat));print(tag,stat["grad"],stat["delta"],flush=True)
            if i==2:
                stats=rows(OUT/"AM03p-updates.jsonl")
                assert all(z["zero_grad"]==0 for z in stats) and any(min(z[k] for k in ("grad","matched_zero_prob","matched_zero_weight","n","nonzero"))>0 for z in stats)
            if i in (2,6,12):
                sc=dev(ex,tag,weight)
                if sc>best:
                    best=sc;shutil.copyfile(OUT/weight,OUT/"frozen.pt")
                    save("AM03-selected.json",dict(tag=tag,score=sc,batch=i,sha256=sha(OUT/"frozen.pt")))
    if stop==12:
        from report import handoff
        handoff()
def AM03p():reinforce("AM03p")
def AM03():reinforce("AM03")
def AM04():
    with pool() as ex:
        for mode in ("old","free"):dev(ex,"AM04-"+mode,"frozen.pt",mode)
    from report import summarize
    summarize()
