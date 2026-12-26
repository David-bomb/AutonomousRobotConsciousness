"""Direct physical imitation and paired native T01 REINFORCE for E71."""
import math
import shutil
import numpy as np
import torch
from run import OUT,sha,read,save,rows,append,split,bank,pool,load,checkpoint,dev,ride
from diagnostics import PL01, PL02d

def training():
    series=[x for x in rows(OUT/"PL02d-shards.jsonl") if x["group"]=="fit"]
    assert [n for s in series for n in s["names"]]==split()["fit"]
    arrays=[[],[],[]]
    for s in series:
        p=OUT/s["file"];assert sha(p)==s["sha256"]
        with np.load(p) as data:
            for a,k in zip(arrays,("x","b","y")):a.append(data[k])
    return [torch.from_numpy(np.concatenate(a)) for a in arrays]

def PL02s():
    torch.manual_seed(71002);rng=np.random.default_rng(71002);net=load("before.pt","cuda");x,b,y=training()
    # Initialize the trainable head using this stage's seed and retain zero initial output.
    for layer in net.head:
        if isinstance(layer,torch.nn.Linear):layer.reset_parameters()
    torch.nn.init.zeros_(net.head[-1].weight);torch.nn.init.zeros_(net.head[-1].bias)
    opt=torch.optim.AdamW(net.head.parameters(),lr=.0007,weight_decay=.0001)
    for ep in range(1,11):
        total=0.;correct=0
        for ids in np.array_split(rng.permutation(len(y)),np.arange(128,len(y),128)):
            logits=net(x[ids].cuda(),b[ids].cuda());ys=y[ids].cuda()
            loss=-(logits.log_softmax(-1)*ys).sum(-1).mean();opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.)
            old=net.head[-1].weight.detach().clone() if ep==1 and total==0 else None
            opt.step()
            if old is not None:save("PL02s-pilot.json",dict(device=str(net.head[-1].weight.device),grad=float(norm),delta=(old-net.head[-1].weight).norm().item(),peak=torch.cuda.max_memory_reserved()))
            total+=loss.item()*len(ids);correct+=int((ys.gather(1,logits.argmax(-1,keepdim=True))>0).sum())
        append("PL02s-learning.jsonl",dict(epoch=ep,n=len(y),loss=total/len(y),top1=correct/len(y)))
        checkpoint(net,"PL02s-latest.pt")
    best=-1
    with pool() as ex:
        for gain in (.4,.9):
            tag=f"PL02s-g{int(gain*100):02}";net.gain.fill_(gain);checkpoint(net,tag+".pt")
            sc=dev(ex,tag,tag+".pt")
            if sc>best:
                best=sc;shutil.copyfile(OUT/(tag+".pt"),OUT/"supervised.pt")
                save("PL02s-selected.json",dict(tag=tag,score=sc,gain=gain,sha256=sha(OUT/"supervised.pt")))

def reward(r):
    return r["success"]+.04*((r["refuels"]>0)+(r["repairs"]>0))-.0005*min(r["steps"],400)
def paired(job):
    case,weight,seed=job
    base=ride(case,"supervised.pt","full")[0]
    row,h=ride(case,weight,"full",seed)
    return dict(**row,control=base,seed=seed,advantage=reward(row)-reward(base),sampled_return=reward(row),baseline_return=reward(base)),h
def update(net,opt,episodes,pilot):
    samples=[];advantages=[]
    for r,h in episodes:
        samples.extend(h);advantages.extend([r["advantage"]/math.sqrt(len(h))/len(episodes)]*len(h))
    x,b,actions=map(np.asarray,zip(*samples));adv=np.array(advantages,np.float32)
    def logits(ids):return net(torch.as_tensor(x[ids],device="cuda"),torch.as_tensor(b[ids],device="cuda"))/.75
    inds=np.flatnonzero((b>-999).sum(-1)>1)
    probe=inds[np.linspace(0,len(inds)-1,min(len(inds),256),dtype=int)] if len(inds) else [0]
    with torch.no_grad():oldprob=logits(probe).softmax(-1);old=torch.cat([p.detach().flatten() for p in net.head.parameters()]).clone()
    def backward(scale):
        opt.zero_grad(set_to_none=True)
        for i in range(0,len(adv),192):
            sl=slice(i,i+192);act=torch.as_tensor(actions[sl,None],device="cuda")
            lp=logits(sl).log_softmax(-1).gather(-1,act).squeeze(1)
            (-(lp*torch.as_tensor(adv[sl],device="cuda")*scale).sum()).backward()
        return math.sqrt(sum(p.grad.detach().square().sum().item() for p in net.head.parameters()))
    zero=backward(0.) if pilot else None
    grad=backward(1.);torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.);opt.step()
    with torch.no_grad():
        prob=logits(probe).softmax(-1);new=torch.cat([p.detach().flatten() for p in net.head.parameters()])
    return dict(device=str(new.device),n=len(adv),nonzero=sum(r["advantage"]!=0 for r,_ in episodes),zero=zero,
        grad=grad,shift=(new-old).norm().item(),prob_delta=(prob-oldprob).abs().max().item(),
        changed=(prob.argmax(-1)!=oldprob.argmax(-1)).sum().item(),probe=len(probe),peak=torch.cuda.max_memory_reserved())
def reinforce(stage):
    assert read("PL02d-summary.json")["maps"]==160
    start,stop=(1,2) if stage=="PL03p" else (3,16)
    torch.manual_seed(71003);names=split()["rl"];cases=bank("T01")
    weight="supervised.pt" if start==1 else "PL03p-u02.pt"
    m=load(weight,"cuda");opt=torch.optim.AdamW(m.head.parameters(),lr=.0002,weight_decay=.0001)
    if start==3:opt.load_state_dict(torch.load(OUT/"PL03p-u02-opt.pt",map_location="cuda",weights_only=True))
    best=-1 if start==1 else read("PL03-selected.json")["score"]
    with pool() as ex:
        for i in range(start,stop+1):
            jobs=[(cases[n],weight,int(np.random.SeedSequence([71003,i,j]).generate_state(1)[0])) for j,n in enumerate(names[(i-1)*16:i*16])]
            episodes=[]
            for r,h in ex.imap(paired,jobs):
                append(stage+"-train.jsonl",dict(batch=i,**r));episodes.append((r,h))
            stat=update(m,opt,episodes,i<=2);tag=f"{stage}-u{i:02}";weight=tag+".pt"
            checkpoint(m,weight);torch.save(opt.state_dict(),OUT/(tag+"-opt.pt"))
            append(stage+"-updates.jsonl",dict(batch=i,**stat));print(tag,stat["grad"],stat["prob_delta"],flush=True)
            if i==2:
                stats=rows(OUT/"PL03p-updates.jsonl")
                assert all(z["zero"]==0 for z in stats) and any(min(z[k] for k in ("grad","prob_delta","shift","nonzero"))>0 for z in stats)
            if i in (2,8,16):
                sc=dev(ex,tag,weight)
                if sc>best:
                    best=sc;shutil.copyfile(OUT/weight,OUT/"frozen.pt")
                    save("PL03-selected.json",dict(tag=tag,score=sc,batch=i,sha256=sha(OUT/"frozen.pt")))
    if stop==16:
        from report import handoff
        handoff()
def PL03p():reinforce("PL03p")
def PL03():reinforce("PL03")
def PL04():
    with pool() as ex:
        for mode in ("uniform","noB"):dev(ex,"PL04-"+mode,"frozen.pt",mode)
    from report import summarize
    summarize()
