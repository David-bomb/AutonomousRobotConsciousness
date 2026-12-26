"""Conditional generation, matched panel diagnostics, supervised learning and native RL."""
from collections import defaultdict
import gzip
import math
import pickle
import shutil
import time
from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F
from run import (OUT,Model,Policy,GuardedPolicy,bank,source,split,read,readlines,append,save,checkpoint,
                 load,cached,dev,sha,init,mp,baseline,ride)
from policy_impl import (encode,panel_noise,generate,panel_kind,queries,panel_features,K,MOVES)
from maze.grid import destination,wave,locations


def shard_data(key,grp,limit=None):
    rows=readlines(OUT/"JM01b-shards.jsonl")
    for item in rows:
        n=item["file"]
        if not n.startswith(f"JM01b-{key}-{grp}-"): continue
        if limit is not None and int(n.split("-")[-1].split(".")[0])>=limit: continue
        assert item["sha256"]==sha(OUT/n)
        with gzip.open(OUT/n,"rb") as f: yield from pickle.load(f)


def true_map(level):
    g=level.grid
    c=np.frombuffer("".join(g).encode("ascii"),np.uint8).reshape(len(g),len(g[0]))
    return c!=ord("#")


def generator_batch(dataset,rng):
    picks=[dataset[i] for i in rng.integers(len(dataset),size=16)]
    h=max(len(v.memory) for v,_ in picks);w=max(len(v.memory[0]) for v,_ in picks)
    X=np.zeros((16,10,h,w),np.float32)
    Y=np.zeros((16,h,w),np.float32);mask=np.zeros_like(Y);canvas=np.zeros_like(Y)
    for i,(v,road) in enumerate(picks):
        f=encode(v);a,b=road.shape
        # The other cells are padding; mask hidden activations outside each real canvas.
        yy,xx=np.ogrid[:a,:b]
        order=(2*(yy%2)+(xx%2)-rng.integers(4))%4
        stage=rng.integers(4);unknown=f[0]==0
        f[8]=unknown & (order<stage) & road
        f[9]=unknown & (order<stage) & ~road
        X[i,:,:a,:b]=f;Y[i,:a,:b]=road
        mask[i,:a,:b]=unknown & (order==stage)
        canvas[i,:a,:b]=1
    return [torch.from_numpy(a).cuda() for a in (X,Y,mask,canvas[:,None])]


def JM02r1():
    assert (OUT/"JM01b-complete.json").is_file()
    data=[]
    for key in ("T00","T01"):
        cases=bank(key)
        for rec,snaps in shard_data(key,"fit"):
            truth=true_map(cases[rec["name"]][2])
            data.extend((v,truth) for _,v in snaps)
    torch.manual_seed(44002);rng=np.random.default_rng(44002)
    net=load("before.pt","cuda")
    from policy_impl import RoadNet
    net.generator=RoadNet().cuda()
    opt=torch.optim.AdamW(net.generator.parameters(),lr=.002,weight_decay=.0001)
    loss_sum=0.; den=0
    for step in range(1,1801):
        x,y,m,canvas=generator_batch(data,rng)
        logits=net.generator(x,canvas)
        n=m.sum()
        loss=(F.binary_cross_entropy_with_logits(logits,y,reduction="none")*m).sum()/n.clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.generator.parameters(),1.).item()
        first=next(net.generator.parameters())
        old=first.detach().clone() if step==1 else None
        opt.step()
        if step==1:
            change=(first-old).detach().norm().item()
            save("JM02r1-pilot.json",dict(device=str(first.device),weight_delta=change,grad=grad,
                 peak_bytes=torch.cuda.max_memory_reserved(),samples=len(data)))
            assert change>0 and grad>0
        loss_sum+=loss.item()*n.item();den+=int(n.item())
        if step%100==0:
            append("JM02r1-training.jsonl",dict(step=step,bce=loss_sum/max(den,1),cells=den,
                     peak_bytes=torch.cuda.max_memory_reserved()))
            loss_sum=0.;den=0
        if step%300==0:
            checkpoint(net,f"JM02r1-{step:04}.pt")
            print("JM02r1",step,flush=True)
    checkpoint(net,"generator.pt")


def reference_query(level,v,target):
    # Independent use of the native movement rule and reverse BFS on the true train level.
    h,w=len(level.grid),len(level.grid[0])
    groups=[[level.goal],locations(level.grid,"F"),locations(level.grid,"R"),[(target%w,target//w)]]
    ds=[];moves=[]
    for goals in groups:
        d={p:l for p,l,_ in wave(level.grid,goals)}
        length=d.get(v.position,-1);ds.append(length)
        moves.append([length>0 and d.get(destination(level.grid,v.position,m))==length-1 for m in MOVES])
    return ds,moves


def panel_record(v,d,m,truth,correct):
    _,votes=panel_features(v,d,m)
    unweighted=(m/np.maximum(1,m.sum(-1,keepdims=True))).mean(0)
    match=d[:,1:3]==truth[None,1:3]
    valid=truth>0
    def metrics(agg):
        has=agg.sum(-1)>0
        choice=agg.argmax(-1)
        return dict(hit=(has&correct[np.arange(4),choice]).astype(int).tolist(),
                    advice=has.astype(int).tolist(),mass=(agg*correct).sum(-1).tolist())
    return dict(exact=match.mean(0).tolist(),joint=float(match.all(-1).mean()),
                keep=int(match.all(-1).sum()),reach=(d>=0).mean(0).tolist(),
                brier=(((d>=0).mean(0)-(truth>=0))**2).tolist(),valid=valid.tolist(),
                filtered=metrics(votes),raw=metrics(unweighted),dist=d.tolist(),
                bits=(m*(1<<np.arange(8))).sum(-1).tolist())


def feature_job(job):
    key,group,level,rec,snaps=job
    net=cached("generator.pt")
    guard=GuardedPolicy(net.legacy)
    road=true_map(level)
    xs=[];bs=[];fs=[];ys=[];detail=[]
    for step,v in snaps:
        x,b,_,t=guard.inputs(v)
        pub=encode(v)
        true_d,true_a=queries(v,t,pub,road[None])
        d=true_d[0];a=true_a[0]
        assert list(d[1:3])==[r if r is not None else -1 for r in (v.fuel_distance,v.repair_distance)]
        if group=="diagnostic" and step==snaps[0][0]:
            native_d,native_a=reference_query(level,v,t)
            assert np.array_equal(d,native_d) and np.array_equal(a,native_a)
        joint=generate(net.generator,pub)
        if group=="diagnostic":
            modes={}
            for mode in ("joint","independent","single"):
                maps=panel_kind(joint,mode)
                known=pub[0]>0
                assert (maps[:,known]==road[known]).all() and (road[known]==pub[1][known]).all()
                if mode=="independent": assert np.array_equal(joint.sum(0),maps.sum(0))
                distances,moves=queries(v,t,pub,maps)
                modes[mode]=panel_record(v,distances,moves,d,a)
            # New module instance; evaluate fixed noise & inputs, never a shared random-stream state.
            if step==snaps[0][0]:
                fresh=load("generator.pt")
                assert np.array_equal(joint,generate(fresh.generator,encode(v)))
            hidden=pub[0]==0
            error=(joint.mean(0)-road)**2
            detail.append(dict(name=rec["name"],bank=key,step=step,position=v.position,target=t,
                         truth=d.tolist(),correct=(a*(1<<np.arange(8))).sum(-1).tolist(),
                         known=int((~hidden).sum()),hidden=int(hidden.sum()),brier_sum=float(error[hidden].sum()),
                         diversity=int(len(np.unique(joint.reshape(K,-1),axis=0))),modes=modes))
        else:
            distances,moves=queries(v,t,pub,joint)
            feat,_=panel_features(v,distances,moves)
            valid=a[3] & (b>-999)
            if valid.any():
                xs.append(x);bs.append(b);fs.append(feat);ys.append(valid)
    return detail,(xs,bs,fs,ys)


def feature_set(group):
    jobs=[]
    for key in ("T00","T01"):
        cases=bank(key)
        limit=None if group=="diagnostic" else {"T00":150,"T01":400}[key]
        for rec,snaps in shard_data(key,group,limit):
            jobs.append((key,group,cases[rec["name"]][2],rec,snaps))
    data=[[],[],[],[]]
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for i,(detail,arrays) in enumerate(pool.imap(feature_job,jobs,chunksize=1)):
            for row in detail: append("JM02d-observations.jsonl",row)
            for dst,src in zip(data,arrays): dst.extend(src)
            if (i+1)%100==0: print(group,i+1,flush=True)
    return tuple(np.asarray(z) for z in data)


def JM02d():
    feature_set("diagnostic")
    from report import diagnostic
    diagnostic()


def JM03():
    xs,bs,fs,ys=feature_set("fit")
    np.savez_compressed(OUT/"JM03-training.npz",geometry=xs,base=bs,panel=fs,labels=ys)
    torch.manual_seed(44003);rng=np.random.default_rng(44003)
    net=load("generator.pt","cuda")
    net.gain.fill_(1)
    for m in net.head:
        if isinstance(m,torch.nn.Linear): m.reset_parameters()
    torch.nn.init.zeros_(net.head[-1].weight);torch.nn.init.zeros_(net.head[-1].bias)
    net.legacy.requires_grad_(False)
    opt=torch.optim.AdamW(net.head.parameters(),lr=.001,weight_decay=.0001)
    for epoch in range(1,9):
        order=rng.permutation(len(xs));total=0.
        for start in range(0,len(xs),128):
            ids=order[start:start+128]
            x,b,f,y=[torch.from_numpy(v[ids]).cuda() for v in (xs,bs,fs,ys)]
            logits=net(x,b,f)
            loss=(-(logits.log_softmax(-1)*y).sum(-1)/y.sum(-1)).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.);opt.step()
            total+=len(ids)*loss.item()
        append("JM03-learning.jsonl",dict(epoch=epoch,ce=total/len(xs),n=len(xs)))
    best=-1
    with mp.get_context("spawn").Pool(3,initializer=init) as pool:
        for gain,tag in ((.4,"JM03-g40"),(.9,"JM03-g90")):
            net.gain.fill_(gain);checkpoint(net,tag+".pt")
            s=dev(pool,tag,tag+".pt")
            if s>best:
                best=s;shutil.copyfile(OUT/(tag+".pt"),OUT/"supervised.pt")
                save("JM03-selected.json",dict(tag=tag,success=s,gain=gain,sha256=sha(OUT/"supervised.pt")))


def reward(rec):
    return rec["success"]+.06*(int(rec["refuels"]>0)+int(rec["repairs"]>0))-.0005*min(rec["steps"],400)


def paired(job):
    case,weight,seed=job
    control=baseline(case)[0]
    r,h=ride(case,cached(weight),"joint",seed)
    return dict(**r,control=control,sampled_return=reward(r),baseline_return=reward(control),
                advantage=reward(r)-reward(control),seed=seed),h


def gradients(module):
    return math.sqrt(sum(v.grad.detach().square().sum().item() for v in module.parameters() if v.grad is not None))


def update(net,opt,episodes,pilot):
    rows=[];advantages=[]
    for rec,h in episodes:
        rows.extend(h)
        advantages.extend([rec["advantage"]/math.sqrt(len(h))/len(episodes)]*len(h))
    data=[np.asarray(z) for z in zip(*rows)]
    adv=np.asarray(advantages,np.float32)
    modules=(net.head,net.legacy.turn)
    old=[torch.cat([p.detach().flatten() for p in module.parameters()]).clone() for module in modules]
    def logits(indices):
        x,b,f=[torch.as_tensor(z[indices],device="cuda") for z in data[:3]]
        return net(x,b,f)/.65
    # Include every nondegenerate decision in probe selection if small, else uniform over such decisions.
    choices=np.flatnonzero((data[1]>-999).sum(-1)>1)
    indices=choices[np.linspace(0,len(choices)-1,min(len(choices),256),dtype=int)] if len(choices) else [0]
    with torch.no_grad(): prob=logits(indices).softmax(-1)
    def backward(multiplier):
        opt.zero_grad(set_to_none=True)
        for i in range(0,len(adv),192):
            ids=slice(i,i+192)
            act=torch.as_tensor(data[3][ids,None],device="cuda")
            lp=logits(ids).log_softmax(-1).gather(-1,act).squeeze(1)
            loss=-(lp*torch.as_tensor(adv[ids],device="cuda")*multiplier).sum()
            loss.backward()
        return [gradients(m) for m in modules]
    zero=backward(0.) if pilot else None
    grad=backward(1.)
    norm=torch.nn.utils.clip_grad_norm_([p for m in modules for p in m.parameters()],1.).item()
    opt.step()
    delta=[(torch.cat([p.detach().flatten() for p in m.parameters()])-v).norm().item() for m,v in zip(modules,old)]
    with torch.no_grad(): new=logits(indices).softmax(-1)
    if pilot: assert zero==[0.,0.]
    return dict(n=len(adv),device=str(next(net.head.parameters()).device),grad=grad,zero=zero,
                norm=norm,shift_l2=delta,prob_delta=(new-prob).abs().max().item(),probe_n=len(indices),
                probe_changes=int((new.argmax(-1)!=prob.argmax(-1)).sum()),peak_bytes=torch.cuda.max_memory_reserved())


def reinforce(stage):
    a,b=(1,2) if stage=="JM04p" else (3,32)
    torch.manual_seed(44004)
    groups=split()
    banks={k:bank(k) for k in ("T00","T01")}
    if a==3: assert (OUT/"JM04p-complete.json").is_file()
    weight="supervised.pt" if a==1 else "JM04p-u02.pt"
    net=load(weight,"cuda")
    net.generator.requires_grad_(False)
    opt=torch.optim.AdamW([*net.head.parameters(),*net.legacy.turn.parameters()],lr=.00015,weight_decay=.0001)
    if a==3: opt.load_state_dict(torch.load(OUT/"JM04p-u02-opt.pt",map_location="cuda",weights_only=True))
    best=-1 if a==1 else read("JM04-selected.json")["success"]
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for index in range(a,b+1):
            jobs=[]
            for j,(key,n) in enumerate((("T00",4),("T01",12))):
                for i in range(n):
                    name=groups[key]["rl"][(index-1)*n+i]
                    seed=int(np.random.SeedSequence([44004,index,j,i]).generate_state(1)[0])
                    jobs.append((banks[key][name],weight,seed))
            episodes=[]
            for rec,h in pool.imap(paired,jobs,chunksize=1):
                append(stage+"-train.jsonl",dict(update=index,**rec))
                episodes.append((rec,h))
            measure=update(net,opt,episodes,index<=2)
            tag=f"{stage}-u{index:02}";weight=tag+".pt"
            checkpoint(net,weight);torch.save(opt.state_dict(),OUT/(tag+"-opt.pt"))
            append(stage+"-updates.jsonl",dict(update=index,**measure))
            print(tag,measure["grad"],measure["prob_delta"],flush=True)
            if index==2:
                assert any(m["device"]=="cuda:0" and min(*m["grad"],*m["shift_l2"],m["prob_delta"])>0
                           for m in readlines(OUT/"JM04p-updates.jsonl"))
            if index in (2,8,16,32):
                score=dev(pool,tag,weight)
                if score>best:
                    best=score;shutil.copyfile(OUT/weight,OUT/"frozen.pt")
                    save("JM04-selected.json",dict(tag=tag,success=score,update=index,sha256=sha(OUT/"frozen.pt")))
    if b==32:
        from report import handoff
        handoff()


def JM04p(): reinforce("JM04p")
def JM04(): reinforce("JM04")


def JM05():
    with mp.get_context("spawn").Pool(3,initializer=init) as pool:
        for mode in ("independent","single"):
            dev(pool,"JM05-"+mode,"frozen.pt",mode)
    from report import summarize
    summarize()
