"""Supervised T01 labels, complete matched solver diagnostics, then native GPU REINFORCE."""
from collections import defaultdict,Counter
import gzip
import hashlib
import math
import pickle
import shutil
import numpy as np
import torch
from torch.nn import functional as F
from run import (OUT,D,R,rows,read,sha,split,bank,load,cached,save,append,checkpoint,init,mp,dev,baseline,ride)
from policy_impl import (Policy,equalities,panel_features,distributions,search,YES,NO,UNKNOWN,N_PANEL)
from proposals import encode,generate,RoadNet
from maze.grid import destination,wave,locations
from policy import MOVES


def shards(group,limit=None):
    seen=set()
    ordered=split()[group]
    wanted=set(ordered if limit is None else ordered[:limit])
    for item in rows(OUT/"DS01-shards.jsonl"):
        if item["group"]!=group:continue
        n=item["file"]
        if limit is not None and int(n.split("-")[-1].split(".")[0])>=limit:continue
        p=OUT/n;assert sha(p)==item["sha256"]
        with gzip.open(p,"rb") as f:rr=pickle.load(f)
        for rec,obs in rr:
            if rec["name"] not in wanted:continue
            assert rec["name"] not in seen;seen.add(rec["name"])
            yield rec,obs
    assert seen==wanted


def truth_grid(level):
    g=level.grid
    return np.frombuffer("".join(g).encode("ascii"),np.uint8).reshape(len(g),len(g[0]))!=ord("#")


def generator_batch(dataset,rng):
    picks=[dataset[i] for i in rng.integers(len(dataset),size=16)]
    h=max(len(v.memory) for v,_ in picks);w=max(len(v.memory[0]) for v,_ in picks)
    X=np.zeros((16,10,h,w),np.float32)
    Y=np.zeros((16,h,w),np.float32);mask=np.zeros_like(Y);canvas=np.zeros_like(Y)
    for i,(v,road) in enumerate(picks):
        f=encode(v);a,b=road.shape
        assert not f[6:8].any()
        yy,xx=np.ogrid[:a,:b];order=(2*(yy%2)+(xx%2)-rng.integers(4))%4
        stage=rng.integers(4);unknown=f[0]==0
        f[8]=unknown&(order<stage)&road;f[9]=unknown&(order<stage)&~road
        X[i,:,:a,:b]=f;Y[i,:a,:b]=road;mask[i,:a,:b]=unknown&(order==stage);canvas[i,:a,:b]=1
    return [torch.from_numpy(a).cuda() for a in (X,Y,mask,canvas[:,None])]


def DS02g():
    assert (OUT/"DS01-complete.json").is_file()
    cases=bank("T01");data=[]
    for rec,obs in shards("fit"):
        road=truth_grid(cases[rec["name"]][2]);data.extend((v,road) for _,v in obs)
    torch.manual_seed(56002);rng=np.random.default_rng(56002)
    net=load("before.pt","cuda");net.generator=RoadNet().cuda()
    opt=torch.optim.AdamW(net.generator.parameters(),lr=.002,weight_decay=.0001)
    total=0.;den=0
    for step in range(1,1501):
        x,y,m,c=generator_batch(data,rng);pred=net.generator(x,c)
        count=m.sum();loss=(F.binary_cross_entropy_with_logits(pred,y,reduction="none")*m).sum()/count.clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.generator.parameters(),1.).item()
        first=next(net.generator.parameters());old=first.detach().clone() if step==1 else None
        opt.step()
        if old is not None:
            delta=(first-old).detach().norm().item();assert grad>0 and delta>0
            save("DS02g-pilot.json",dict(device=str(first.device),grad=grad,delta=delta,samples=len(data),
                       peak_bytes=torch.cuda.max_memory_reserved()))
        total+=count.item()*loss.item();den+=int(count.item())
        if step%100==0:
            append("DS02g-learning.jsonl",dict(step=step,bce=total/max(1,den),cells=den,peak_bytes=torch.cuda.max_memory_reserved()))
            total=0.;den=0
        if step%300==0:
            checkpoint(net,f"DS02g-{step:04}.pt");print("DS02g",step,flush=True)
    checkpoint(net,"generator.pt")


def labels(level,v,target,fields):
    w=len(v.memory[0]);goals=[[level.goal],locations(level.grid,"F"),locations(level.grid,"R"),[(target%w,target//w)]]
    lens=[];correct=[]
    for group in goals:
        key=tuple(group)
        if key not in fields:fields[key]={p:l for p,l,_ in wave(level.grid,group)}
        d=fields[key];length=d.get(v.position,-1);lens.append(length)
        correct.append([length>0 and (q:=destination(level.grid,v.position,m)) is not None and d.get(q)==length-1 for m in MOVES])
    assert lens[1:3]==[-1 if x is None else x for x in (v.fuel_distance,v.repair_distance)]
    return np.array(lens),np.asarray(correct,bool)


def canonical_digest(worlds):
    return hashlib.sha256(b"".join(sorted(b.tobytes() for b in worlds))).hexdigest()


def native_witness(v,board,pub,target):
    h,w=board.shape;px,py=v.position;goal=(px+v.dx,py+v.dy)
    cells=np.where(board,".","#");cells[pub[3]>0]="F";cells[pub[4]>0]="R"
    cells[goal[1],goal[0]]="B";grid=tuple("".join(r) for r in cells)
    d=[];bits=[]
    for sites in ([goal],locations(grid,"F"),locations(grid,"R"),[(target%w,target//w)]):
        field={p:n for p,n,_ in wave(grid,sites)};length=field.get(v.position,-1)
        d.append(length)
        bits.append(sum((1<<i) for i,m in enumerate(MOVES) if length>0 and (q:=destination(grid,v.position,m)) is not None and field.get(q)==length-1))
    return d,bits


def feature_job(job):
    group,level,rec,snaps=job;net=cached("generator.pt");actor=Policy(net);fields={}
    result=[];examples=[]
    for step,v in snaps:
        x,b,_,target=actor.guard.inputs(v);pub=encode(v);maps=generate(net.generator,pub)
        detail=group=="diagnostic"
        s=search(v,pub,maps,target,keep=detail)
        assert s.stats[3]!=NO
        lens,correct=labels(level,v,target,fields)
        if not detail:
            y=correct[3]&(b>-999)
            if y.any():
                z=panel_features(v,s,"joint")[0];result.append((x,b,z,y))
            continue
        known=pub[0]>0
        assert (maps[:,known]==pub[1][known]).all() and (s.boards[:,known]==pub[1][known]).all()
        eq=equalities(v,s);both=eq.all(1)
        assert (s.stats[3]==YES)==bool(both.any())
        ds={};votes_all={}
        for mode in ("joint","masked","separate","raw"):
            z,votes,common=panel_features(v,s,mode);votes_all[mode]=votes
            action=votes.argmax(-1);has=votes.sum(-1)>0
            hit=has&correct[np.arange(4),action]
            ds[mode]=dict(move=np.where(has,action,-1).tolist(),hit=hit.tolist(),
                mass=(votes*correct).sum(-1).tolist(),entropy=z[0,-4:].tolist(),reach=z[0,8:12].tolist(),
                common=(common*(1<<np.arange(8))).sum(-1).tolist(),n_moves=(votes>0).sum(-1).tolist())
        raw_both=bool(both[s.rawids].any())
        proof=[]
        if step==snaps[0][0]:
            fresh=load("generator.pt");again=generate(fresh.generator,encode(v))
            assert np.array_equal(maps,again)
            other=search(v,pub,again,target,keep=True)
            assert np.array_equal(s.boards,other.boards) and np.array_equal(s.stats,other.stats)
            if both.any():
                idx=int(np.flatnonzero(both)[0]);dcheck,bcheck=native_witness(v,s.boards[idx],pub,target)
                assert np.array_equal(s.distances[idx,:4],dcheck) and np.array_equal(s.masks[idx],bcheck)
            legal=[a for a,m in enumerate(MOVES) if destination(v.memory,v.position,m) is not None][:2]
            for k in (1,2):
                if lens[k]<=0:continue
                for a in legal:
                    dx,dy=MOVES[a].value;nx=v.position[0]+dx;ny=v.position[1]+dy
                    forced=search(v,pub,maps,target,extra=k,neighbor=ny*len(v.memory[0])+nx,wanted=int(lens[k]-1),keep=True)
                    status=int(forced.stats[3])
                    assert not (status==NO and correct[k,a])
                    if status==YES:
                        i=int(forced.stats[9]);wd,wb=native_witness(v,forced.boards[i],pub,target)
                        assert wd[1:3]==lens[1:3].tolist() and wb[k]&(1<<a)
                    proof.append(dict(kind=k,action=a,answer=status,true_first=bool(correct[k,a]),nodes=int(forced.stats[1])))
        exact_boards=s.boards[both]
        if len(exact_boards):
            edits=min(int(np.count_nonzero(m!=raw)) for m in exact_boards for raw in maps)
        else:edits=None
        row=dict(name=rec["name"],family=rec["family"],step=step,position=v.position,readings=lens[1:3].tolist(),
            target=target,lengths=lens.tolist(),truth=(correct*(1<<np.arange(8))).sum(-1).tolist(),
            pool=int(len(eq)),raw_unique=int(len(np.unique(s.rawids))),eq_f=int(eq[:,0].sum()),eq_r=int(eq[:,1].sum()),
            joint=int(both.sum()),raw_joint=raw_both,status=int(s.stats[3]),min_edits=edits,
            nodes=int(s.stats[1]),prunes=int(s.stats[2]),cutoffs=int(s.stats[4]),cubes=int(s.stats[5]),bfs=int(s.stats[6]),
            lower=s.stats[7:9].tolist(),modes=ds,forced=proof,known=int(known.sum()),
            changed_mass=bool(np.max(np.abs(votes_all["joint"]-votes_all["masked"]))>1e-8),
            deterministic_proposal_sha=hashlib.sha256(maps.tobytes()).hexdigest(),pool_sha=canonical_digest(s.boards))
        result.append(row)
        if len(examples)<2 and both.any() and lens[0]>0 and ds["joint"]["common"][0] and not (ds["joint"]["common"][0]&row["truth"][0]):
            i=int(np.flatnonzero(both)[0]);examples.append(dict(name=rec["name"],step=step,view=list(v.memory),
                readings=row["readings"],true_B=row["truth"][0],witness_B=ds["joint"]["common"][0],
                witness=["".join("." if cell else "#" for cell in line) for line in s.boards[i]],true_grid=list(level.grid)))
    return result,examples


def feature_set(group):
    cases=bank("T01")
    banknames=split()[group]
    jobs=((group,cases[rec["name"]][2],rec,obs) for rec,obs in shards(group,500 if group=="fit" else None))
    retained=[];examples=[]
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for i,(rr,ex) in enumerate(pool.imap(feature_job,jobs,chunksize=1)):
            if group=="fit":retained.extend(rr)
            else:
                for r in rr:append("DS02d-observations.jsonl",r)
                examples.extend(ex[:max(0,12-len(examples))])
            if (i+1)%100==0:print(group,i+1,flush=True)
    if group=="diagnostic":save("DS02d-counterexamples.json",examples)
    return retained


def DS02d():
    assert (OUT/"DS02g-complete.json").is_file()
    feature_set("diagnostic")
    from report import diagnostic
    diagnostic()


def DS02s_r1():
    assert (OUT/"DS02d-complete.json").is_file()
    data=feature_set("fit")
    xs,bs,fs,ys=[np.asarray(z) for z in zip(*data)]
    np.savez_compressed(OUT/"DS02s-r1-training.npz",geometry=xs,base=bs,panel=fs,labels=ys)
    names=split()["fit"][:500]
    save("DS02s-r1-fit.json",dict(maps=len(names),accepted=len(xs),names=names,
         ordered_name_sha=hashlib.sha256("\n".join(names).encode()).hexdigest()))
    torch.manual_seed(56003);rng=np.random.default_rng(56003)
    net=load("generator.pt","cuda");net.gain.fill_(1)
    for m in net.head:
        if isinstance(m,torch.nn.Linear):m.reset_parameters()
    torch.nn.init.zeros_(net.head[-1].weight);torch.nn.init.zeros_(net.head[-1].bias)
    net.legacy.requires_grad_(False)
    opt=torch.optim.AdamW(net.head.parameters(),lr=.001,weight_decay=.0001)
    for ep in range(1,11):
        order=rng.permutation(len(xs));total=0.
        for start in range(0,len(order),128):
            ids=order[start:start+128];x,b,f,y=[torch.from_numpy(z[ids]).cuda() for z in (xs,bs,fs,ys)]
            loss=(-(net(x,b,f).log_softmax(-1)*y).sum(-1)/y.sum(-1)).mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.);opt.step()
            total+=len(ids)*loss.item()
        checkpoint(net,"DS02s-r1-latest.pt");append("DS02s-r1-learning.jsonl",dict(epoch=ep,n=len(xs),ce=total/len(xs)))
    best=-1
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for gain,tag in ((.4,"DS02s-r1-g40"),(.9,"DS02s-r1-g90")):
            net.gain.fill_(gain);checkpoint(net,tag+".pt");sc=dev(pool,tag,tag+".pt")
            if sc>best:
                best=sc;shutil.copyfile(OUT/(tag+".pt"),OUT/"supervised.pt");save("DS02s-r1-selected.json",dict(tag=tag,success=sc,gain=gain,sha256=sha(OUT/"supervised.pt")))


def reward(r):
    return r["success"]+.06*(int(r["refuels"]>0)+int(r["repairs"]>0))-.0005*min(r["steps"],400)


def paired(job):
    case,weight,seed=job
    control=baseline(case)[0]
    r,h=ride(case,cached(weight),"joint",seed)
    return dict(**r,control=control,sampled_return=reward(r),baseline_return=reward(control),
                advantage=reward(r)-reward(control),seed=seed),h


def gradients(module):
    return math.sqrt(sum(v.grad.detach().square().sum().item() for v in module.parameters() if v.grad is not None))


def update(net,opt,episodes,pilot):
    samples=[];advantages=[]
    for rec,h in episodes:
        samples.extend(h)
        advantages.extend([rec["advantage"]/math.sqrt(len(h))/len(episodes)]*len(h))
    data=[np.asarray(z) for z in zip(*samples)]
    adv=np.asarray(advantages,np.float32)
    modules=(net.head,net.legacy.turn)
    old=[torch.cat([p.detach().flatten() for p in module.parameters()]).clone() for module in modules]
    def logits(indices):
        x,b,f=[torch.as_tensor(z[indices],device="cuda") for z in data[:3]]
        return net(x,b,f)/.65
    choices=np.flatnonzero((data[1]>-999).sum(-1)>1)
    indices=choices[np.linspace(0,len(choices)-1,min(len(choices),256),dtype=int)] if len(choices) else [0]
    with torch.no_grad():prob=logits(indices).softmax(-1)
    def backward(multiplier):
        opt.zero_grad(set_to_none=True)
        for i in range(0,len(adv),192):
            ids=slice(i,i+192)
            act=torch.as_tensor(data[3][ids,None],device="cuda")
            lp=logits(ids).log_softmax(-1).gather(-1,act).squeeze(1)
            loss=-(lp*torch.as_tensor(adv[ids],device="cuda")*multiplier).sum();loss.backward()
        return [gradients(m) for m in modules]
    zero=backward(0.) if pilot else None
    grad=backward(1.)
    norm=torch.nn.utils.clip_grad_norm_([p for m in modules for p in m.parameters()],1.).item()
    opt.step()
    delta=[(torch.cat([p.detach().flatten() for p in m.parameters()])-v).norm().item() for m,v in zip(modules,old)]
    with torch.no_grad():new=logits(indices).softmax(-1)
    if pilot:assert zero==[0.,0.]
    return dict(n=len(adv),device=str(next(net.head.parameters()).device),grad=grad,zero=zero,
                norm=norm,shift_l2=delta,prob_delta=(new-prob).abs().max().item(),probe_n=len(indices),
                probe_changes=int((new.argmax(-1)!=prob.argmax(-1)).sum()),peak_bytes=torch.cuda.max_memory_reserved())


def reinforce(stage):
    assert read("DS02d-summary.json")["changed_mass"]>0
    a,b=(1,2) if stage=="DS03p" else (3,24)
    torch.manual_seed(56004);names=split()["rl"];cases=bank("T01")
    if a==3:assert (OUT/"DS03p-complete.json").is_file()
    weight="supervised.pt" if a==1 else "DS03p-u02.pt"
    net=load(weight,"cuda")
    net.generator.requires_grad_(False)
    opt=torch.optim.AdamW([*net.head.parameters(),*net.legacy.turn.parameters()],lr=.00015,weight_decay=.0001)
    if a==3:opt.load_state_dict(torch.load(OUT/"DS03p-u02-opt.pt",map_location="cuda",weights_only=True))
    best=-1 if a==1 else read("DS03-selected.json")["success"]
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for index in range(a,b+1):
            jobs=[]
            for i,n in enumerate(names[(index-1)*16:index*16]):
                seed=int(np.random.SeedSequence([56004,index,i]).generate_state(1)[0])
                jobs.append((cases[n],weight,seed))
            episodes=[]
            for rec,h in pool.imap(paired,jobs,chunksize=1):
                append(stage+"-train.jsonl",dict(update=index,**rec));episodes.append((rec,h))
            measure=update(net,opt,episodes,index<=2)
            tag=f"{stage}-u{index:02}";weight=tag+".pt"
            checkpoint(net,weight);torch.save(opt.state_dict(),OUT/(tag+"-opt.pt"))
            append(stage+"-updates.jsonl",dict(update=index,**measure))
            print(tag,measure["grad"],measure["prob_delta"],flush=True)
            if index==2:
                assert any(m["device"]=="cuda:0" and min(*m["grad"],*m["shift_l2"],m["prob_delta"])>0
                           and m["zero"]==[0.,0.] for m in rows(OUT/"DS03p-updates.jsonl"))
            if index in (2,8,16,24):
                score=dev(pool,tag,weight)
                if score>best:
                    best=score;shutil.copyfile(OUT/weight,OUT/"frozen.pt")
                    save("DS03-selected.json",dict(tag=tag,success=score,update=index,sha256=sha(OUT/"frozen.pt")))
    if b==24:
        from report import handoff
        handoff()


def DS03p():reinforce("DS03p")
def DS03():reinforce("DS03")
def DS04():
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for mode in ("masked","separate","raw"):dev(pool,"DS04-"+mode,"frozen.pt",mode)
    from report import summarize
    summarize()
