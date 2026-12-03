"""PP02 route supervision and PP03 hierarchical REINFORCE on full native episodes."""
from collections import Counter,defaultdict
import gzip
import math
import pickle
import shutil
import numpy as np
import torch
from run import (OUT,Model,Policy,load,checkpoint,sha,read,readlines,append,save,split,bank,
                 init,mp,cached,dev,baseline,ride)
from policy_impl import N_FEATURE,PERMS,map_indices,requirements,tails
import maps_base as e44
from torch.nn import functional as F


def shards(group):
    for item in readlines(OUT/"PP01-shards.jsonl"):
        if item["group"]!=group:continue
        p=OUT/item["file"]
        assert sha(p)==item["sha256"]
        with gzip.open(p,"rb") as f: yield from pickle.load(f)


def resource_label(row):
    f,h=np.searchsorted([5,12,24,60],[row["fuel"],row["health"]],side="left")
    return int(2*(5*f+h)+row["phase"])


def fit_reserves(net):
    rng=np.random.default_rng(51002)
    data=[(s["resource"],resource_label(s)) for _,obs in shards("fit") for s in obs]
    x=torch.from_numpy(np.stack([z[0] for z in data])).cuda()
    y=torch.tensor([z[1] for z in data],device="cuda")
    opt=torch.optim.AdamW(net.reserve.parameters(),lr=.001,weight_decay=.0001)
    for epoch in range(1,13):
        total=0.
        order=rng.permutation(len(data))
        for i in range(0,len(order),128):
            ids=order[i:i+128];loss=F.cross_entropy(net.reserve(x[ids]),y[ids])
            opt.zero_grad(set_to_none=True);loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.reserve.parameters(),1.).item()
            p=net.reserve[-1].weight
            old=p.detach().clone() if epoch==1 and i==0 else None
            opt.step();total+=len(ids)*loss.item()
            if old is not None:
                delta=(old-p).detach().norm().item();assert grad>0 and delta>0
                save("PP02-reserve-pilot.json",dict(device=str(p.device),grad=grad,delta=delta))
        append("PP02-reserve-learning.jsonl",dict(epoch=epoch,ce=total/len(data),n=len(data)))
    checkpoint(net,"reserve.pt")


def leg_coverage(v,net,p,mode,prob):
    """Audit route prefixes separately, without changing the registered actor or the pinned DLL."""
    pub=e44.encode(v);panel=e44.generate(net.e44.generator,pub)
    ds,_=e44.queries(v,int(p.sites[0]),pub,panel)
    idx=map_indices(v,ds)
    selector=np.broadcast_to(idx[:,None],(8,3)) if mode=="joint" else idx[PERMS]
    o1=p.plans.copy();o1[:,1:]=-1
    o2=p.plans.copy();o2[:,2:]=-1
    raw=requirements(v,pub,panel,p.sites,np.concatenate([o1,o2]),selector)
    tail=tails(prob)
    result={"worlds":int(len(np.unique(idx)))}
    for j,req in enumerate(np.split(raw,2,axis=1),1):
        eligible=(p.plans[:,j,None]>=0)&(p.z[...,0]>0)
        # A truncated prefix that reaches its station without touching B returns the sentinel third-leg failure.
        started=(req[...,4]==3)&eligible
        mass=tail[0][req[...,1],req[...,2]]+tail[1][req[...,1],req[...,3]]
        result[f"leg{j+1}"]=[int(8*eligible.sum()),int(started.sum()),float((mass*started).sum())]
    return result


def features(job):
    group,rec,obs=job
    net=cached("reserve.pt")
    modes=("joint","mixed") if group=="diagnostic" else ("joint",)
    result=[]
    for mode in modes:
        policy=Policy(net,mode);snapshots=[]
        for row in obs:
            p,req,prob,res=policy.prepare(row["view"],True)
            assert np.array_equal(p.sites,row["sites"]) and np.array_equal(p.plans,row["plans"])
            actual=row["alive"];teacher=row["good"]
            allowed=np.broadcast_to(p.z[...,0]>0,actual.shape)
            forecast=prob[:8].mean(0)
            if group=="fit":
                if teacher.any():snapshots.append((p.z,teacher))
            else:
                valid=allowed.sum()
                lost=actual&~(req[:8,...,0]>=0).any(0)
                data=dict(name=rec["name"],bank=rec["bank"],mode=mode,step=row["step"],
                          brier=float(np.square(forecast[allowed]-actual[allowed]).mean()),
                          ce=-math.log(max(float(res[resource_label(row)]),1e-12)),valid=int(valid),
                          true_alive=int(actual[allowed].sum()),false_blocked=int(lost.sum()),
                          no_path=bool(p.no_path),actual_early=int((actual&(row["early"]>0)).sum()),
                          failed_leg=[int(np.sum(req[:8,...,4][:,allowed]==j)) for j in (1,2,3)],
                          coverage=leg_coverage(row["view"],net,p,mode,res))
                snapshots.append((p.z,teacher,actual,p.sites[p.plans[:,0]],p.original,data))
        result.append((mode,snapshots))
    return result


def pack_z(rows,device):
    n=max(len(z) for z in rows)
    x=np.zeros((len(rows),n,8,N_FEATURE),np.float32)
    for i,z in enumerate(rows): x[i,:len(z)]=z
    return torch.as_tensor(x,device=device)


def prepare_data():
    fit=[];diagnostic=defaultdict(list)
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for group in ("fit","diagnostic"):
            jobs=((group,r,s) for r,s in shards(group))
            for i,parts in enumerate(pool.imap(features,jobs,chunksize=1)):
                for mode,ss in parts:
                    if group=="fit":fit.extend(ss)
                    else:diagnostic[mode].extend(ss)
                if (i+1)%100==0:print("features",group,i+1,flush=True)
    with gzip.open(OUT/"PP02-fit.pkl.gz","wb",compresslevel=2) as f:pickle.dump(fit,f)
    with gzip.open(OUT/"PP02-diag.pkl.gz","wb",compresslevel=2) as f:pickle.dump(dict(diagnostic),f)
    return fit,diagnostic


def fit_heads(net,fit):
    rng=np.random.default_rng(51002);net.gain.fill_(1)
    opt=torch.optim.AdamW([*net.plan.parameters(),*net.turn.parameters()],lr=.001,weight_decay=.0001)
    for ep in range(1,11):
        order=rng.permutation(len(fit));losses=np.zeros(2)
        for start in range(0,len(order),32):
            obs=[fit[i] for i in order[start:start+32]]
            z=pack_z([v[0] for v in obs],"cuda");n=z.shape[1]
            y=np.zeros((len(obs),n,8),np.float32)
            for i,(_,a) in enumerate(obs): y[i,:len(a)]=a/a.sum()
            y=torch.from_numpy(y).cuda()
            route,action=net.scores(z)
            l_route=-(y.sum(-1)*route.log_softmax(-1)).sum(-1).mean()
            l_action=-(y*action.log_softmax(-1)).sum((-1,-2)).mean()
            opt.zero_grad(set_to_none=True);(l_route+l_action).backward()
            torch.nn.utils.clip_grad_norm_([*net.plan.parameters(),*net.turn.parameters()],1.);opt.step()
            losses+=len(obs)*np.array([l_route.item(),l_action.item()])
        append("PP02-head-learning.jsonl",dict(epoch=ep,n=len(fit),ce=(losses/len(fit)).tolist(),
               peak_bytes=torch.cuda.max_memory_reserved()))
        checkpoint(net,"PP02-latest.pt")


@torch.inference_mode()
def diagnose(net,diagnostic):
    counts=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));examples=[]
    for mode,samples in diagnostic.items():
        for z,good,alive,addr,original,data in samples:
            r,a=net.scores(torch.from_numpy(z))
            i=int(r.argmax());move=int(a[i].argmax());truth=good.any()
            row=dict(**data,selected_plan=i,address=int(addr[i]),original=original,move=move,
                 any_teacher=bool(truth),chosen_success=bool(alive[i,move]),
                 any_turn_success=bool(alive[i].any()),shortest_pair=bool(good[i,move]),
                 shortest_address=bool(good[addr==addr[i]].any()),shortest_action=bool(good[:,move].any()))
            append("PP02-diagnostic.jsonl",row)
            metrics=counts[mode][row["name"]]
            for k in ("brier","ce","no_path","chosen_success","any_turn_success"):metrics[k].append(float(row[k]))
            if truth:
                for k in ("shortest_pair","shortest_address","shortest_action"):metrics[k].append(float(row[k]))
            if truth and not row["chosen_success"] and row["false_blocked"]>0 and mode=="joint" and len(examples)<10:
                examples.append(row)
    summary={}
    for mode,groups in counts.items():
        keys=sorted(set(k for d in groups.values() for k in d))
        summary[mode]={k:dict(maps=len(v),mean=float(np.mean(v))) for k in keys
                       if (v:=[np.mean(d[k]) for d in groups.values() if k in d])}
    save("PP02-diagnostic-summary.json",summary);save("PP02-counterexamples.json",examples)


def PP02():
    assert (OUT/"PP01-complete.json").is_file()
    torch.manual_seed(51002)
    net=load("before.pt","cuda");fit_reserves(net)
    fit,ds=prepare_data()
    fit_heads(net,fit)
    best=-1
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for gain,tag in ((.4,"PP02-g40"),(.9,"PP02-g90")):
            net.gain.fill_(gain);checkpoint(net,tag+".pt")
            score=dev(pool,tag,tag+".pt")
            if score>best:
                best=score;shutil.copyfile(OUT/(tag+".pt"),OUT/"supervised.pt")
                save("PP02-selected.json",dict(tag=tag,success=score,gain=gain,sha256=sha(OUT/"supervised.pt")))
    diagnose(load("supervised.pt"),ds)


def reward(r):
    return r["success"]+.06*(int(r["refuels"]>0)+int(r["repairs"]>0))-.0005*min(r["steps"],400)


def paired(job):
    case,weight,seed=job
    control=baseline(case,cached("before.pt"))
    row,h=ride(case,cached(weight),"joint",seed)
    return dict(**row,control=control,sampled_return=reward(row),baseline_return=reward(control),
                advantage=reward(row)-reward(control),seed=seed),h


def norm(m):
    return math.sqrt(sum(v.grad.detach().square().sum().item() for v in m.parameters() if v.grad is not None))


def update(net,opt,episodes,pilot):
    rows=[];addresses=[];pi=[];ai=[];weights=[]
    for row,(zs,h) in episodes:
        adv=row["advantage"]/math.sqrt(row["steps"])/len(episodes)
        assert sum(h.values())==row["steps"]
        for (ix,p,a),n in h.items():
            z,addr=zs[ix];rows.append(z);addresses.append(addr);pi.append(p);ai.append(a);weights.append(adv*n)
    ids=[i for i,z in enumerate(rows) if len(np.unique(addresses[i]))>1 and (z[0,:,0]>0).sum()>1]
    if not ids:ids=list(range(len(rows)))
    ids=[ids[i] for i in np.linspace(0,len(ids)-1,min(len(ids),128),dtype=int)]
    probe=pack_z([rows[i] for i in ids],"cuda")
    keys=np.zeros(probe.shape[:2],np.int64)
    for j,i in enumerate(ids):keys[j,:len(addresses[i])]=addresses[i]
    keys=torch.from_numpy(keys).cuda()
    def probabilities(z):
        r,a=net.scores(z);pr=(r/.7).softmax(-1);pa=(a/.7).softmax(-1)
        address=pr.new_zeros((len(pr),7)).scatter_add_(1,keys,pr)
        return pr,address,(pr.unsqueeze(-1)*pa).sum(-2)
    with torch.no_grad(): pre=probabilities(probe)
    modules=[net.plan,net.turn]
    old=[torch.cat([p.detach().flatten() for p in m.parameters()]).clone() for m in modules]
    def backward(scale):
        opt.zero_grad(set_to_none=True)
        for i in range(0,len(rows),64):
            s=slice(i,i+64);z=pack_z(rows[s],"cuda");r,a=net.scores(z);n=torch.arange(len(z),device="cuda")
            idx=torch.tensor(pi[s],device="cuda");actions=torch.tensor(ai[s],device="cuda")
            logp=(r/.7).log_softmax(-1)[n,idx]+(a[n,idx]/.7).log_softmax(-1)[n,actions]
            loss=-(logp*torch.tensor(weights[s],dtype=torch.float32,device="cuda")*scale).sum();loss.backward()
        return [norm(m) for m in modules]
    null=backward(0.) if pilot else None;grads=backward(1.)
    total=torch.nn.utils.clip_grad_norm_([*net.plan.parameters(),*net.turn.parameters()],1.).item()
    opt.step()
    delta=[(torch.cat([p.detach().flatten() for p in m.parameters()])-orig).norm().item() for m,orig in zip(modules,old)]
    with torch.no_grad(): post=probabilities(probe)
    shifts=[(b-a).abs().max().item() for a,b in zip(pre,post)]
    return dict(device=str(next(net.plan.parameters()).device),reward_grad=grads,zero_grad=null,
        weight_shift=delta,total_norm=total,probability_shift=shifts,probe=len(probe),
        sampled_steps=sum(r["steps"] for r,_ in episodes),peak_bytes=torch.cuda.max_memory_reserved())


def reinforce(stage):
    a,b=(1,2) if stage=="PP03p" else (3,24)
    if a==3:assert (OUT/"PP03p-complete.json").is_file()
    torch.manual_seed(51003)
    banks={k:bank(k) for k in ("T00","T01")};groups=split()
    weight="supervised.pt" if a==1 else "PP03p-u02.pt"
    net=load(weight,"cuda")
    opt=torch.optim.AdamW([*net.plan.parameters(),*net.turn.parameters()],lr=.0002,weight_decay=.0001)
    if a==3:opt.load_state_dict(torch.load(OUT/"PP03p-u02-opt.pt",map_location="cuda",weights_only=True))
    best=-1 if a==1 else read("PP03-selected.json")["success"]
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for index in range(a,b+1):
            jobs=[]
            for j,(key,n) in enumerate((("T00",4),("T01",12))):
                for i in range(n):
                    name=groups[key]["rl"][(index-1)*n+i]
                    seed=int(np.random.SeedSequence([51003,index,j,i]).generate_state(1)[0])
                    jobs.append((banks[key][name],weight,seed))
            eps=[]
            for rec,h in pool.imap(paired,jobs,chunksize=1):
                append(stage+"-train.jsonl",dict(update=index,**rec));eps.append((rec,h))
            measure=update(net,opt,eps,index<=2)
            tag=f"{stage}-u{index:02}";weight=tag+".pt"
            checkpoint(net,weight);torch.save(opt.state_dict(),OUT/(tag+"-opt.pt"))
            append(stage+"-updates.jsonl",dict(update=index,**measure))
            print(tag,measure["reward_grad"],measure["probability_shift"],flush=True)
            if index==2:
                assert any(m["device"]=="cuda:0" and min(*m["reward_grad"],*m["weight_shift"],*m["probability_shift"])>0
                    and m["zero_grad"]==[0.,0.] for m in readlines(OUT/"PP03p-updates.jsonl"))
            if index in (2,8,16,24):
                score=dev(pool,tag,weight)
                if score>best:
                    best=score;shutil.copyfile(OUT/weight,OUT/"frozen.pt")
                    save("PP03-selected.json",dict(tag=tag,success=score,update=index,sha256=sha(OUT/"frozen.pt")))
    if b==24:
        from report import handoff
        handoff()


def PP03p():reinforce("PP03p")
def PP03():reinforce("PP03")
def PP04():
    with mp.get_context("spawn").Pool(4,initializer=init) as pool:
        for mode in ("mixed","pinned"):
            dev(pool,"PP04-"+mode,"frozen.pt",mode)
    from report import summarize
    summarize()
