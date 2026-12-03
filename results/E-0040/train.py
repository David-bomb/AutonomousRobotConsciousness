"""Nearest-direction labels and physical REINFORCE on registered native episodes."""
from collections import Counter
import hashlib
import math
import multiprocessing
import shutil
from run import (DATA,append,bank,base_ride,cached,dev_job,entries,evaluate,get_split,init_worker,
                 load,np,obj,ride,save,sha,torch,weights)


def datasets(group):
    shards=entries(DATA/"PH01-shards.jsonl")
    assert len(shards)==4
    data={}
    for r in shards:
        if r["group"]!=group:
            continue
        path=DATA/r["file"]
        assert sha(path)==r["sha256"]
        with np.load(path) as arrays:
            data[r["bank"]]=tuple(arrays[n] for n in ("features","labels","meta"))
    return data


@torch.no_grad()
def diagnose(net,tag,ablate=False):
    records={}
    for key,(features,labels,meta) in datasets("diagnostic").items():
        scores=[]
        for i in range(0,len(features),256):
            scores.append(net.ranking(torch.from_numpy(features[i:i+256]),ablate=ablate).numpy())
        prediction=np.concatenate(scores).argmax(-1)
        prior=np.where(features[...,0]>.5,-features[...,4],-10000.).argmax(-1)
        counts=features[...,10]
        joint=np.where(counts.sum(-1)>0,counts.argmax(-1),prior)
        hit=lambda a: np.take_along_axis(labels,a[...,None],axis=-1).squeeze(-1)
        live,base,witness=hit(prediction),hit(prior),hit(joint)
        valid=labels.any(-1)
        excess=features[...,3].max(-1)>0
        present=features[...,12].max(-1)>.5
        rows={}
        for which,m in (("all",valid),("excess",valid&excess),("joint",valid&present),("no_joint",valid&~present),
                        ("excess_joint",valid&excess&present),("excess_no_joint",valid&excess&~present)):
            for label,k in (("FR",slice(None)),("F",slice(0,1)),("R",slice(1,2))):
                mask=m[:,k]
                p=live[:,k][mask]; b=base[:,k][mask]
                rows[which+"-"+label]=dict(n=int(mask.sum()),hit=int(p.sum()),prior=int(b.sum()),
                       witness_only=int(witness[:,k][mask].sum()),gain=int((p&~b).sum()),loss=int((~p&b).sum()))
        records[key]=rows
        np.savez_compressed(DATA/f"{tag}-{key}-predictions.npz",prediction=prediction.astype("i1"),
                            optimistic=prior.astype("i1"),witness=joint.astype("i1"),
                            correct=live,valid=valid,excess=excess,has_joint=present)
    save(tag+"-ranking.json",records)


def fit():
    torch.manual_seed(40002)
    rng=np.random.default_rng(40002)
    all_fit=list(datasets("fit").values())
    x=np.concatenate([v[0] for v in all_fit])
    y=np.concatenate([v[1] for v in all_fit])
    net=load("before.pt","cuda")
    opt=torch.optim.AdamW(net.rank.parameters(),lr=.001,weight_decay=.0001)
    diagnose(load("before.pt"),"PH00")
    for ep in range(1,9):
        order=rng.permutation(len(x))
        total=0.; den=0
        for i in range(0,len(order),128):
            ids=order[i:i+128]
            feat=torch.from_numpy(x[ids]).to("cuda")
            correct=torch.from_numpy(y[ids]).to("cuda")
            scores=net.ranking(feat)
            num=correct.sum(-1)
            valid=num>0
            loss=(-(scores.log_softmax(-1)*correct).sum(-1)/num.clamp_min(1))[valid].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.rank.parameters(),1.).item()
            opt.step()
            count=int(valid.sum())
            total+=count*loss.item(); den+=count
        append("PH02-learning.jsonl",dict(epoch=ep,ce=total/den,queries=den,last_gradient=norm,
               peak_bytes=torch.cuda.max_memory_allocated()))
        weights(net,"PH02-latest.pt")
    cases=bank("dev")
    best=-1
    for gain,tag in ((.35,"PH02-g35"),(.8,"PH02-g80")):
        net.gain.fill_(gain)
        weights(net,tag+".pt")
        score=evaluate(cases,tag+".pt",tag)
        if score>best:
            best=score
            shutil.copyfile(DATA/(tag+".pt"),DATA/"supervised.pt")
            save("PH02-selected.json",dict(tag=tag,score=best,gain=gain,sha256=sha(DATA/"supervised.pt")))
    diagnose(load("supervised.pt"),"PH02")


def reward(r):
    return r["success"]+.06*((r["refuels"]>0)+(r["repairs"]>0))-.0005*min(r["steps"],400)


_reference=None


def paired(job):
    global _reference
    case,weight,seed=job
    if _reference is None:
        _reference=load("before.pt")
    control=base_ride(case,_reference)[0]
    r,h=ride(case,cached(weight),seed=seed)
    return dict(**r,control=control,sampled_return=reward(r),baseline_return=reward(control),seed=seed),h


def digest(module):
    return hashlib.sha256(b"".join(v.detach().cpu().contiguous().numpy().tobytes() for v in module.parameters())).hexdigest()


def tensors(h,device):
    return [torch.as_tensor(np.asarray(v),device=device) for v in zip(*h)]


def update(net,opt,episodes):
    samples=[]; advantages=[]
    for row,h in episodes:
        a=row["sampled_return"]-row["baseline_return"]
        samples.extend(h)
        advantages.extend([a/math.sqrt(row["steps"])/len(episodes)]*len(h))
    adv=np.asarray(advantages,dtype=np.float32)
    modules=(net.legacy.turn,net.rank)
    previous=[[v.detach().clone() for v in m.parameters()] for m in modules]
    old=[digest(m) for m in modules]
    # Select both generic and station-directed physical choices when available.
    station=[i for i,h in enumerate(samples) if h[3]>=0]
    ids=np.unique(np.r_[np.linspace(0,len(samples)-1,min(128,len(samples)),dtype=int),
                        np.asarray(station[:128],dtype=int)])
    probe=tensors([samples[i] for i in ids],"cuda")
    with torch.no_grad():
        bp=(net(*probe[:4])/.65).softmax(-1)
    opt.zero_grad(set_to_none=True)
    for j in range(0,len(samples),192):
        z=tensors(samples[j:j+192],"cuda")
        logits=net(*z[:4])
        lp=(logits/.65).log_softmax(-1).gather(-1,z[4][:,None]).squeeze(-1)
        loss=-(lp*torch.from_numpy(adv[j:j+len(lp)]).to("cuda")).sum()
        loss.backward()
    grads=[math.sqrt(sum(v.grad.detach().square().sum().item() for v in m.parameters() if v.grad is not None)) for m in modules]
    norm=torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.).item()
    opt.step()
    new=[digest(m) for m in modules]
    shifts=[math.sqrt(sum((a-b).detach().square().sum().item() for a,b in zip(m.parameters(),past))) for m,past in zip(modules,previous)]
    with torch.no_grad():
        ap=(net(*probe[:4])/.65).softmax(-1)
        dp=(ap-bp).abs().max().item()
        flips=int((ap.argmax(-1)!=bp.argmax(-1)).sum())
    return dict(steps=len(samples),episodic_grad=grads,total_norm=norm,shift_l2=shifts,
                sha_before=old,sha_after=new,probe_n=len(ids),probability_delta=dp,probe_flips=flips,
                device=str(next(net.rank.parameters()).device),peak_bytes=torch.cuda.max_memory_allocated())


def parallel_dev(pool,cases,tag):
    counts,families,ct=Counter(),Counter(),Counter()
    for row in pool.imap(dev_job,[(c,tag+".pt",False) for c in cases.values()]):
        append(tag+"-dev.jsonl",row)
        counts[row["status"]]+=1; families[row["family"]]+=row["success"]; ct.update(row["counter"])
    save(tag+"-score.json",dict(success=counts["SUCCESS"],statuses=dict(counts),families=dict(families),counters=dict(ct)))
    return counts["SUCCESS"]


def reinforce(stage):
    torch.manual_seed(40003)
    split=get_split()
    banks={k:bank(k) for k in ("T00","T01")}
    cases=bank("dev")
    start,end=(1,2) if stage=="PH03" else (3,32)
    if stage=="PH04":
        assert (DATA/"PH03-complete.json").is_file()
    name="supervised.pt" if start==1 else "PH03-u02.pt"
    net=load(name,"cuda")
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.00015,weight_decay=.0001)
    if start==3:
        opt.load_state_dict(torch.load(DATA/"PH03-u02-opt.pt",map_location="cuda",weights_only=True))
    best=-1 if start==1 else obj("PH-RL-selected.json")["score"]
    with multiprocessing.get_context("spawn").Pool(4,initializer=init_worker) as pool:
        for step in range(start,end+1):
            live=f"{stage}-live-{step:02}.pt"
            weights(net,live)
            jobs=[]
            for i in range(16):
                for j,k in enumerate(("T00","T01")):
                    case=banks[k][split[k]["rl"][(step-1)*16+i]]
                    seed=int(np.random.SeedSequence([40003,step,i,j]).generate_state(1)[0])
                    jobs.append((case,live,seed))
            episodes=[]
            for r,h in pool.imap(paired,jobs,chunksize=1):
                append(stage+"-train.jsonl",dict(update=step,**r))
                episodes.append((r,h))
            measure=update(net,opt,episodes)
            del episodes
            tag=f"{stage}-u{step:02}"
            weights(net,tag+".pt")
            torch.save(opt.state_dict(),DATA/(tag+"-opt.pt"))
            append(stage+"-updates.jsonl",dict(update=step,**measure))
            print(tag,measure["steps"],measure["episodic_grad"],measure["probability_delta"],flush=True)
            if step==2:
                assert any(x["device"]=="cuda:0" and min(x["episodic_grad"][0],x["shift_l2"][0],x["probability_delta"])>0
                           for x in entries(DATA/"PH03-updates.jsonl"))
            if step in (2,8,16,32):
                score=parallel_dev(pool,cases,tag)
                print(tag,"dev",score,flush=True)
                if score>best:
                    best=score
                    shutil.copyfile(DATA/(tag+".pt"),DATA/"frozen.pt")
                    save("PH-RL-selected.json",dict(tag=tag,score=score,update=step,sha256=sha(DATA/"frozen.pt")))
    if stage=="PH04":
        diagnose(load("frozen.pt"),"PH04-selected")
