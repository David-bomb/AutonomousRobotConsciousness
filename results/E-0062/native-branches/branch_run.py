"""Registered CT06–CT09. Causal first-command forks with a single native continuation."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
from collections import Counter,defaultdict
import copy
from functools import lru_cache
import math
from pathlib import Path
import shutil
import sys
import time
import traceback
HERE=Path(__file__).resolve().parent
P=HERE.parent
DIP=P.parents[1]
sys.path[:0]=[str(HERE),str(P),str(DIP/"results/E-0018"),str(DIP)]
import numpy as np
import torch
from policy_impl import Model,Policy
from branch_checks import check_support, choose_command
from run import (OUT,OLD,OLD_SPLIT,read,save,rows,append,sha,split,bank,source,Environment,Status,BlindView,MOVES,
                 outcome,pool,init,checkpoint)
import json

def model(n,device="cpu"):
    m=Model().to(device);m.load_state_dict(torch.load(OUT/n,map_location=device,weights_only=True));return m.eval()
@lru_cache(maxsize=3)
def cached(n):return model(n)
def before():
    net=Model();net.base.load_state_dict(torch.load(OUT/"before.pt",map_location="cpu",weights_only=True));return net.eval()
def manifest():
    assert sha(OLD/"split.json")==OLD_SPLIT
    omit=set(sum(json.loads((OLD/"split.json").read_bytes()).values(),[]))|set(split()["rl"])
    candidates=[n for n in bank("T01") if n not in omit]
    chosen=[candidates[i] for i in np.random.default_rng(62006).permutation(len(candidates))]
    groups=dict(fit=chosen[:480],diagnostic=chosen[480:640],rl=chosen[640:832])
    assert len(omit)==2800 and len(set(sum(groups.values(),[])))==832
    save("CT06-split.json",groups);save("CT06-split-sha.json",dict(split=sha(OUT/"CT06-split.json"),bank=sha(source("T01")),frozen_base=sha(OUT/"before.pt"),original=read("split-sha.json")))
def groups():
    assert sha(OUT/"CT06-split.json")==read("CT06-split-sha.json")["split"];return read("CT06-split.json")
def reward(r):
    return r["success"]+.04*((r["refuels"]>0)+(r["repairs"]>0))-.0005*min(r["steps"],400)
def fork_job(job):
    case=job;e=Environment(case[2]);net=cached("CT06-before.pt");p=Policy(net)
    @lru_cache(maxsize=256)
    def advice(v):return p.features(v,both=True)
    act=[];pending=[];used=set();different=equal=0
    while e.status is Status.RUNNING:
        v=BlindView.observe(e.view);base,op,co,ok=advice(v)
        diverse=op[0]!=co[0]
        if ok and v not in used and ((diverse and different<2) or (not diverse and op[0]!=base and equal<1)):
            different+=int(diverse);equal+=int(not diverse);used.add(v)
            pending.append((len(act),copy.deepcopy(e),base,op,co))
        act.append(base);e.step(MOVES[base])
    ref=outcome(case,e,act)
    logs=[];samples=[]
    for step,root,base,op,co in pending:
        by_command={}
        for initial in sorted({base,op[0],co[0]}):
            scene=copy.deepcopy(root);moves=[initial];scene.step(MOVES[initial])
            while scene.status is Status.RUNNING:
                a=advice(BlindView.observe(scene.view))[0];moves.append(a);scene.step(MOVES[a])
            suffix=dict(status=scene.status.name,success=int(scene.status is Status.SUCCESS),steps=scene.steps-step,
                        moves="".join(map(str,moves)),refuels=scene.refuels-root.refuels,repairs=scene.repairs-root.repairs)
            suffix["return"]=reward(suffix);by_command[initial]=suffix
        b=by_command[base]
        assert b["moves"]==ref["moves"][step:] and b["status"]==ref["status"] and b["refuels"]+root.refuels==ref["refuels"] and b["repairs"]+root.repairs==ref["repairs"]
        pub=BlindView.observe(root.view)
        observation=dict(memory=pub.memory,window=pub.window,position=pub.position,dx=pub.dx,dy=pub.dy,
                         fuel_distance=pub.fuel_distance,repair_distance=pub.repair_distance,
                         last_move=None if pub.last_move is None else pub.last_move.name,moved=pub.moved)
        logs.append(dict(name=ref["name"],family=ref["family"],step=step,base=base,open=op[0],contingent=co[0],
                         observation=observation,measurement_only=dict(fuel=root.fuel,health=root.health,phase=step%2),
                         prefix_refuels=root.refuels,prefix_repairs=root.repairs,branches=by_command))
        for mode,(a,x) in (("open",op),("contingent",co)):
            if a!=base:
                new=by_command[a]
                samples.append((x,new["return"]-b["return"],new["success"]-b["success"],step,mode))
    return ref,logs,samples

def summarize_forks(group):
    base_rows=rows(OUT/("CT06t-"+group+"-base.jsonl"))
    logs=rows(OUT/("CT06t-"+group+"-forks.jsonl"))
    modes=(("open","contingent"),("base","contingent"),("base","open"))
    data={}
    for sub in ("disagreement","all"):
        for b,a in modes:
            subset=[f for f in logs if sub=="all" or f["open"]!=f["contingent"]]
            maps=defaultdict(list);wins=[];loss=[];return_gain=return_loss=0
            for f in subset:
                # A JSON dict has stringified command IDs.
                l=f["branches"][str(f[b])];u=f["branches"][str(f[a])]
                delta=u["success"]-l["success"];dr=u["return"]-l["return"];maps[f["name"]].append((delta,dr))
                label=dict(name=f["name"],step=f["step"],control=f[b],advice=f[a],control_status=l["status"],advice_status=u["status"])
                if delta>0:wins.append(label)
                if delta<0:loss.append(label)
                return_gain+=dr>1e-8;return_loss+=dr< -1e-8
            mean=np.mean([np.mean(v,axis=0) for v in maps.values()],axis=0).tolist() if maps else [None,None]
            data[f"{sub}-{a}-{b}"]=dict(maps=len(maps),snapshots=len(subset),wins=wins,losses=loss,return_gains=return_gain,return_losses=return_loss,mean_finish=mean[0],mean_return=mean[1])
    distinct={(f["name"],f["step"]) for f in logs if len({s["success"] for s in f["branches"].values()})>1}
    changes=sum((f["open"]!=f["base"])+(f["contingent"]!=f["base"]) for f in logs)
    save("CT06t-"+group+"-summary.json",dict(maps=len(base_rows),maps_with_forks=len({f["name"] for f in logs}),snapshots=len(logs),distinct_flips=len(distinct),labels=changes,pairs=data))
def CT06t():
    manifest();torch.manual_seed(62007);checkpoint(before(),"CT06-before.pt")
    cases=bank("T01");names=groups()
    with pool() as ex:
        for group in ("diagnostic","fit"):
            for i in range(0,len(names[group]),20):
                take=names[group][i:i+20];features=[];info=[]
                for name,(ref,logs,samples) in zip(take,ex.imap(fork_job,[cases[n] for n in take]),strict=True):
                    assert name==ref["name"];append("CT06t-"+group+"-base.jsonl",ref)
                    for z in logs:append("CT06t-"+group+"-forks.jsonl",z)
                    for x,dr,df,step,mode in samples:features.append(x);info.append([dr,df]);append("CT06t-"+group+"-labels.jsonl",dict(name=name,step=step,mode=mode,dr=dr,df=df))
                f=OUT/f"CT06t-{group}-{i:04}.npz";np.savez_compressed(f,x=np.asarray(features,np.float32).reshape(-1,70),y=np.asarray(info,np.float32).reshape(-1,2))
                append("CT06t-shards.jsonl",dict(file=f.name,sha256=sha(f),group=group,names=take,labels=len(info)));print(group,i+len(take),len(info),flush=True)
            summarize_forks(group)
def ride(case,weight,mode,seed=None):
    net=cached(weight);policy=Policy(net,mode);scene=Environment(case[2])
    rng=np.random.default_rng(seed) if seed is not None else None
    @lru_cache(maxsize=256)
    def decide(v):
        b,(a,x),covered=policy.features(v)
        if b==a:return b,a,x,0.,covered
        with torch.no_grad():logit=net(torch.from_numpy(x)).item()
        probability=float(1/(1+np.exp(-logit/.65))) if rng is not None else float(choose_command(b,a,logit)==a)
        return b,a,x,probability,covered
    moves=[];history=[];eligible=changes=covered_n=0
    while scene.status is Status.RUNNING:
        b,a,x,pr,ok=decide(BlindView.observe(scene.view));covered_n+=ok
        action=b
        if b!=a:
            eligible+=1;choice=int(rng.random()<pr) if rng is not None else int(pr)
            action=a if choice else b;changes+=choice
            if rng is not None:history.append((x,choice))
        scene.step(MOVES[action]);moves.append(action)
    return dict(**outcome(case,scene,moves),covered=covered_n,eligible=eligible,advice_used=changes),history
def dev_job(job):return ride(*job)[0]
def dev(ex,tag,weight,mode):
    states=Counter();fam=Counter();total=cover=n=alternatives=changes=0
    assert not (OUT/(tag+"-dev.jsonl")).exists()
    for row in ex.imap(dev_job,[(v,weight,mode) for v in bank("dev").values()]):
        n+=1;states[row["status"]]+=1;fam[row["family"]]+=row["success"];total+=row["steps"];cover+=row["covered"];alternatives+=row["eligible"];changes+=row["advice_used"]
        append(tag+"-dev.jsonl",row)
    assert n==100
    save(tag+"-score.json",dict(success=states["SUCCESS"],maps=n,statuses=states,families=fam,steps=total,covered=cover,eligible=alternatives,advice_used=changes))
    print(tag,states,flush=True);return states["SUCCESS"]
def CT06s():
    gate=read("CT06-GATE.json")
    if not gate["admitted"]:
        raise ValueError("insufficient distinct physical fit decisions")
    for filename,digest in gate["inputs"].items():
        if sha(OUT/filename)!=digest:
            raise ValueError("the training panel changed since admission")
    torch.manual_seed(62007);rng=np.random.default_rng(62007)
    with pool() as ex:dev(ex,"CT06s-before","CT06-before.pt","contingent")
    base=rows(OUT/"CT00-open-dev.jsonl");new=rows(OUT/"CT06s-before-dev.jsonl")
    assert len(base)==len(new)==100 and all(all(x[k]==v[k] for k in ("name","moves","status","steps","refuels","repairs")) for x,v in zip(base,new))
    net=model("CT06-before.pt","cuda");opt=torch.optim.AdamW(net.head.parameters(),lr=.001,weight_decay=.0001)
    features=[];labels=[]
    for part in rows(OUT/"CT06t-shards.jsonl"):
        if part["group"]!="fit":continue
        f=OUT/part["file"];assert sha(f)==part["sha256"]
        with np.load(f) as z:features.append(z["x"]);labels.append(z["y"])
    x=torch.from_numpy(np.concatenate(features));y=torch.from_numpy(np.concatenate(labels))
    for ep in range(1,17):
        total=0.
        for j,ids in enumerate(np.array_split(rng.permutation(len(x)),np.arange(128,len(x),128))):
            out=net.benefit(x[ids].cuda());target=y[ids].cuda()
            loss=(torch.nn.functional.smooth_l1_loss(out,target[:,0],beta=.15,reduction="none")*(1+3*(target[:,1]!=0))).mean()
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.)
            old=net.head[-1].weight.detach().clone() if ep==1 and j==0 else None;opt.step()
            if old is not None:save("CT06s-pilot.json",dict(device=str(out.device),grad=float(norm),delta=(old-net.head[-1].weight).norm().item()))
            total+=len(ids)*loss.item()
        append("CT06s-learning.jsonl",dict(epoch=ep,n=len(x),loss=total/len(x)));checkpoint(net,"CT06s-latest.pt")
    best=-1
    with pool() as ex:
        for margin in (.30,.10):
            tag=f"CT06s-m{int(100*margin):02}";net.margin.fill_(margin);checkpoint(net,tag+".pt")
            sc=dev(ex,tag,tag+".pt","contingent")
            if sc>best:
                best=sc;shutil.copyfile(OUT/(tag+".pt"),OUT/"branch-supervised.pt")
                save("CT06s-selected.json",dict(tag=tag,score=sc,margin=margin,sha256=sha(OUT/"branch-supervised.pt")))

def paired(job):
    case,weight,seed=job;base=ride(case,"branch-supervised.pt","contingent")[0];row,h=ride(case,weight,"contingent",seed)
    return dict(**row,control=base,seed=seed,advantage=reward(row)-reward(base),sampled_return=reward(row),baseline_return=reward(base)),h
def update(net,opt,episodes,pilot):
    samples=[];adv=[]
    for r,h in episodes:
        samples.extend(h);adv.extend([r["advantage"]/math.sqrt(r["steps"])/len(episodes)]*len(h))
    if not samples:return dict(n=0,device="cuda:0",zero=0.,grad=0.,shift=0.,prob_delta=0.)
    x,choices=map(np.asarray,zip(*samples));adv=np.asarray(adv,np.float32)
    def logit(i):return net(torch.as_tensor(x[i],device="cuda"))/.65
    probe=np.linspace(0,len(x)-1,min(256,len(x)),dtype=int)
    with torch.no_grad():oldprob=logit(probe).sigmoid();old=torch.cat([p.detach().flatten() for p in net.head.parameters()]).clone()
    def back(scale):
        opt.zero_grad(set_to_none=True)
        for i in range(0,len(x),256):
            sl=slice(i,i+256)
            lp=-torch.nn.functional.binary_cross_entropy_with_logits(logit(sl),torch.as_tensor(choices[sl],dtype=torch.float32,device="cuda"),reduction="none")
            (-(lp*torch.as_tensor(adv[sl],device="cuda")*scale).sum()).backward()
        return math.sqrt(sum(p.grad.detach().square().sum().item() for p in net.head.parameters()))
    zero=back(0.) if pilot else None;grad=back(1.)
    torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.);opt.step()
    with torch.no_grad():pr=logit(probe).sigmoid();new=torch.cat([p.detach().flatten() for p in net.head.parameters()])
    return dict(n=len(samples),device=str(new.device),zero=zero,grad=grad,shift=(new-old).norm().item(),
                prob_delta=(pr-oldprob).abs().max().item(),changed=((pr>.5)!=(oldprob>.5)).sum().item(),
                nonzero=sum(bool(h) and r["advantage"]!=0 for r,h in episodes),peak=torch.cuda.max_memory_reserved())
def reinforce(stage):
    start,stop=(1,2) if stage=="CT07p" else (3,12)
    names=groups()["rl"];cases=bank("T01");torch.manual_seed(62008)
    weight="branch-supervised.pt" if start==1 else "CT07p-u02.pt"
    net=model(weight,"cuda");opt=torch.optim.AdamW(net.head.parameters(),lr=.00025,weight_decay=.0001)
    if start==3:opt.load_state_dict(torch.load(OUT/"CT07p-u02-opt.pt",map_location="cuda",weights_only=True))
    best=-1 if start==1 else read("CT07-selected.json")["score"]
    with pool() as ex:
        for i in range(start,stop+1):
            jobs=[(cases[n],weight,int(np.random.SeedSequence([62008,i,j]).generate_state(1)[0])) for j,n in enumerate(names[(i-1)*16:i*16])]
            episodes=[]
            for row,hist in ex.imap(paired,jobs):
                append(stage+"-train.jsonl",dict(batch=i,**row));episodes.append((row,hist))
            stat=update(net,opt,episodes,i<=2);tag=f"{stage}-u{i:02}";weight=tag+".pt"
            checkpoint(net,weight);torch.save(opt.state_dict(),OUT/(tag+"-opt.pt"))
            append(stage+"-updates.jsonl",dict(batch=i,**stat));print(tag,stat["grad"],stat["prob_delta"],flush=True)
            if i==2:
                stats=rows(OUT/"CT07p-updates.jsonl")
                assert all(z["zero"]==0 for z in stats) and any(min(z[k] for k in ("grad","prob_delta","shift"))>0 for z in stats)
            if i in (2,6,12):
                sc=dev(ex,tag,weight,"contingent")
                if sc>best:
                    best=sc;shutil.copyfile(OUT/weight,OUT/"branch-frozen.pt")
                    save("CT07-selected.json",dict(tag=tag,score=sc,batch=i,sha256=sha(OUT/"branch-frozen.pt")))
    if stop==12:
        from branch_report import handoff
        handoff()
def CT07p():reinforce("CT07p")
def CT07():reinforce("CT07")
def CT08():
    with pool() as ex:dev(ex,"CT08-open","branch-frozen.pt","open")
    from branch_report import summarize
    summarize()
def launch(stage):
    init();assert (P/"evaluation/native-branches-review.md").is_file()
    phases=("CT06t","CT06s","CT07p","CT07","CT08");i=phases.index(stage)
    if i:assert (OUT/(phases[i-1]+"-complete.json")).is_file()
    else:assert (OUT/"CT04-complete.json").is_file()
    if stage in ("CT06s","CT07p","CT07"):torch.cuda.set_per_process_memory_fraction(.06)
    assert not (OUT/(stage+"-started.json")).is_file()
    save(stage+"-started.json",dict(time=time.time()))
    try:globals()[stage]()
    except Exception:save(stage+"-failed.json",dict(time=time.time(),traceback=traceback.format_exc()));raise
    save(stage+"-complete.json",dict(time=time.time()))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage");stage=parser.parse_args().stage
    if stage=="CT06-GATE":
        if not (OUT/"CT06t-complete.json").is_file() or (OUT/"CT06-GATE.json").exists():
            raise ValueError("expected completed CT06t and a fresh gate")
        base_file="CT06t-fit-base.jsonl"
        forks_file="CT06t-fit-forks.jsonl"
        episodes=rows(OUT/base_file)
        if [row["name"] for row in episodes]!=groups()["fit"] or len(episodes)!=480:
            raise ValueError("fit panel does not match the fixed split")
        gate=check_support(episodes,rows(OUT/forks_file))
        gate["inputs"]={f:sha(OUT/f) for f in (base_file,forks_file,"CT06-split.json")}
        save("CT06-GATE.json",gate)
    else:
        launch(stage)
