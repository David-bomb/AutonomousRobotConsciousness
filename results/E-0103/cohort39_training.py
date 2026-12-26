"""Фиксированные поездки GRPO: размер исходной группы и число карт в шаге Adam."""
from functools import lru_cache
from pathlib import Path
import random

import numpy as np
import torch

from cohort39_data import OUT, SIZES
from early_family39 import LEADER
from frontier import probes
from frontier_data import FOLDER
import measure
from objectives import advantages
from own_grpo_transfer import transfer
from policy_impl import Navigator
from protocol import HERE, SEED, course, digest, read
from repeated_ride_training import PackedGrids
from replay_leader import replay

ARMS=[(200,g,mode) for g in (16,32) for mode in ("grouped","mixed")]+[(n,32,"mixed") for n in SIZES[:-1]]
STEPS=(20,100,400)
ONLINE=(1024,4096,16384,65536)


def register():
    spec=dict(code=digest(Path(__file__)),bank=digest(OUT/"data-registration.json"),weights=digest(LEADER/"weights.pt"),
              seed=SEED,device="cuda",arms=ARMS,steps=STEPS,online=ONLINE,lr=.000025,clip=[.8,1.2],temperature=.25,
              design="Fixed-collector clipped GRPO preparation, followed by new physical online GRPO. Nested banks "
                     "of 10,50,200 original train geometries, same seed and fresh Adam from authenticated 39. Blocks "
                     "contain 10 parents with 32 complete trajectories each. Normalize the actual terminal returns "
                     "within each original contiguous G=16 or G=32 collection group. In every 20 Adam steps each "
                     "of 320 trajectories occurs exactly once. Grouped steps use 16 paths from one original group. "
                     "Mixed steps use exactly 16 whole paths across ten parents; original advantages kept. Equal "
                     "1/16 weight per ride and 1/T per command, clip once per sign before summing identical state/"
                     "action contributions. No cross-map normalization. Same source data, same 320 path uses, same "
                     "Adam count at every full block; collecting a larger bank costs more and is charged separately. "
                     "Compare G at 200 parents and compare 10,50,200 in the G32 mixed arm. The first draw sweeps a "
                     "shuffled deck without replacement before reseeding epochs. Restore at complete blocks. "
                     "Nominate each arm by held native40, d32, d16, then lower step; add highest prep dev. Compare "
                     "their fresh online G4x16 to direct39 at 1024,4096,16384. Continue best held-nominated and "
                     "direct39 to 65536. Repeat best and direct on seed+1 up to peak budget if best exceeds both "
                     "39 and direct at equal budget. Only independently verified online 50 meets target.")
    course.register(OUT/"registration.json",spec)
    return spec


def block_plan(n,number):
    epoch,block=divmod(number,n//10)
    parents=list(range(n))
    random.Random(f"cohort39/{SEED}/{n}/{epoch}").shuffle(parents)
    return parents[10*block:10*block+10]


def order(number,mode):
    rng=random.Random(f"cohort39/order/{SEED}/{number}")
    halves=[(p,h) for p in range(10) for h in range(2)]
    rng.shuffle(halves)
    slots={}
    for p,h in halves:
        slots[p,h]=rng.sample(range(16*h,16*h+16),16)
    if mode=="grouped":
        return [[(p,i) for i in slots[p,h]] for p,h in halves]
    stream=[(p,slots[p,h][i]) for h in range(2) for i in range(16) for p in range(10)]
    return [stream[i:i+16] for i in range(0,len(stream),16)]


@lru_cache(maxsize=12)
def load(tid,expected):
    file=OUT/"packed"/(tid+".npz")
    assert digest(file)==expected
    with np.load(file,allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def block_data(shards,parents,g):
    source=[load(shards[p]["task"],shards[p]["sha"]) for p in parents]
    columns={k:np.concatenate([a[k] for a in source]) for k in ("geometry","local","logp","packed_grid")}
    columns["grids"]=PackedGrids(columns.pop("packed_grid"))
    paths={}
    offset=0
    for p,a in enumerate(source):
        bounds=np.r_[0,np.cumsum(a["length"])]
        for i in range(0,32,g):
            adv=advantages(a["reward"][i:i+g].tolist(),"grpo","",{})
            for j,value in enumerate(adv,i):
                sl=slice(bounds[j],bounds[j+1])
                ids=(a["state"][sl]+offset)*8+a["action"][sl]
                paths[p,j]=(ids,value/(16*len(ids)))
        offset+=len(a["logp"])
    return columns,paths


def collapse(paths,selected):
    keys=np.concatenate([paths[s][0] for s in selected])
    a=np.concatenate([np.full(len(paths[s][0]),paths[s][1]) for s in selected])
    unique,index=np.unique(keys,return_inverse=True)
    positive=np.bincount(index,weights=np.maximum(a,0.))
    negative=np.bincount(index,weights=np.minimum(a,0.))
    keep=(positive!=0)|(negative!=0)
    return unique[keep],positive[keep],negative[keep]


def clipped(ratio,positive,negative):
    bound=ratio.clamp(.8,1.2)
    return -(positive*torch.minimum(ratio,bound)+negative*torch.maximum(ratio,bound)).sum()


def optimize(net,adam,data,paths,selected):
    keys,pos,neg=collapse(paths,selected)
    adam.zero_grad(set_to_none=True)
    ids,action=divmod(keys,8)
    for i in range(0,len(ids),48):
        sl=slice(i,i+48)
        ix=ids[sl]
        x=[torch.as_tensor(data[k][ix],dtype=d,device="cuda")
           for k,d in (("grids",torch.uint8),("geometry",torch.long),("local",torch.float32))]
        act=torch.as_tensor(action[sl],device="cuda",dtype=torch.long)
        old=torch.as_tensor(data["logp"][ix,action[sl]],device="cuda")
        logp=(net(*x)/.25).log_softmax(1).gather(1,act[:,None])[:,0]
        ratio=(logp-old).exp()
        clipped(ratio,ratio.new_tensor(pos[sl]),ratio.new_tensor(neg[sl])).backward()
    if not len(keys):
        for param in net.parameters(): param.grad=torch.zeros_like(param)
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    adam.step()


def check():
    spec=register()
    rng=np.random.default_rng(SEED)
    paths={(p,i):(rng.integers(0,37,rng.integers(1,20)),rng.uniform(-1,1)) for p in range(10) for i in range(32)}
    x=torch.tensor(rng.normal(size=37),dtype=torch.float64,requires_grad=True)
    err=0.
    for mode in ("grouped","mixed"):
        seq=order(3,mode)
        assert sorted(s for unit in seq for s in unit)==sorted(paths)
        assert all(len(u)==16 and len({p for p,i in u})==(1 if mode=="grouped" else 10) for u in seq)
        for unit in seq:
            keys,pos,neg=collapse(paths,unit)
            one=clipped(x[keys].exp(),x.new_tensor(pos),x.new_tensor(neg))
            terms=[]
            for s in unit:
                idx,adv=paths[s]
                ratios=x[idx].exp()
                terms.append(-torch.minimum(ratios*adv,ratios.clamp(.8,1.2)*adv).sum())
            two=sum(terms)
            a,=torch.autograd.grad(one,x)
            b,=torch.autograd.grad(two,x)
            err=max(err,abs(float((one-two).detach())),float((a-b).abs().max()))
    assert err<1e-10
    for n in SIZES:
        assert sorted(p for j in range(n//10) for p in block_plan(n,j))==list(range(n))
    course.register(OUT/"check.json",dict(code=spec["code"],max_double_loss_and_gradient_error=err,
                    identical_path_multisets=True,maps_per_update=[1,10],rides_per_update=16,deck_coverage=SIZES))
    print("Cohort GRPO objective and deck checks",err,flush=True)


def train(arm,budget,shards,held):
    size,g,mode=arm
    tag=f"n{size}-g{g}-{mode}"
    branch=OUT/tag
    folder=branch/str(budget)
    cfg=dict(arm=tag,budget=budget,registration=digest(OUT/"registration.json"),data=digest(OUT/"data.json"))
    if (folder/"summary.json").exists():
        return measure.prepared(folder,cfg,replay,38,with_weights=False)
    folder.mkdir(parents=True,exist_ok=True)
    course.register(folder/"config.json",cfg)
    torch.manual_seed(SEED)
    net=Navigator().cuda()
    net.load_state_dict(torch.load(LEADER/"weights.pt",map_location="cuda",weights_only=True)["state"])
    adam=torch.optim.Adam(net.parameters(),lr=.000025)
    state=branch/"state.pt"
    step=0
    if state.exists():
        ck=torch.load(state,map_location="cpu",weights_only=False)
        assert ck["arm"]==tag and ck["registration"]==cfg["registration"] and ck["data"]==cfg["data"]
        net.load_state_dict(ck["net"])
        adam.load_state_dict(ck["adam"])
        step=ck["step"]
    assert step<=budget and step%20==budget%20==0
    while step<budget:
        index=step//20
        data,paths=block_data(shards,block_plan(size,index),g)
        for unit in order(index,mode):
            optimize(net,adam,data,paths,unit)
            step+=1
        temp=state.with_suffix(".tmp")
        torch.save(dict(arm=tag,step=step,registration=cfg["registration"],data=cfg["data"],
                        net=net.state_dict(),adam=adam.state_dict()),temp)
        temp.replace(state)
    net.eval()
    weights=folder/"weights.pt"
    if not weights.exists(): course.trainer.freeze(net,weights)
    fixed=torch.load(weights,map_location="cuda",weights_only=True)["state"]
    assert all(torch.equal(value,fixed[k]) for k,value in net.state_dict().items())
    with torch.inference_mode(): r=measure.measure(net,weights,folder)
    r.update(config=cfg,step=step,probe=probes(folder,weights,held),maps_seen=min(size,step//2),ride_uses=step*16)
    course.register(folder/"summary.json",r)
    measure.event(folder,"elite-donor-measured",dict(dev=r["dev"],stage=r["stage"],held_native=r["probe"]["native"]["wins"],updates=step))
    if r["dev"]>=38: replay(folder)
    return r


def main():
    spec=register()
    bank=read(OUT/"data.json")
    if not bank["eligible"]:
        course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),reason="Fewer than 20 mixed parents"))
        return
    assert read(OUT/"check.json")["code"]==spec["code"] and torch.cuda.is_available()
    torch.set_num_threads(1)
    held=read(FOLDER/"probe.json")
    points=[]
    for b in STEPS:
        for arm in ARMS:
            r=train(arm,b,bank["shards"],held)
            points.append(dict(tag=r["config"]["arm"],step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    choices={k:max((r for r in points if r["tag"]==k),key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"]))
             for k in sorted({r["tag"] for r in points})}
    choices["dev"]=max(points,key=lambda r:(r["dev"],r["stage"],-r["step"]))
    course.register(OUT/"nominations.json",dict(points=points,choices=choices))
    refs={"direct":("retention39-g1-direct",LEADER)}
    for r in choices.values():
        key=r["tag"]+"-"+str(r["step"])
        refs[key]=("cohort39-"+key,OUT/r["tag"]/str(r["step"]))
    results={}
    def run(k,b,seed=SEED):
        name,src=refs[k]
        v=transfer(name,src,[b],seed)[0]
        results[k,b,seed]=dict(name=k,seed=seed,folder=f"runs/grpo-g4-{name}-s{seed}-elite-transfer/{b}",**v)
        return (HERE/"verified-target.json").exists()
    for b in ONLINE[:-1]:
        for k in refs:
            if run(k,b): return
    rank=lambda r:(r["dev"],r["stage"],-r["budget"])
    eligible={r["tag"]+"-"+str(r["step"]) for k,r in choices.items() if k!="dev"}
    best=max((r for r in results.values() if r["name"] in eligible),key=rank)
    for k in ("direct",best["name"]):
        if run(k,ONLINE[-1]): return
    gain=[r for r in results.values() if r["name"]!="direct" and r["dev"]>max(39,results["direct",r["budget"],SEED]["dev"])]
    if gain:
        winner=max(gain,key=rank)
        for b in ONLINE:
            for k in ("direct",winner["name"]):
                if run(k,b,SEED+1): return
            if b==winner["budget"]: break
    course.register(OUT/"complete.json",dict(nominations=digest(OUT/"nominations.json"),outcomes=list(results.values())))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
