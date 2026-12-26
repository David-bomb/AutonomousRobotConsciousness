"""Фаза 84. Один и тот же Navigator. Обновление последней матрицы при неизменных признаках."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
import elite_budget_checkpoint as prep
from early_family39 import LEADER
from frontier_data import FOLDER
import iterated_native as base
from own_grpo_transfer import transfer
from policy_impl import MOVES
from protocol import HERE, SEED, course,digest,read
import service_diagonal_training as tapes
from service_leaf_training import inputs,policy
from transfer_nominees import transfer_nominees

OUT=HERE/"diagonal-projection"
ARMS=("all","four","threefold")
STEPS=(128,512,2048,8192)
ONLINE=(1024,4096,16384)
LR=.001
TARGET=HERE/"verified-target.json"


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(LEADER/"weights.pt"),
              bank=digest(tapes.OUT/"data.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","iterated_native.py","service_diagonal_training.py",
                   "service_leaf_training.py","transfer_nominees.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
              arms=ARMS,batch=96,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
              design="Same native tapes as phase 81. Encoder and 128 penultimate units fixed to 39. Return-weighted cross entropy over eight actions, all rows vs last four rows vs last four and triple weight on diagonal examples, normalized by mean emphasis. Same batches in order. Select each by held40/d32/d16/earlier plus unique best prep by dev/stage/earlier. Fresh pooled GRPO on full network. For a gain beyond 39 and all-row control repeat the pair on second seed to the best budget. Stop at confirmed online dev>=50.")
    course.register(OUT/"registration.json",spec)
    return spec


def objective(q,a,w,arm):
    factor=1+2*(a>=4).to(q.dtype) if arm=="threefold" else torch.ones_like(w)
    return (F.cross_entropy(q/.25,a,reduction="none")*w*factor).sum()/factor.sum()


def step_update(layer,adam,h,a,w,arm):
    q=layer(h)
    loss=objective(q,a,w,arm)
    adam.zero_grad(set_to_none=True)
    loss.backward()
    if arm!="all":
        for param in layer.parameters(): param.grad[:4].zero_()
    torch.nn.utils.clip_grad_norm_(layer.parameters(),1.,error_if_nonfinite=True)
    adam.step()
    return float(loss.detach())


@torch.no_grad()
def extract(net,obs):
    x=[]
    hook=net.head[2].register_forward_pre_hook(lambda module,args:x.append(args[0].detach()))
    try:
        q=net(*obs)
    finally:
        hook.remove()
    assert len(x)==1 and x[0].shape==(len(q),128)
    return x[0],q


def check():
    torch.set_num_threads(1)
    assert [a.name for a in MOVES]==["NORTH","EAST","SOUTH","WEST","NE","SE","SW","NW"]
    source=policy(LEADER/"weights.pt","cpu")
    data,opts,ids=tapes.load()
    raw,bounds=data["diagonal"]
    idx=np.random.default_rng(42).integers(bounds[-1],size=4096)
    hs,qs=zip(*(extract(source,inputs(raw,g,"cpu")) for g in np.split(idx,32)))
    h,q=torch.cat(hs),torch.cat(qs)
    a=torch.as_tensor(raw["action"][idx],dtype=torch.long)
    w=torch.as_tensor(raw["reward"][idx],dtype=torch.float32)
    assert len(ids)==655 and int(bounds[-1])==313272 and (w>0).all()
    gap=(q[:,:4].amax(1)-q[:,4:].amax(1))[a>=4].numpy()
    tests={}
    for arm in ARMS:
        layer=policy(LEADER/"weights.pt","cpu").head[2].requires_grad_(True)
        adam=torch.optim.Adam(layer.parameters(),lr=LR)
        assert torch.equal(layer(h[:128]),q[:128])
        z=q[:96].double().requires_grad_()
        loss=objective(z,a[:96],w[:96].double(),arm)
        grad,=torch.autograd.grad(loss,z)
        weight=torch.ones(96,dtype=z.dtype)
        if arm=="threefold": weight[a[:96]>=4]=3.
        analytic=4*((z/.25).softmax(1)-F.one_hot(a[:96],8))*(w[:96]*weight)[:,None]/weight.sum()
        assert torch.allclose(analytic,grad,rtol=1e-10,atol=1e-12)
        for i in range(0,384,96):
            step_update(layer,adam,h[i:i+96],a[i:i+96],w[i:i+96],arm)
        unchanged=torch.equal(layer(h[:128])[:,:4],q[:128,:4])
        assert unchanged==(arm!="all") and not torch.equal(layer(h[:128])[:,4:],q[:128,4:])
        tests[arm]=dict(cardinals_unchanged=unchanged,error=float((grad-analytic).abs().max().detach()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),tests=tests,
        probe=dict(seed=42,rows=len(idx),labels=int((a>=4).sum()),predicted=int((q.argmax(1)>=4).sum()),median_gap=float(np.median(gap)))))
    print(read(OUT/"check.json"),flush=True)


def features(raw,bounds):
    source=policy(LEADER/"weights.pt","cuda")
    n=int(bounds[-1])
    h=torch.empty((n,128),device="cuda")
    for start in range(0,n,96):
        ids=np.arange(start,min(start+96,n))
        x,q=extract(source,inputs(raw,ids,"cuda"))
        if start%9600==0 or start+96>=n:
            assert torch.equal(source.head[2](x),q)
        h[start:start+len(ids)]=x
    assert torch.isfinite(h).all()
    a=torch.as_tensor(raw["action"],dtype=torch.long,device="cuda")
    w=torch.as_tensor(raw["reward"],dtype=torch.float32,device="cuda")
    assert a.shape==w.shape==(n,) and (w>0).all() and (w<=1).all()
    return h,a,w


def prepare(arm,budget,cache,opts,bounds,held):
    branch=OUT/arm
    folder=branch/str(budget)
    cfg=dict(arm=arm,budget=budget,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return prep.measure.prepared(folder,cfg,prep.replay,25)
    folder.mkdir(parents=True,exist_ok=True)
    course.register(folder/"config.json",cfg)
    torch.manual_seed(SEED)
    net=policy(LEADER/"weights.pt","cuda")
    before={k:v.clone() for k,v in net.state_dict().items()}
    layer=net.head[2].requires_grad_(True)
    optim=torch.optim.Adam(layer.parameters(),lr=LR)
    rng=np.random.default_rng(SEED)
    step=0
    total=0.
    state=branch/"state.pt"
    if state.exists():
        p=torch.load(state,map_location="cpu",weights_only=False)
        assert p["arm"]==arm and p["registration"]==cfg["registration"]
        layer.load_state_dict(p["layer"])
        optim.load_state_dict(p["optim"])
        rng.bit_generator.state=p["rng"]
        step,total=p["step"],p["total"]
        assert step<=budget
    while step<budget:
        ids=torch.as_tensor(base.sample(rng,opts,bounds),device="cuda",dtype=torch.long)
        total+=step_update(layer,optim,*(v[ids] for v in cache),arm)
        step+=1
        if step%512==0 or step==budget:
            tmp=state.with_suffix(".tmp")
            torch.save(dict(arm=arm,registration=cfg["registration"],step=step,total=total,layer=layer.state_dict(),
                            optim=optim.state_dict(),rng=rng.bit_generator.state),tmp)
            tmp.replace(state)
    for k,v in net.state_dict().items():
        if not k.startswith("head.2."): assert torch.equal(before[k],v)
        elif arm!="all": assert torch.equal(before[k][:4],v[:4])
    path=folder/"weights.pt"
    if not path.exists(): course.trainer.freeze(net,path)
    fixed=torch.load(path,map_location="cuda",weights_only=True)["state"]
    assert all(torch.equal(value,fixed[k]) for k,value in net.state_dict().items())
    with torch.inference_mode():
        res=prep.measure.measure(net,path,folder)
    probe=prep.probes(folder,path,held)
    res.update(config=cfg,step=step,mean_loss=total/step,probe=probe)
    course.register(folder/"summary.json",res)
    prep.measure.event(folder,"elite-donor-measured",dict(dev=res["dev"],stage=res["stage"],held_native=probe["native"]["wins"],updates=step,weights=res["weights"]))
    if res["dev"]>=25:
        with torch.inference_mode():prep.replay(folder)
    return res


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"diagonal-matched/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    held=read(FOLDER/"probe.json")
    def parent(p):return OUT/p["arm"]/str(p["step"])
    data,opts,ids=tapes.load()
    raw,bounds=data["diagonal"]
    del data
    cache=features(raw,bounds)
    del raw
    results=[]
    for step in STEPS:
        for arm in ARMS:
            p=prepare(arm,step,cache,opts,bounds,held)
            results.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                         **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del cache
    nominees={"diagonal-head-"+a:max((p for p in results if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in ARMS}
    best=max(results,key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if best not in nominees.values(): nominees["diagonal-head-top"]=best
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))
    nominees=read(OUT/"nominations.json")["nominees"]
    outcomes=transfer_nominees(nominees,ONLINE,parent)
    if outcomes is None or TARGET.exists():return
    control={x["budget"]:x["dev"] for x in outcomes if x["origin"]=="diagonal-head-all"}
    candidates=[x for x in outcomes if x["dev"]>max(39,control[x["budget"]])]
    repeat={}
    if candidates:
        winner=max(candidates,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        for b in ONLINE:
            for tag in ("diagonal-head-all",winner["origin"]):
                repeat.setdefault(tag,[]).extend(transfer(tag,parent(nominees[tag]),[b],SEED+1))
                if TARGET.exists():return
            if b==winner["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=outcomes,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]: main()
    else: raise SystemExit("Use --check or no arguments")
