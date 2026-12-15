"""Использовать неактивные на обучающих траекториях нейроны без расширения Navigator."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

from service_head_bank import OUT as BANK,HEAD,LEADER
from service_leaf_training import policy,TARGET
from service_window_returns import target,objective
from service_window_training import ONLINE,state
from frontier import probes
from frontier_data import FOLDER
from protocol import HERE, SEED,course,digest,read
import measure
from own_grpo_transfer import transfer
from replay_leader import replay

OUT=HERE/"head44-training"
UNITS=[i for i,n in enumerate(read(HEAD/"result.json")["stats"]["all"]["hits"]) if n==0]
ARMS={"soft16":(16,False),"hard16":(16,True),"hard48":(48,True)}
STEPS=(128,512,2048,8192)
LR=.001
BETA=8

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(LEADER/"weights.pt"),units=UNITS,
        source=digest(BANK/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("service_head_bank.py","service_head44.py","service_window_returns.py",
             "service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        arms=ARMS,beta=BETA,batch=96,steps=STEPS,lr=LR,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Only 16 hidden units never activated in 42232 training views. Reinitialize incoming weights with N(0,.1), center on training inputs and set outgoing weights to zero. Check all train logits before learning. Single CE: preserve original soft distribution on a uniform sample of old training wins, replace last 16 or 48 by original-loss states with a successful one-action continuation. Soft tilted targets or highest previous logit among rewarded actions. CUDA head training on cached unchanged inputs. Select per arm by native40/d32/d16/earlier plus the unique best dev/stage/earlier if different. Fresh restricted GRPO vs same random initialization without preparation. Also compare to unaltered 44. If online >44 repeat winner and random control on next seed through peak threshold. Stop on verified online dev>=50. Standard Navigator throughout inference.")
    course.register(OUT/"registration.json",spec)

def load():
    src=read(BANK/"result.json")
    assert digest(BANK/"data.npz")==src["data"] and digest(BANK/"registration.json")==src["registration"]
    assert read(BANK/"registration.json")["actor"]==digest(LEADER/"weights.pt")
    with np.load(BANK/"data.npz",allow_pickle=False) as z:
        return {k:torch.from_numpy(z[k]) for k in z}

def limited(net):
    net.requires_grad_(False)
    for k,p in net.named_parameters():
        if k not in ("head.0.weight","head.0.bias","head.2.weight"):continue
        axis=int(k=="head.2.weight")
        def restrict(g,axis=axis):
            x=torch.zeros_like(g)
            if axis:x[:,UNITS]=g[:,UNITS]
            else:x[UNITS]=g[UNITS]
            return x
        p.requires_grad_(True).register_hook(restrict)
    return net

def diff(a,b):
    count=0
    for name,value in a.items():
        w=b[name]
        changed=value!=w
        count+=int(changed.sum())
        if name in ("head.0.weight","head.0.bias"):changed[UNITS]=False
        if name=="head.2.weight":changed[:,UNITS]=False
        assert not changed.any() and torch.isfinite(w).all()
    assert count<=len(UNITS)*636
    return count

def fresh(x):
    net=policy(LEADER/"weights.pt","cpu")
    gen=torch.Generator().manual_seed(SEED)
    incoming=torch.randn(len(UNITS),627,generator=gen)*.1
    with torch.no_grad():
        net.head[0].weight[UNITS]=incoming
        net.head[0].bias[UNITS]=-(incoming@x.mean(0))
        net.head[2].weight[:,UNITS]=0
    return limited(net)

def draws(z):
    return [torch.where(z["won"]>0)[0].numpy(),torch.where(z["rescue"])[0].numpy()]

def draw(rng,opts,arm):
    n=ARMS[arm][0]
    idx=rng.choice(opts[0],96)
    idx[-n:]=rng.choice(opts[1],48)[-n:]
    return idx

def targets(z):
    q=z["q"]
    r=z["rewards"]
    selected=z["rescue"]
    orig=target(q,r,0)
    soft=orig.clone()
    soft[selected]=target(q[selected],r[selected],BETA)
    hard=orig.clone()
    best=q[selected].masked_fill(r[selected]==0,-torch.inf).argmax(1)
    hard[selected]=torch.nn.functional.one_hot(best,8).float()
    return soft,hard

def check():
    torch.set_num_threads(1)
    z=load()
    x=z["head"]
    assert len(UNITS)==16
    base=policy(LEADER/"weights.pt","cpu")
    with torch.no_grad():
        assert not base.head[:2](x)[:,UNITS].any()
        net=fresh(x)
        assert torch.equal(net.head(x),base.head(x))
        assert torch.equal(net.head(x).argmax(1),z["action"])
    opts=draws(z)
    t=targets(z)
    rngs={a:np.random.default_rng(SEED) for a in ARMS}
    for _ in range(100):
        a,b,c=[draw(rngs[k],opts,k) for k in ARMS]
        assert np.array_equal(a,b) and np.array_equal(a[:48],c[:48]) and np.array_equal(a[-16:],c[-16:])
        assert np.isin(a[:80],opts[0]).all() and np.isin(c[-48:],opts[1]).all()
    changes={}
    for arm,(_,hard) in ARMS.items():
        idx=draw(rngs[arm],opts,arm)
        orig=t[int(hard)]
        assert torch.allclose(orig.sum(1),torch.ones(len(x)))
        net=fresh(x)
        sd={k:v.clone() for k,v in net.state_dict().items()}
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        for _ in range(2):
            adam.zero_grad(set_to_none=True)
            objective(net.head(x[idx]),orig[idx]).backward()
            adam.step()
        changes[arm]=diff(sd,net.state_dict())
        assert changes[arm]>0
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),n=len(x),units=UNITS,equal=True,
        changed=changes,positive=len(opts[0]),rescue=len(opts[1]),gradient=digest(HERE/"window-returns/check.json")))
    print(read(OUT/"check.json"),flush=True)

def evaluate(net,folder,cfg):
    weights=folder/"weights.pt"
    net.eval()
    if not weights.exists():course.trainer.freeze(net,weights)
    assert all(torch.equal(v.cpu(),net.state_dict()[k].cpu()) for k,v in state(folder).items())
    if not (folder/"summary.json").exists():
        with torch.inference_mode():s=measure.measure(net,weights,folder)
        s.update(config=cfg,step=cfg["budget"],probe=probes(folder,weights,read(FOLDER/"probe.json")))
        course.register(folder/"summary.json",s)
        measure.event(folder,"elite-donor-measured" if cfg["budget"] else "weight-head-measured",
            dict(dev=s["dev"],stage=s["stage"],held_native=s["probe"]["native"]["wins"],updates=s["step"],weights=s["weights"]))
    s=read(folder/"summary.json")
    assert s["weights"]==digest(weights)
    if s["dev"]>=44:
        with torch.inference_mode():replay(folder)
    return s

def train(arm,step,z,x,opts,t):
    folder=OUT/arm/str(step)
    cfg=dict(arm=arm,budget=step,registration=digest(OUT/"registration.json"))
    course.register(folder/"config.json",cfg)
    if (folder/"summary.json").exists():return read(folder/"summary.json")
    net=fresh(z["head"]).cuda()
    if step:
        adam=torch.optim.Adam(net.parameters(),lr=LR)
        rng=np.random.default_rng(SEED)
        ck=folder.parent/"state.pt"
        n=0
        total=0.
        if ck.exists():
            p=torch.load(ck,map_location="cpu",weights_only=False)
            assert p["registration"]==cfg["registration"] and arm==p["arm"]
            net.load_state_dict(p["net"])
            adam.load_state_dict(p["adam"])
            rng.bit_generator.state=p["rng"]
            n=p["n"]
            total=p["total"]
        assert n<=step
        labels=t[int(ARMS[arm][1])]
        while n<step:
            idx=torch.as_tensor(draw(rng,opts,arm),device="cuda")
            adam.zero_grad(set_to_none=True)
            loss=objective(net.head(x[idx]),labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            adam.step()
            n+=1
            total+=float(loss.detach())
            if n%512==0 or n==step:
                tmp=ck.with_suffix(".tmp")
                torch.save(dict(net=net.state_dict(),adam=adam.state_dict(),rng=rng.bit_generator.state,n=n,total=total,
                           arm=arm,registration=cfg["registration"]),tmp)
                tmp.replace(ck)
        with torch.no_grad():
            pred=net.head(x).argmax(1).cpu()
            keep=(z["won"]>0)
            corrected=(z["rewards"][torch.arange(len(x)),pred]>0)&z["rescue"]
            course.register(folder/"fit.json",dict(loss=total/step,active=int((net.head[:2](x)[:,UNITS].amax(0)>0).sum()),
                corrected=int(corrected.sum()),switched_on_wins=int((keep&(pred!=z["action"])).sum())))
    return evaluate(net,folder,cfg)

def nominate():
    z=load()
    x=z["head"].cuda()
    t=[v.cuda() for v in targets(z)]
    opts=draws(z)
    results=[]
    for arm,step in [("direct",0)]+[(k,b) for b in STEPS for k in ARMS]:
        s=train(arm,step,z,x,opts,t)
        folder=OUT/arm/str(step)
        changes=diff(state(LEADER),state(folder))
        assert changes>0
        results.append(dict(arm=arm,step=step,weights=s["weights"],dev=s["dev"],stage=s["stage"],changed=changes,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    picks=[results[0]]
    for arm in ARMS:picks.append(max((p for p in results if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])))
    top=max(results[1:],key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if top not in picks:picks.append(top)
    nominees={f'head44-{p["arm"]}-{p["step"]}':p for p in picks}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def online(tag,p,b,seed):
    donor=OUT/p["arm"]/str(p["step"])
    assert digest(donor/"weights.pt")==p["weights"]
    old=measure.initialize
    def initialize(origin,selected):
        learner=old(origin,selected)
        assert not learner.optim.state and all(g["weight_decay"]==0 for g in learner.optim.param_groups)
        limited(learner.net)
        return learner
    with patch.object(measure,"initialize",initialize):
        x,=transfer(tag,donor,[b],seed)
    path=HERE/"runs"/f"grpo-g4-{tag}-s{seed}-elite-transfer"/str(b)
    change=diff(state(donor),state(path))
    report=dict(origin=tag,step=p["step"],seed=seed,changed=change,**x)
    course.register(OUT/"online"/f"{tag}-{seed}-{b}.json",report)
    return report

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"start44-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    if not (OUT/"nominations.json").exists():nominate()
    nominees=read(OUT/"nominations.json")["nominees"]
    results=[]
    repeat=[]
    for b in ONLINE:
        for tag,p in nominees.items():
            results.append(online(tag,p,b,SEED))
            if TARGET.exists():return
    best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>44:
        for b in ONLINE:
            for tag in dict.fromkeys(("head44-direct-0",best["origin"])):
                repeat.append(online(tag,nominees[tag],b,SEED+1))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
