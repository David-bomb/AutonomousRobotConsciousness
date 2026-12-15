"""Сопоставить долю собственных успешных выходов из тупиков при едином источнике 39."""
from collections import Counter
from hashlib import blake2b
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

import elite_budget_checkpoint as prep
from early_family39 import LEADER
from frontier_data import FOLDER
import iterated_native as base
from own_grpo_transfer import transfer
from policy_impl import Navigator
from protocol import HERE, SEED, course,digest,read
from service_stuck_profile import OUT as PROFILE
from transfer_nominees import transfer_nominees

OUT=HERE/"leaf-departures"
AMOUNTS=(0,4,16)
STEPS=(32,128,512,2048)
ONLINE=(1024,4096,16384)
TARGET=HERE/"verified-target.json"


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(LEADER/"weights.pt"),
              bank=digest(base.OUT/"data.json"),diagnostic=digest(PROFILE/"result.json"),train=digest(FOLDER/"train.json"),
              held=digest(FOLDER/"probe.json"),code={f:digest(HERE/f) for f in ("elite_budget_checkpoint.py","iterated_native.py","transfer_nominees.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
              arms=AMOUNTS,batch=96,steps=STEPS,lr=.0001,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
              design="Same 655 native train successes. 80 frozen original probabilities at the sampled observations and 16 original hard positive commands. Replace last 0/4/16 hard examples by real recorded departures from cells with one open direction. No inference filter, no teacher beyond the native parent and successful train tapes. Single return-weighted cross entropy. Select each by held40/d32/d16/earlier and include the best prep by dev/stage/earlier if different. Fresh pooled GRPO. If an arm beats 39 and control, verify with second seed through peak budget. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)
    return spec


def examples(raw,bounds,ids):
    # Проверяем только команды из сохранённых поездок, вычисляем степень из входного окна.
    total=int(bounds[len(ids)*8])
    stats=Counter()
    values=[]
    for start in range(0,total,4096):
        idx=np.arange(start,min(start+4096,total))
        local=raw["local"][idx]
        tile=local[:,8:71].reshape(-1,9,7).argmax(-1)
        assert not (tile==0).any()
        open_=tile>1
        moves=open_[:,[1,5,7,3]]
        prev=local[:,71:80].argmax(1)
        a=raw["action"][idx]
        use=(moves.sum(1)==1)&(prev!=8)&(a<4)
        use&=moves[np.arange(len(idx)),a.clip(max=3)]
        values.extend(idx[use].tolist())
        stats["after_hit"]+=int((use&(local[:,80]>0)).sum())
        stats["at_service"]+=int((use&(tile[:,4]>=5)).sum())
    assert len(values)==8*read(PROFILE/"result.json")["positive"]["leaf_departures"]
    selected=np.asarray(values,dtype=np.int64)
    code=np.searchsorted(bounds[1:],selected,side="right")
    stats.update(rows=len(values),parents=len(set(code//8)),total=total)
    for k in range(8):
        assert (code%8==k).sum()==436
    a=raw["action"][selected]
    assert all(int((a==i).sum())==len(values)//4 for i in range(4))
    return selected,stats


def draw(rng,opts,bounds,examples,amount):
    u=base.sample(rng,opts,bounds)
    if amount:
        stamp=blake2b(u.astype("<i8").tobytes(),digest_size=16,person=b"E103-leaves").digest()
        aux=np.random.default_rng(int.from_bytes(stamp,"little"))
        u[-amount:]=aux.choice(examples,size=16)[-amount:]
    return u


def loss(q,teacher,actions,rewards):
    target=torch.cat((teacher,torch.nn.functional.one_hot(actions[80:],8).to(q.dtype)))
    return (-(q/.25).log_softmax(1).mul(target).sum(1)*rewards).mean()


def check():
    torch.set_num_threads(1)
    spec=register()
    raw,arms,bounds,_,ids=base.load()
    assert len(ids)==655 and digest(LEADER/"weights.pt")==read(PROFILE/"registration.json")["actor"]
    leaves,stats=examples(raw,bounds,ids)
    rngs=[np.random.default_rng(SEED) for a in AMOUNTS]
    for _ in range(500):
        normal,four,all_= [draw(rng,arms["expanded"],bounds,leaves,a) for rng,a in zip(rngs,AMOUNTS)]
        assert np.array_equal(normal[:92],four[:92]) and np.array_equal(four[:80],all_[:80])
        assert np.array_equal(four[-4:],all_[-4:]) and np.isin(all_[-16:],leaves).all()
    torch.manual_seed(SEED)
    q=torch.randn(96,8,dtype=torch.float64,requires_grad=True)
    t=torch.randn(80,8,dtype=q.dtype).softmax(1)
    a=torch.randint(8,(96,))
    w=.85+.15*torch.rand(96,dtype=q.dtype)
    actual=loss(q,t,a,w)
    g,=torch.autograd.grad(actual,q)
    target=torch.cat((t,torch.eye(8,dtype=q.dtype)[a[80:]]))
    expected=((q/.25).softmax(1)-target)*w[:,None]/24.
    assert torch.allclose(g,expected,rtol=1e-10,atol=1e-12)
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),stats=stats,
        matched_examples=48000,gradient_max_error=float((g-expected).abs().max().detach())))
    print("Verified",stats,flush=True)


def policy(path,device):
    net=Navigator()
    net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["state"])
    return net.to(device).eval().requires_grad_(False)


def inputs(raw,ids,device):
    return tuple(torch.as_tensor(raw[k][ids],device=device,dtype=t) for k,t in
                 (("grids",torch.uint8),("geometry",torch.long),("local",torch.float32)))


@torch.no_grad()
def departures(path,raw,leaves):
    model=policy(path,"cuda")
    s=Counter()
    for i in range(0,len(leaves),96):
        idx=leaves[i:i+96]
        grid,geo,loc=inputs(raw,idx,"cuda")
        a=model(grid,geo,loc).argmax(1).cpu().numpy()
        act=raw["action"][idx]
        hits=raw["local"][idx][:,80]>0
        s.update(n=len(idx),correct=int((a==act).sum()),after_bump=int(hits.sum()),correct_after_bump=int(((a==act)&hits).sum()))
    return dict(s)


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"service-diagonal/complete.json").exists() and torch.cuda.is_available()
    spec=register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    raw,arms,bounds,_,ids=base.load()
    leaves,stats=examples(raw,bounds,ids)
    assert stats==check["stats"]
    teacher=policy(LEADER/"weights.pt","cuda")
    baseline=departures(LEADER/"weights.pt",raw,leaves)
    held=read(FOLDER/"probe.json")
    results=[]
    data=dict(raw,action=np.arange(int(bounds[len(ids)*8]),dtype=np.int64))
    def objective(q,positions,w):
        ids=positions.detach().cpu().numpy()
        with torch.no_grad():
            t=(teacher(*inputs(raw,ids[:80],"cuda"))/.25).softmax(1)
            a=torch.as_tensor(raw["action"][ids],device=q.device,dtype=torch.long)
        return loss(q,t,a,w)
    def parent(p):
        return OUT/f"n{p['n']}"/"models/warm"/str(p["step"])
    for step in STEPS:
        for amount in AMOUNTS:
            dest=OUT/f"n{amount}"
            course.register(dest/"registration.json",dict(common=check["registration"],n=amount,check=digest(OUT/"check.json")))
            def sample(rng,opts,bounds):
                return draw(rng,opts,bounds,leaves,amount)
            with patch.object(prep,"OUT",dest),patch.object(prep,"PARENT",LEADER),patch.object(prep,"draw",sample),patch.object(prep,"objective",objective):
                p=prep.train("warm",step,data,arms["expanded"],bounds,held)
            q=dict(n=amount,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],
                   **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")})
            q["departures"]=departures(parent(q)/"weights.pt",raw,leaves)
            results.append(q)
            course.register(dest/f"departures-{step}.json",dict(source=baseline,point=q))
    del data,teacher,raw
    nominees={"leaves-"+str(a):max((p for p in results if p["n"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in AMOUNTS}
    best=max(results,key=lambda p:(p["dev"],p["stage"],-p["step"]))
    if best not in nominees.values(): nominees["leaves-prep-top"]=best
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))
    outcomes=transfer_nominees(nominees,ONLINE,parent)
    if outcomes is None or TARGET.exists(): return
    control={x["budget"]:x["dev"] for x in outcomes if x["origin"]=="leaves-0"}
    candidates=[x for x in outcomes if x["dev"]>max(39,control[x["budget"]])]
    repeat={}
    if candidates:
        winner=max(candidates,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        for b in ONLINE:
            for tag in ("leaves-0",winner["origin"]):
                repeat.setdefault(tag,[]).extend(transfer(tag,parent(nominees[tag]),[b],SEED+1))
                if TARGET.exists(): return
            if b==winner["budget"]: break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=outcomes,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]: main()
    else: raise SystemExit("Use --check or no arguments")
