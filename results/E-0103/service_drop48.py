"""Вклад семи нейронов фазы 163. Пороги и подмножества по исходам train."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_wake48 as base
from service_wake48 import prepared,set_weights,measured,policy,SOURCE,BANK,ONLINE,ONLINE_COLS,FOLDER

OUT=HERE/"drop48"
PREVIOUS="detour48"
OLD=base.OUT
OFFSETS=(-.10,-.05,-.025,.025,.05,.10)
def subset(k,p):
    return [c for j,c in enumerate(p) if k>>j&1]

def choices():
    p=read(OLD/"screening.json")["picks"]["all7"]
    assert len(p)==len({x["unit"]for x in p})==7 and all(x["dirs"]==list(range(8))for x in p)
    return p

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_wake48.py","service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),previous=digest(OLD/"screening.json"),
        train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        choices=choices(),offsets=OFFSETS,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Direct and the seven shifts from phase 163. Remove one of seven units each time. Shift all seven thresholds by six fixed offsets without changing initial action logits. Rank all 128 subsets by training-only return at the first greedy deviation on the same 768 of 960 as in 163. Also evaluate best subsets at cardinalities 2, 3, 4 and 5. All 19 nominees then get matched GRPO on service columns. No dev examples or commands. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def scores(z,p):
    effects=torch.stack([base.forward_step(z,z["q"],[c])[0]-z["q"]for c in p])
    table=[]
    for start in range(0,128,16):
        mask=z["q"].new_tensor([[(k>>j)&1 for j in range(7)]for k in range(start,start+16)])
        q=z["q"][None]+(mask@effects.flatten(1)).reshape(16,-1,8)
        stats,_=measured(z,q)
        table+=[dict(mask=k,fit=line[:4],unused_wins=int(line[4]))for k,line in enumerate(stats.tolist(),start)]
    return table

def variants(p,table):
    arms={"direct":[],"all7":p}
    arms.update({f"omit{c['unit']}":subset(127^(1<<j),p)for j,c in enumerate(p)})
    for s in OFFSETS:
        tag=("plus" if s>0 else "minus")+str(round(abs(s)*1000))
        arms[tag]=[dict(c,shift=c["shift"]+s)for c in p]
    for size in (2,3,4,5):
        best=max((x for x in table if x["mask"].bit_count()==size), key=lambda x:x["fit"])
        arms["top"+str(size)]=subset(best["mask"],p)
    assert len(arms)==19
    return arms

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z=prepared("cpu")
    p=choices()
    table=scores(z,p)
    arms=variants(p,table)
    q=z["q"]
    assert torch.equal((q.argmax(1)),z["a"])
    tested={}
    for key in ("direct","all7","omit10","minus100","plus100","top4"):
        net=policy(SOURCE/"weights.pt","cpu")
        set_weights(net,arms[key])
        pred=net.head(z["x"])
        assert torch.equal(pred[z["at"]],q[z["at"]])
        if key=="all7":
            ref=policy(OLD/key/"0/weights.pt","cpu")
            assert all(torch.equal(value,ref.state_dict()[k]) for k,value in net.state_dict().items())
        s,_=measured(z,pred[None])
        if not key.startswith(("plus","minus")):
            mask=sum(1<<p.index(c)for c in arms[key])
            assert table[mask]["fit"]==s[0,:4].tolist()
        tested[key]=s[0].tolist()
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),verified=tested,
        subsets=len(table),nominees=len(arms),first_unchanged=True,fit=768,unused=192))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    z=prepared("cuda")
    p=choices()
    table=scores(z,p)
    course.register(file,dict(paths=table,picks=variants(p,table),registration=digest(OUT/"registration.json")))
    return read(file)

def main():
    with patch.object(base,"OUT",OUT),patch.object(base,"PREVIOUS",PREVIOUS),patch.object(base,"register",register),patch.object(base,"screening",screening):
        base.main()

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
