"""Учить разность оценок двух реально опробованных ходов на общем префиксе."""
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

from archive_achieved_peak import PARENT
from consensus_student import Joined
import elite_initializer as original
from frontier_data import FOLDER
from own_grpo_transfer import transfer
import paired_policy_student as ordinary
from policy_impl import Navigator, SIDE, batch, encode
from protocol import HERE, SEED, course, digest, read
from shared_prefix_signal import OUT

ARMS=("retain","preference")
STEPS=(128,512,2048)
ONLINE=(4096,16384,65536,131072)


def register():
    assert read(OUT/"result.json")["eligible"]
    spec=dict(driver=digest(Path(__file__)),trial=digest(OUT/"registration.json"),cases=digest(OUT/"result.json"),
              donor=digest(PARENT/"weights.pt"),anchors=digest(ordinary.OUT/"data.json"),seed=SEED,device="cuda",
              prep=STEPS,online=ONLINE,T=.25,lr=.0001,batch=96,preparer=digest(HERE/"elite_initializer.py"),
              transfer=digest(HERE/"own_grpo_transfer.py"),
              design="Same physical and soft-label samples in both arms: 48 actual successful native actions, 24 ordinary frozen online34 greedy-occupancy states, and 24 first-divergence pairs from the cross-checked native archive. Draw family, parent, recorded group uniformly. On each pair use binary cross-entropy on the student's preferred-minus-alternative logit difference at T=.25 minus the frozen donor's logit difference. Target .5 in control; .5+.5*(fit-half mean native return difference) in treatment. No use of check-half outcomes to choose cases or set training weights. Ordinary samples use matched return-weighted categorical cross-entropy. Average all 96 terms into one loss. Rank frozen students by held native40, d32, d16, lower budget, then transfer both to ordinary online-GRPO with one greedy Navigator on true dev.")
    course.register(OUT/"training-registration.json",spec)
    return spec


def load():
    data,goals,prior_options,_=ordinary.load()
    targets=goals["prior"]
    nf,nb,native_width,strata=prior_options
    width=len(data["action"])
    rows={r["task_id"]:r for r in read(FOLDER/"train.json")["native"]}
    cases=read(OUT/"result.json")["cases"]
    vecs=[]
    by=defaultdict(lambda:defaultdict(list))
    for i,c in enumerate(cases):
        tid=c["task"]
        row=rows[tid]
        env=course.CourseRide(row)
        for a in c["prefix"]: assert not env.step(int(a))[1]
        vecs.append(encode(env.view()))
        by[row["family"]][tid].append(i)
    grid,geo,local=batch(vecs,"cpu")
    actor=Navigator().eval()
    actor.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cpu",weights_only=True)["state"])
    with torch.inference_mode():
        scores=torch.cat([actor(grid[i:i+32],geo[i:i+32],local[i:i+32])/.25 for i in range(0,len(vecs),32)])
    for k,v in (("grids",grid),("geometry",geo),("local",local)):
        data[k]=Joined(data[k],v.numpy(),width)
    offset=len(targets)
    data["action"]=np.r_[data["action"],offset+np.arange(len(cases),dtype=np.int32)]
    data["reward"]=np.r_[data["reward"],np.ones(len(cases),np.float32)]
    indices=torch.arange(len(cases))
    left=torch.tensor([c["best"] for c in cases])
    right=torch.tensor([c["worst"] for c in cases])
    gap=scores[indices,left]-scores[indices,right]
    deltas=torch.tensor([c["fit_delta"] for c in cases],dtype=torch.float32)
    assert (left!=right).all() and (deltas>=.2-1e-6).all() and (deltas<=1).all()
    buckets=[[values[t] for t in sorted(values)] for _,values in sorted(by.items())]
    return data,(targets,left,right,gap,deltas),(nf,nb,native_width,width,strata["anchor"],buckets),cases


def draw(rng,options,unused):
    nf,nb,native_width,width,anchors,pairs=options
    ids=ordinary.base_draw(rng,nf,nb)
    i=48
    for offset,buckets in ((native_width,anchors),(width,pairs)):
        for j in rng.integers(len(buckets),size=24):
            parents=buckets[j]
            cases=parents[rng.integers(len(parents))]
            ids[i]=offset+cases[rng.integers(len(cases))]
            i+=1
    return ids


def objective(logits,ids,weight,table,treatment):
    targets,left,right,gaps,deltas=table
    ordinary_mask=ids<len(targets)
    pair_mask=~ordinary_mask
    logp=(logits[ordinary_mask]/.25).log_softmax(1)
    base=(-(targets[ids[ordinary_mask]]*logp).sum(1)*weight[ordinary_mask]).sum()
    p=ids[pair_mask]-len(targets)
    z=logits[pair_mask]/.25
    i=torch.arange(len(p),device=z.device)
    gap=z[i,left[p]]-z[i,right[p]]-gaps[p]
    target=.5+(.5 if treatment else 0.)*deltas[p]
    rank=F.binary_cross_entropy_with_logits(gap,target,weight=weight[pair_mask],reduction="sum")
    return (base+rank)/len(ids)


def check():
    torch.set_num_threads(1)
    spec=register()
    data,table,opts,cases=load()
    rng=np.random.default_rng(SEED)
    for _ in range(250):
        ids=draw(rng,opts,None)
        assert np.all(ids[:48]<opts[2]) and np.all((ids[48:72]>=opts[2])&(ids[48:72]<opts[3]))
        assert np.all(ids[72:]>=opts[3])
        assert np.all(data["action"][ids[:72]]<len(table[0])) and np.all(data["action"][ids[72:]]>=len(table[0]))
    targets,left,right,gaps,deltas=[t.double() if t.is_floating_point() else t for t in table]
    n=len(cases)
    idx=torch.arange(n)
    base=torch.zeros((n,8),dtype=torch.float64)
    base[idx,left]=gaps*.25
    tag=idx+len(targets)
    w=torch.ones(n,dtype=torch.float64)
    for mode in (False,True):
        z=base.detach().requires_grad_()
        loss=objective(z,tag,w,(targets,left,right,gaps,deltas),mode)
        grad,=torch.autograd.grad(loss,z)
        expected=torch.zeros_like(z)
        if mode:
            expected[idx,left]=-2*deltas/n
            expected[idx,right]=2*deltas/n
        assert (expected-grad).abs().max()<1e-12
    course.register(OUT/"training-check.json",dict(driver=spec["driver"],cases=n,paired_batches=250,gradient_tolerance=1e-12,
                    confirmed_groups=sum(c["test_delta"]>1e-8 for c in cases),positive_training_labels=len(cases)))
    print("Physical prefix inputs and relative-preference gradients",n,flush=True)


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    assert torch.cuda.is_available()
    spec=register()
    assert read(OUT/"training-check.json")["driver"]==spec["driver"]
    torch.set_num_threads(1)
    data,raw,opts,_=load()
    table=tuple(t.cuda() for t in raw)
    held=read(FOLDER/"probe.json")
    points=[]
    for b in STEPS:
        for a in ARMS:
            root=OUT/a
            course.register(root/"registration.json",dict(common=digest(OUT/"training-registration.json"),arm=a))
            def loss(logits,ids,weights): return objective(logits,ids,weights,table,a=="preference")
            with patch.object(original,"OUT",root),patch.object(original,"PARENT",PARENT),patch.object(original,"draw",draw),patch.object(original,"objective",loss):
                r=original.train("warm",b,data,opts,None,held)
            points.append(dict(arm=a,step=b,dev=r["dev"],stage=r["stage"],weights=r["weights"],
                               **{k:r["probe"][k]["wins"] for k in ("native","d32","d16")}))
    del data,raw,table
    nominees={a:max((r for r in points if r["arm"]==a),key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    results={}
    for a,r in nominees.items():
        results[a]=transfer("prefix-rank-"+a,OUT/a/"models/warm"/str(r["step"]),ONLINE)
        if (HERE/"verified-target.json").exists(): return
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"training-registration.json"),outcomes=results))


if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--check"]: check()
    else: main()
