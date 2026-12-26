"""Влияют ли примеры с ударом о стену на перенос одной обученной поправки."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
from service_radial47 import policy,state,ONLINE
from service_wake48 import measured,set_weights
import service_oneunit48 as solo
from service_oneunit48 import UNIT,ONLINE_COLS,SOURCE,FOLDER,SHIFTS,STRENGTH,RIDGES
from service_fullfail48 import verified,allowed_from_view,OUT as DATA
from service_merge48 import greedy
from service_post48 import mask

OUT=HERE/"movement48"
PREVIOUS="wakefirst48"
BASE=HERE/"drop48"
PARENTS={"base":[],**{k:read(BASE/"screening.json")["picks"][k]for k in ("minus100","minus50")}}
SOURCES={k:(SOURCE if k=="base"else BASE/k/"0")for k in PARENTS}
TYPES=("near","all","move","equal")
SIGNS={"raise":1,"lower":-1}
prepare_previous=solo.prepare
install_previous=solo.install

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),
        code={f:digest(HERE/f)for f in ("service_fullfail48.py","service_post48.py","service_merge48.py","service_postcredit48_v2.py",
            "service_wake48.py","service_drop48.py","service_oneunit48.py","service_lesson48.py","service_head_training.py","service_window_training.py",
            "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        data=digest(DATA/"result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        prior=digest(BASE/"screening.json"),sources={k:digest(v/"weights.pt")for k,v in SOURCES.items()},
        groups=TYPES,unit=UNIT,signs=SIGNS,inputs=solo.INPUTS["local"],shifts=SHIFTS,strength=STRENGTH,ridges=RIDGES,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="One-unit calibrated ridge from phase 166. Same negative pairs on wins with gap <=.50. Positive substitutions on later train failures: gap <=.50, all, moving only or a count-matched random sample within each site ignoring movement. Fit 768 parents of phase 144. Rank independently by measured first deviation return on the same exhaustive failure table. Display 192 others only. Keep the top direction for each sign, fold in 144 or in either 170 preparation unchanged. Compare direct and disabled for each. No collision filter during rollout or inference. Actual GRPO on service columns. Second seed if above 48. Stop at verified 50.")
    course.register(OUT/"registration.json",spec)

def prepare(device):
    data=prepare_previous(device)
    z,(a,b,r)=verified()
    assert torch.equal(a,data["a"].cpu())and torch.equal(z["index"],data["idx"].cpu())
    known=torch.from_numpy(mask({k:v.numpy()for k,v in z.items()}))
    later=z["step"][:,None]>0
    failed=z["won"][:,None]==0
    near=z["q"].max(1,keepdim=True).values-z["q"]<=.5
    positive=later&failed&(r>0)
    neg=later&~failed&known&near&(r==0)
    valid=allowed_from_view(z)
    moving=positive&valid
    # Draw exactly as many positives per observation, ignoring direction and outcome length.
    gen=torch.Generator().manual_seed(SEED)
    keys=torch.rand(r.shape,generator=gen).masked_fill(~positive,2.)
    order=keys.argsort(1).argsort(1)
    sample=positive&(order<moving.sum(1,keepdim=True))
    assert torch.equal(moving.sum(1),sample.sum(1))
    assert torch.equal(moving.any(1),positive.any(1))
    assert (sample&~valid).any() and not (moving&~valid).any()
    assert positive.sum()==2912 and moving.sum()==2048 and neg.sum()==905
    masks=dict(near=positive&near,all=positive,move=moving,equal=sample)
    assert masks["near"].sum()==473
    data["r"]=r.to(device)
    data["versions"]={}
    data["audit"]={}
    fit=z["index"]%5!=0
    for name,p in masks.items():
        i,j=torch.where((p|neg)&fit[:,None])
        values=dict(i=i.to(device),j=j.to(device),y=(p[i,j]*2.-1.).to(device))
        if name=="near":assert all(torch.equal(data[k],v)for k,v in values.items())
        data["versions"][name]=values
        data["audit"][name]=dict(positive=int(p.sum()),negative=int(neg.sum()),positive_fit=int(p[i,j].sum()),
            collisions_fit=int((p&~valid&fit[:,None]).sum()),sites_fit=int((p.any(1)&fit).sum()))
    assert data["audit"]["move"]["positive_fit"]==data["audit"]["equal"]["positive_fit"]
    return data

def install(net,p):
    if p is None:return
    set_weights(net,PARENTS[p["parent"]])
    install_previous(net,p["unit"])

def build(data):
    picks={}
    for k in PARENTS:
        picks["direct"if k=="base"else k]=None if k=="base"else dict(parent=k,unit=None)
        picks[k+"off"]=dict(parent=k,unit=dict(kind="disabled"))
    paths={}
    for name in TYPES:
        view=dict(data,**data["versions"][name])
        for label,sign in SIGNS.items():
            tag=name+label
            options=[solo.proposal(view,"local",sign,d)for d in range(8)]
            paths[tag]=options
            chosen=max((p["pick"]for p in options),key=lambda p:p["fit"])
            for k in PARENTS:picks[k+tag]=dict(parent=k,unit=chosen)
    assert len(picks)==30
    return dict(picks=picks,paths=paths,audit=data["audit"])

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    z=prepare("cpu")
    for k,d in SOURCES.items():
        assert read(d/"dev-native-cpu-replay.json")["weights"]==digest(d/"weights.pt")
        assert UNIT not in [s["unit"]for s in PARENTS[k]]
        net=policy(SOURCE/"weights.pt","cpu")
        set_weights(net,PARENTS[k])
        ref=state(d)
        assert all(torch.equal(v,ref[t])for t,v in net.state_dict().items())
    checks={}
    for name in TYPES:
        v=dict(z,**z["versions"][name])
        for label,sign in SIGNS.items():
            for d in range(8):
                w,b,n=solo.classifier(v,"local",sign,d)
                assert torch.isfinite(w).all() and torch.isfinite(b).all()
                assert (v["x"][v["at"]]@w.T+b).max()+max(SHIFTS)<0
            test=solo.proposal(v,"local",sign,1)["pick"]
            net=policy(SOURCE/"weights.pt","cpu")
            install(net,dict(parent="minus50",unit=test))
            current=net.head(z["x"])
            assert torch.equal(current[z["at"]].argmax(1),z["a"][z["at"]])
            stats,reward=measured(z,current[None])
            assert torch.equal(reward[0],greedy(current,z["a"],z["idx"],z["r"]))
            checks[name+label]=stats[0].tolist()
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),unit=UNIT,
        audit=z["audit"],checks=checks,fit=768,unused=192,first_unchanged=True,controls=6))
    print(z["audit"],flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    control=build(prepare("cuda"))
    assert control["audit"]==read(OUT/"check.json")["audit"]
    course.register(file,dict(**control,registration=digest(OUT/"registration.json")))
    return read(file)

def main():
    with patch.object(solo,"OUT",OUT),patch.object(solo,"PREVIOUS",PREVIOUS),patch.object(solo,"register",register),patch.object(solo,"prepare",prepare),patch.object(solo,"screening",screening),patch.object(solo,"install",install):
        solo.main()

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
