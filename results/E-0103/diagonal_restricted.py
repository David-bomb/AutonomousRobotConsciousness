"""Перенос диагоналей из двух снимков 41 и снимков 40, 39. Свободный или частичный градиент GRPO."""
from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch
import torch

import diagonal_projection as proj
from frontier_data import FOLDER
import measure
from own_grpo_transfer import transfer
from protocol import HERE, SEED, course,digest,read
from service_leaf_replication import original
from service_leaf_training import TARGET, policy
from verify_series import evaluate

OUT=HERE/"diagonal-restricted"
SOURCES={"first":original(SEED),"second":original(SEED+1),
         "long":HERE/"runs/grpo-g4-leaves-prep-top-s95002-elite-transfer/16384","old":proj.LEADER}
STEPS=8192
ONLINE=(1024,4096,16384)


def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={k:digest(f/"weights.pt") for k,f in SOURCES.items()},
              bank=digest(proj.tapes.OUT/"data.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              code={f:digest(HERE/f) for f in ("diagonal_projection.py","elite_budget_checkpoint.py","iterated_native.py","service_diagonal_training.py",
                   "service_leaf_training.py","transfer_nominees.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
              base=digest(proj.OUT/"complete.json"),batch=96,steps=STEPS,lr=.001,T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
              design="Same 8192-step four-row preparation as phase 84. First 39 reuses the exactly measured prep and unrestricted online control. Compare fresh GRPO on the entire model to the identical GRPO with the same four rows trainable. Softmax on all eight at every step. Full logits and standard inference, no action masking. Check all frozen parameters by value in every restricted snapshot. Repeat the best pair above 41 at next online seed through best threshold. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)


def restrict(net):
    net.requires_grad_(False)
    layer=net.head[2].requires_grad_(True)
    def rows(g):
        return torch.cat((torch.zeros_like(g[:4]),g[4:]),0)
    for p in layer.parameters():p.register_hook(rows)


def unchanged(a,b):
    count=0
    for k,v in a.items():
        w=b[k]
        if k.startswith("head.2."):
            assert torch.equal(v[:4],w[:4])
            count+=int((v[4:]!=w[4:]).sum())
        else:assert torch.equal(v,w)
    assert 0<count<=516
    return count


def state(folder):
    return torch.load(folder/"weights.pt",weights_only=True,map_location="cpu")["state"]


def donor(k):
    return (proj.OUT if k=="old" else OUT/k)/"four"/str(STEPS)


def tag(k,mode):
    if (k,mode)==("old","full"):return "diagonal-head-top"
    return f"diagrl-{k}-{mode}"


def check():
    torch.set_num_threads(1)
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    for k,folder in SOURCES.items():
        s=read(folder/"summary.json")
        assert s["dev"]==dict(first=41,second=41,long=40,old=39)[k]
        assert s["weights"]==evaluate(folder,s,ids,stages)==digest(folder/"weights.pt")
    check_control=digest(donor("old")/"weights.pt")
    for b in ONLINE:
        p=HERE/"runs"/f"grpo-g4-diagonal-head-top-s{SEED}-elite-transfer"/str(b)
        s=read(p/"summary.json")
        assert s["config"]["source_weights"]==check_control and s["weights"]==evaluate(p,s,ids,stages)
    torch.manual_seed(SEED)
    net=policy(donor("old")/"weights.pt","cpu")
    restrict(net)
    x=torch.randn(64,128)
    z=net.head[2](x)
    prob=(z/.25).softmax(1)
    assert (prob>0).all() and torch.allclose(prob.sum(1),torch.ones(64))
    actions=torch.arange(64)%8
    loss=torch.nn.functional.cross_entropy(z/.25,actions)
    optim=torch.optim.Adam(net.parameters(),lr=.000025)
    loss.backward()
    exact=4*(prob-torch.nn.functional.one_hot(actions,8))/64
    expected=(exact.t()@x)[4:]
    w=net.head[2].weight.grad
    assert not w[:4].any() and torch.allclose(expected,w[4:],atol=2.e-6,rtol=1.e-5)
    optim.step()
    n=unchanged(state(donor("old")),net.state_dict())
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),control=check_control,changed=n,
            max_error=float((expected-w[4:]).abs().max().detach()),softmax=8))
    print(read(OUT/"check.json"),flush=True)


def prepare():
    data,opts,ids=proj.tapes.load()
    raw,bounds=data["diagonal"]
    del data
    held=read(FOLDER/"probe.json")
    for k,parent in SOURCES.items():
        if k=="old":continue
        dest=OUT/k
        course.register(dest/"four/registration.json",dict(common=digest(OUT/"registration.json"),source=k,weights=digest(parent/"weights.pt")))
        if not (donor(k)/"summary.json").exists():
            with patch.object(proj,"LEADER",parent),patch.object(proj,"OUT",dest):
                cache=proj.features(raw,bounds)
                proj.prepare("four",STEPS,cache,opts,bounds,held)
                del cache
        changed=unchanged(state(parent),state(donor(k)))
        course.register(dest/"preparation.json",dict(changed=changed,weights=digest(donor(k)/"weights.pt")))


def run(k,mode,b,seed):
    arm=tag(k,mode)
    parent=donor(k)
    initial=measure.initialize
    def restricted(origin,online_seed):
        learner=initial(origin,online_seed)
        assert not learner.optim.state and all(g["weight_decay"]==0 for g in learner.optim.param_groups)
        restrict(learner.net)
        return learner
    if not (k=="old" and mode=="full" and seed==SEED):
        with patch.object(measure,"initialize",restricted) if mode=="four" else nullcontext():
            transfer(arm,parent,[b],seed)
    path=HERE/"runs"/f"grpo-g4-{arm}-s{seed}-elite-transfer"/str(b)
    s=read(path/"summary.json")
    assert s["config"]["source_weights"]==digest(parent/"weights.pt") and s["weights"]==digest(path/"weights.pt")
    changed=unchanged(state(parent),state(path)) if mode=="four" else None
    d=dict(origin=arm,budget=b,source=k,mode=mode,seed=seed,changed=changed,initial=read(parent/"summary.json")["dev"],
           **{key:s[key] for key in ("dev","stage","commands","updates","weights")})
    course.register(OUT/"online"/f"{k}-{mode}-{seed}-{b}.json",d)
    return d


def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"leaf-next/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json")
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    prepare()
    outcomes=[]
    for b in ONLINE:
        for k in SOURCES:
            for mode in ("full","four"):
                outcomes.append(run(k,mode,b,SEED))
                if TARGET.exists():return
    repeat=[]
    best=max(outcomes,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
    if best["dev"]>41:
        for b in ONLINE:
            for mode in ("full","four"):
                repeat.append(run(best["source"],mode,b,SEED+1))
                if TARGET.exists():return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=outcomes,repeat=repeat))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
