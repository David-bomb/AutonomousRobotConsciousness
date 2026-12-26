"""Подготовить начальные веса для настоящего GRPO по терминальным возвратам собственных поездок."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F

from achieved_returns import OUT
from frontier import probes
from frontier_data import FOLDER
import leader_transfer
from measure import event, measure, prepared
from policy_impl import Navigator
from protocol import DONORS, HERE, SEED, course, digest, read
from replay_leader import replay

STEPS=(512,2048,8192)
ARMS=("original","achieved")
BATCH=96
GAMMA=.99


def load_states():
    manifest=read(OUT/"data.json")
    total=sum(s["states"] for s in manifest["shards"])
    arrays={}
    offset=0
    for i,shard in enumerate(manifest["shards"]):
        source=OUT/"shards"/f"{i:02}.npz"
        assert digest(source)==shard["data"]
        with np.load(source,allow_pickle=False) as data:
            for name in data.files:
                x=data[name]
                if name not in arrays:
                    arrays[name]=np.empty((total,*x.shape[1:]),dtype=x.dtype)
                arrays[name][offset:offset+len(x)]=x
                assert len(x)==shard["states"]
        offset+=shard["states"]
    assert offset==total
    return arrays


def returns(rewards,remaining):
    return np.asarray(rewards*np.power(GAMMA,remaining,dtype=np.float64),dtype=np.float32)


def checked_state(path,config):
    """Bind both optimizer and sampler to one arm before applying the state."""
    identity={field:config[field] for field in ("arm","registration","init")}
    saved=torch.load(path,map_location="cpu",weights_only=True)
    if "identity" not in saved:
        archive=read(HERE/"phase-code-revision.json")["return_states"]
        receipt=archive.get(config["arm"])
        if receipt!=dict(identity=identity,state=digest(path)):
            raise ValueError("Unbound historical return checkpoint")
    elif saved["identity"]!=identity:
        raise ValueError("Wrong return arm, registration or initial weights")
    step=saved["step"]
    if (type(step) is not int or not 0<step<=config["budget"] or step%256
            or saved["count"]!=step or not np.isfinite(saved["loss"])
            or not saved["adam"]["state"]
            or any(int(v["step"])!=step for v in saved["adam"]["state"].values())):
        raise ValueError("Invalid return checkpoint counters")
    return saved


def train(arm,budget,data,ids,held):
    if arm not in ARMS or budget not in STEPS:
        raise ValueError("Unregistered arm or budget")
    branch=OUT/"models"/arm
    folder=branch/str(budget)
    branch_config=dict(arm=arm,init=digest(DONORS["grpo"]),registration=digest(OUT/"registration.json"),budget=budget)
    if (folder/"summary.json").exists():
        return prepared(folder,branch_config,replay,24,label="return-donor-measured")
    state=branch/"state.pt"
    ck=checked_state(state,branch_config) if state.exists() else None
    folder.mkdir(parents=True,exist_ok=True)
    net=Navigator().cuda()
    net.load_state_dict(torch.load(DONORS["grpo"],map_location="cuda",weights_only=True)["state"])
    opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    rng=np.random.default_rng(SEED)
    second=np.random.default_rng(SEED+1)
    step=0
    interval_loss=0.
    interval_count=0
    if ck is not None:
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["adam"])
        rng.bit_generator.state=ck["rng"]
        second.bit_generator.state=ck["second"]
        step=ck["step"]
        interval_loss,interval_count=ck["loss"],ck["count"]
    course.register(folder/"config.json",branch_config)
    event(branch,"return-fit",dict(arm=arm,from_step=step,budget_updates=budget,device="cuda"))
    while step<budget:
        idx=np.concatenate((rng.choice(ids[0],BATCH//2),second.choice(ids[int(arm=="achieved")],BATCH//2)))
        def tensor(name,dtype):
            return torch.as_tensor(data[name][idx],dtype=dtype,device="cuda")
        scores=net(tensor("grids",torch.uint8),tensor("geometry",torch.long),tensor("local",torch.float32))
        value=scores.gather(1,tensor("action",torch.long)[:,None])[:,0]
        target=tensor("target",torch.float32)
        loss=F.smooth_l1_loss(value,target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        step+=1
        interval_loss+=float(loss.detach())
        interval_count+=1
        if step%256==0 or step==budget:
            tmp=state.with_suffix(".tmp")
            identity={k:branch_config[k] for k in ("arm","registration","init")}
            torch.save(dict(identity=identity,net=net.state_dict(),adam=opt.state_dict(),rng=rng.bit_generator.state,
                second=second.bit_generator.state,step=step,loss=interval_loss,count=interval_count),tmp)
            tmp.replace(state)
    net.eval()
    weights=folder/"weights.pt"
    if not weights.exists():
        course.trainer.freeze(net,weights)
    expected=torch.load(weights,map_location="cuda",weights_only=True)["state"]
    assert all(torch.equal(value,expected[k]) for k,value in net.state_dict().items())
    with torch.inference_mode():
        point=measure(net,weights,folder)
    score=probes(folder,weights,held)
    assert interval_count==budget
    point.update(config=branch_config,adam_updates=budget,batch=BATCH,loss_mean=interval_loss/interval_count,probe=score)
    course.register(folder/"summary.json",point)
    return prepared(folder,branch_config,replay,24,label="return-donor-measured")


def main():
    if (HERE/"verified-target.json").exists():
        return
    assert (HERE/"pooled-groups/complete.json").exists()
    assert torch.cuda.is_available()
    check=read(OUT/"check.json")
    from review_revision import original_digest
    if check["driver"] not in (digest(Path(__file__)),original_digest(Path(__file__))):
        raise ValueError("Different verified return driver")
    reg=dict(seed=SEED,starts=ARMS,donor=digest(DONORS["grpo"]),device="cuda",steps=STEPS,batch=BATCH,lr=.0001,
         gamma=GAMMA,lambda_return=1.,loss="Single Smooth L1 for Q(s, observed action) against the full realized discounted terminal return of that native episode. Offline behavior, no bootstrap.",
         intervention="Both sample 48 common original-goal states per update; other 48 original vs achieved-goal native states. New Adam in both arms.",
         selection="Highest native finishes on 40 held training-bank geometries, ties by d32, d16, lower budget and then original arm. An independently verified donor at dev>=50 takes precedence. Give the nominated donor fresh online GRPO and LLDS G32.",
         data=digest(OUT/"data.json"),check=digest(OUT/"check.json"),driver=digest(Path(__file__)))
    course.register(OUT/"registration.json",reg)
    data=load_states()
    data["target"]=returns(data["reward"],data["remaining"])
    ids=[np.flatnonzero(data["augmented"]==i) for i in (0,1)]
    held=read(FOLDER/"probe.json")
    points=[]
    qualified=None
    for budget in STEPS:
        for arm in ARMS:
            point=train(arm,budget,data,ids,held)
            points.append(point)
            if point["dev"]>=50 and qualified is None:
                qualified=point
        if qualified is not None:
            break
    del data
    def rank(p):
        return tuple(p["probe"][b]["wins"] for b in ("native","d32","d16"))+(-p["adam_updates"],int(p["config"]["arm"]=="original"))
    winner=qualified if qualified is not None else max(points,key=rank)
    folder=OUT/"models"/winner["config"]["arm"]/str(winner["adam_updates"])
    assert digest(folder/"weights.pt")==winner["weights"]
    nomination=dict(origin="return-mc",weights=winner["weights"],parent=folder.relative_to(HERE).as_posix(),
                    variants=["grpo","llds"],group=32,device="cuda",seed=SEED,dev=winner["dev"],stage=winner["stage"],
                    first=65536,extra="Use pre-registered leader-transfer extension when at least one short reaches 24.",
                    data=reg["data"],donor_registration=digest(OUT/"registration.json"),
                    candidates=[dict(arm=p["config"]["arm"],updates=p["adam_updates"],dev=p["dev"],stage=p["stage"],native40=p["probe"]["native"]["wins"],weights=p["weights"]) for p in points],
                    online_driver=digest(HERE/"leader_transfer.py"))
    course.register(OUT/"nomination.json",nomination)
    with patch.object(leader_transfer,"ORIGIN","return-mc"),patch.object(leader_transfer,"OUT",OUT/"transfer"),patch.object(leader_transfer,"PARENT",folder),patch.object(leader_transfer,"nominate",return_value=nomination):
        leader_transfer.main()
    if not (HERE/"verified-target.json").exists():
        course.register(OUT/"complete.json",dict(nomination=digest(OUT/"nomination.json"),online=digest(OUT/"transfer/complete.json")))


if __name__=="__main__":
    main()
