"""Подготовить холодный и тёплый старты онлайн-GRPO на собственных успешных поездках."""
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from elite_data import OUT
from family_report import publish
from frontier import probes
from frontier_data import FOLDER
import measure
import night
from native_suffix_probe import PARENT
from policy_impl import Navigator
from pooled_groups import WIDTH, fit_pooled
from protocol import HERE, SEED, course, digest, read
from replay_leader import replay
from retry_candidates import OUT as BANK
from retry_course import RetrySchedule

ARMS = ("cold","warm")
STEPS = (128,512,2048,8192)
BATCH = 96
ONLINE = (16384,65536,131072)


def register():
    spec = dict(seed=SEED, arms=ARMS, initial_warm=digest(PARENT/"weights.pt"), data=digest(OUT/"data.json"),
                device="cuda", lr=.0001, T=.25, steps=STEPS, batch=BATCH, driver=digest(Path(__file__)),
                offline="Supplementary return-weighted maximum likelihood on actions from one's own successful native interactions. Each minibatch samples family, map of that family, orientation and time uniformly, in that order. No expert or planner. This preparation is off-policy imitation of rewarded self-generated moves, not on-policy GRPO.",
                select="Per initialization choose by wins on 40 held native training geometries, ties by d32, d16, lower update budget. Transfer only if winner native40>=5 or dev>=25. A preparatory snapshot alone does not count as GRPO success for this comparison.",
                online=dict(method="grpo",group=4,starts=WIDTH,lr=.000025,epochs=2,temperature=.25,budgets=ONLINE,
                   sampler="same frozen 720-task family and retry-uniform course as 25/100",selection=digest(BANK/"decisions/uniform-diagnostic.json"),
                   rule="Run eligible nominees to all three budgets; before stop, verify first qualifying online dev snapshot and its native commands."),
                code={n:digest(HERE/n) for n in ("elite_data.py","pooled_groups.py","retry_course.py","night.py","objectives.py")})
    course.register(OUT/"registration.json",spec)
    return spec


def load():
    data=read(OUT/"data.json")
    arrays={}
    start=0
    for i,chunk in enumerate(data["shards"]):
        path=OUT/"data"/f"{i:02d}.npz"
        assert digest(path)==chunk["sha"]
        end=start+chunk["states"]
        with np.load(path,allow_pickle=False) as stored:
            for name in stored.files:
                v=stored[name]
                if name not in arrays:
                    arrays[name]=np.empty((data["states"],*v.shape[1:]),dtype=v.dtype)
                arrays[name][start:end]=v
        start=end
    assert start==data["states"]
    parents=read(OUT/"data-registration.json")["parents"]
    fam={r["task_id"]:r["family"] for r in read(FOLDER/"train.json")["native"]}
    families={}
    for i,tid in enumerate(parents):
        families.setdefault(fam[tid],[]).append(i)
    keys=np.asarray(arrays["parent"],dtype=np.int32)*8+arrays["orientation"]
    boundaries=np.flatnonzero(np.r_[True,keys[1:]!=keys[:-1],True])
    assert np.array_equal(keys[boundaries[:-1]],np.arange(8*len(parents)))
    assert (np.diff(boundaries)>0).all() and (np.ptp(np.diff(boundaries).reshape(-1,8),axis=1)==0).all()
    return arrays, list(v for k,v in sorted(families.items())), boundaries


def draw(rng,families,bounds):
    fid=rng.integers(len(families),size=BATCH)
    parent=np.empty(BATCH,dtype=np.int32)
    for i,options in enumerate(families):
        mask=fid==i
        parent[mask]=rng.choice(options,int(mask.sum()))
    groups=parent*8+rng.integers(8,size=BATCH)
    return rng.integers(bounds[groups],bounds[groups+1])


def objective(q, actions, returns):
    nll=F.cross_entropy(q/.25,actions,reduction="none")
    return (nll*returns).mean()


def train(arm,budget,data,families,bounds,held):
    branch=OUT/"models"/arm
    folder=branch/str(budget)
    config=dict(arm=arm,budget=budget,registration=digest(OUT/"registration.json"))
    if (folder/"summary.json").exists():
        return measure.prepared(folder,config,replay,25)
    folder.mkdir(parents=True,exist_ok=True)
    course.register(folder/"config.json",config)
    torch.manual_seed(SEED)
    net=Navigator().cuda()
    if arm=="warm":
        net.load_state_dict(torch.load(PARENT/"weights.pt",map_location="cuda",weights_only=True)["state"])
    adam=torch.optim.Adam(net.parameters(),lr=.0001)
    rng=np.random.default_rng(SEED)
    step=0
    sum_loss=0.
    state=branch/"state.pt"
    if state.exists():
        ck=torch.load(state,map_location="cpu",weights_only=False)
        assert ck["registration"]==config["registration"] and ck["arm"]==arm
        net.load_state_dict(ck["net"])
        adam.load_state_dict(ck["adam"])
        rng.bit_generator.state=ck["rng"]
        step,sum_loss=ck["step"],ck["sum_loss"]
        assert step<=budget
    while step<budget:
        idx=draw(rng,families,bounds)
        def tensor(k,dtype):
            return torch.as_tensor(data[k][idx],dtype=dtype,device="cuda")
        logits=net(tensor("grids",torch.uint8),tensor("geometry",torch.long),tensor("local",torch.float32))
        loss=objective(logits,tensor("action",torch.long),tensor("reward",torch.float32))
        adam.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        adam.step()
        sum_loss+=float(loss.detach())
        step+=1
        if step%128==0 or step==budget:
            tmp=state.with_suffix(".tmp")
            torch.save(dict(net=net.state_dict(),adam=adam.state_dict(),rng=rng.bit_generator.state,step=step,sum_loss=sum_loss,
                       registration=config["registration"],arm=arm),tmp)
            tmp.replace(state)
    net.eval()
    path=folder/"weights.pt"
    if not path.exists():
        course.trainer.freeze(net,path)
    fixed=torch.load(path,map_location="cuda",weights_only=True)["state"]
    assert all(torch.equal(value,fixed[k]) for k,value in net.state_dict().items())
    with torch.inference_mode():
        result=measure.measure(net,path,folder)
    probe=probes(folder,path,held)
    result.update(config=config,step=step,mean_loss=sum_loss/step,probe=probe)
    course.register(folder/"summary.json",result)
    measure.event(folder,"elite-donor-measured",dict(dev=result["dev"],stage=result["stage"],held_native=probe["native"]["wins"],updates=step,weights=result["weights"]))
    if result["dev"]>=25:
        torch.set_num_threads(1)
        with torch.inference_mode():
            replay(folder)
    return result


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():
        return
    assert (HERE/"native-suffix/complete.json").exists()
    reg=register()
    assert read(OUT/"check.json")["driver"]==reg["driver"] and torch.cuda.is_available()
    data,families,bounds=load()
    held=read(FOLDER/"probe.json")
    points=[]
    for budget in STEPS:
        for arm in ARMS:
            result=train(arm,budget,data,families,bounds,held)
            p=result["probe"]
            points.append(dict(arm=arm,step=budget,dev=result["dev"],stage=result["stage"],weights=result["weights"],
                               native=p["native"]["wins"],d32=p["d32"]["wins"],d16=p["d16"]["wins"]))
    del data
    nominees={}
    for arm in ARMS:
        winner=max((p for p in points if p["arm"]==arm),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"]))
        if winner["native"]>=5 or winner["dev"]>=25:
            nominees["elite-"+arm]=winner
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    bank=read(HERE/"train-pools.json")
    bank.update(read(FOLDER/"train.json"))
    rows={r["task_id"]:r for pool in bank.values() for r in pool}
    decision=BANK/"decisions/uniform-diagnostic.json"
    original=measure.initialize
    def initialize(origin,seed):
        learner=original("grpo",seed)
        assert not learner.optim.state
        p=nominees[origin]
        weights=OUT/"models"/p["arm"]/str(p["step"])/"weights.pt"
        assert digest(weights)==p["weights"]
        learner.net.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True)["state"])
        for group in learner.optim.param_groups:
            group["lr"]=reg["online"]["lr"]
        return learner
    outcomes=[]
    for budget in ONLINE:
        for origin,point in nominees.items():
            cfg=dict(method="grpo",group=4,origin=origin,course="elite-transfer",seed=SEED,budget=budget,
                     starts_per_batch=WIDTH,learning_rate=reg["online"]["lr"],family_bank=digest(FOLDER/"train.json"),
                     selection_file=decision.name,selection_sha=digest(decision),source_weights=point["weights"])
            with patch.object(measure,"initialize",initialize),patch.object(night,"initialize",initialize),patch.object(night,"fit",fit_pooled):
                result=night.run(cfg,bank,rows,RetrySchedule)
            expected=OUT/"models"/point["arm"]/str(point["step"])/"dev/rides.json"
            assert read(HERE/"baselines"/f"{origin}-{SEED}"/"dev/rides.json")==read(expected)
            if result["dev"]>=50:
                night.verify_candidate(cfg,result)
                publish()
                return
            outcomes.append(dict(origin=origin,budget=budget,dev=result["dev"],stage=result["stage"],commands=result["commands"],
                                 updates=result["updates"],weights=result["weights"]))
            publish()
    course.register(OUT/"complete.json",dict(nominations=digest(OUT/"nominations.json"),online=outcomes))


if __name__=="__main__":
    main()
