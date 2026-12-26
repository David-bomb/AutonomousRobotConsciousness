"""Verify E66 PPO from primary episodes, frozen parameters and pilot behavior probabilities."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BR = HERE.parent
RUN = BR/"runs"
R = BR.parent


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def fit_families():
    train = R/"E-0020/train-t01/train.jsonl"
    split = R/"E-0047/runs/J01/split.json"
    assert sha(train) == "ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert sha(split) == "3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a"
    permitted = {k for k,v in read(split).items() if v=="fit"}
    families = {}
    with train.open("rb") as file:
        for line in file:
            name=re.search(rb'"name"\s*:\s*"([^"]+)"',line).group(1).decode("ascii")
            if name in permitted:
                family=json.loads(line)["family"]
                families.setdefault(family,[]).append(name)
    assert len(permitted)==7200 and len(families)==10 and all(len(v)==720 for v in families.values())
    return [families[k] for k in sorted(families)]


def pilot_panel(folder, width, records, adv, measure, end, shift=1000):
    sys.path.insert(0,str(BR))
    from actor66 import read_model
    net,_=read_model(RUN/"S00/initial-D4.pt")
    before={k:p.clone() for k,p in net.state_dict().items()}
    actions=np.array([int(a) for r in records for a in r["moves"]])
    step_adv=np.repeat(adv,[r["steps"] for r in records])
    rng=np.random.default_rng(66004+shift)
    with np.load(folder/"batch.npz",allow_pickle=False) as batch:
        ix=batch["indices"]
        assert np.array_equal(ix,rng.permutation(len(actions))[:64])
        assert np.array_equal(batch["actions"],actions[ix]) and np.allclose(batch["adv"],step_adv[ix])
        args=[torch.from_numpy(batch[f"x{k}"]) for k in range(4)]
        assert all(t.shape[1]==width for t in args)
        lp=net(*args).log_softmax(-1).gather(1,torch.tensor(actions[ix])[:,None]).squeeze(1)
        ratio=(lp-torch.from_numpy(batch["old_logp"])).exp()
        a=torch.from_numpy(step_adv[ix])
        loss=-torch.minimum(ratio*a,ratio.clamp(.8,1.2)*a).mean()
        loss.backward()
        norms={g:max(float(p.grad.norm()) for k,p in net.named_parameters() if k.startswith(g)) for g in ("route","turn")}
        assert all(abs(norms[g]-measure["gradient"][g])<2e-6+3e-4*norms[g] for g in norms)
        discrepancy=float(np.max(abs(lp.detach().numpy()-batch["new_logp"])))
        assert discrepancy<1e-4 and float((ratio.detach()-1).abs().max())<=1e-4
    with torch.inference_mode(),np.load(folder/"panel.npz",allow_pickle=False) as panel:
        args=[torch.from_numpy(panel[f"x{k}"]) for k in range(4)]
        p0=net(*args).softmax(-1).numpy()
        updated,registered_width=read_model(end)
        assert registered_width==width
        p1=updated(*args).softmax(-1).numpy()
        assert np.max(abs(p0-panel["before"]))<1e-5 and np.max(abs(p1-panel["after"]))<1e-5
        physical=float(np.max(abs(p1-p0)))
        assert abs(physical-measure["physical"])<1e-5
        delta={g:max(float((v-before[k]).abs().max()) for k,v in updated.state_dict().items() if k.startswith(g)) for g in norms}
        assert all(abs(delta[g]-measure["delta"][g])<1e-6 for g in norms)
    assert min(*norms.values(),*delta.values(),physical)>0
    return dict(cpu_gradients=norms,max_abs_logp_diff=discrepancy,physical_probability_delta=physical,
                max_weight_delta=delta,batch_sha256=sha(folder/"batch.npz"),panel_sha256=sha(folder/"panel.npz"))


def audit(phase):
    assert phase in ("S03p-F","S03p-G","S03t-F","S03t-G")
    pilot=phase.startswith("S03p")
    w=1 if phase.endswith("F") else 8
    groups=fit_families()
    folder=RUN/phase
    header=read(folder/"result.json")
    n=header["N"]
    assert header["width"]==w
    start=RUN/"S00/initial-D4.pt"
    assert header["initial"]==sha(start) and sha(folder/"plan.json")==header["plan"]
    if pilot:
        assert n==16
    else:
        budget=read(BR/"budget.json")
        ts=[read(RUN/f"S03p-{arm}"/"result.json")["seconds"] for arm in "FG"]
        assert budget["N"]==n==max([64]+[k for k in (64,128,256,512,1024,2048) if k*sum(ts)/16<=1200])
    rng=np.random.default_rng(66002+(1000 if pilot else 0))
    plan=[groups[i%10][rng.integers(len(groups[i%10]))] for i in range(n)]
    assert plan==read(folder/"plan.json")
    records=sorted(rows(folder/"episodes.jsonl"),key=lambda r:r["serial"])
    assert [r["serial"] for r in records]==list(range(n)) and [r["name"] for r in records]==plan
    assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in records)
    rew=np.asarray([r["success"]+.15*np.clip((r["start_length"]-r["end_length"])/max(1,r["start_length"]),-1,1)-.001*min(r["steps"],150) for r in records])
    assert np.allclose(rew,[r["reward"] for r in records],rtol=0,atol=1e-12)
    updates=rows(folder/"updates.jsonl")
    assert len(updates)==n//16
    proof=None
    for j,u in enumerate(updates):
        lo,hi=j*16,(j+1)*16
        end=folder/f"u-{hi:05d}.pt"
        assert sha(end)==u["weight"] and u["completed"]==hi
        assert u["steps"]==sum(r["steps"] for r in records[lo:hi]) and u["success"]==sum(r["success"] for r in records[lo:hi])
        assert u["adam_steps"]==2*((u["steps"]+63)//64)
        adv=rew[lo:hi]-(rew[lo:hi].sum()-rew[lo:hi])/15
        assert np.allclose(adv,u["advantage"],rtol=0,atol=1e-12) and u["max_initial_ratio_error"]<=1e-4
        if pilot:
            proof=pilot_panel(folder,w,records,adv,u,end)
    assert sha(end)==header["final"]
    result=dict(phase=phase,episodes=n,unique_maps=len(set(plan)),updates=len(updates),
                steps=sum(r["steps"] for r in records),adam_steps=sum(u["adam_steps"] for u in updates),
                nonzero_gradient_updates={g:sum(u["gradient"][g]>0 for u in updates) for g in ("route","turn")},
                physical_probability_changed_updates=sum(u["physical"]>0 for u in updates),pilot_cpu_proof=proof,
                initial_sha256=sha(start),final_sha256=sha(end),plan_sha256=sha(folder/"plan.json"),
                episodes_sha256=sha(folder/"episodes.jsonl"),updates_sha256=sha(folder/"updates.jsonl"),
                gpu=header["gpu"],peak_reserved=max(u["reserved"] for u in updates),seconds=header["seconds"])
    with (HERE/(phase+"-audit.json")).open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(json.dumps(result))


if __name__=="__main__":
    torch.set_num_threads(1)
    audit(sys.argv[1])
