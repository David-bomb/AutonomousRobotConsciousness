"""Reconcile E61 physical minibatches, map schedule, rewards, and CPU gradients on the saved pilot."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def rows(path):
    with path.open("rb") as file:
        return [json.loads(line) for line in file]

def check_pilot_panel(root,before,after,measure):
    sys.path.insert(0,str(BR))
    from actor61 import Actor
    with np.load(root/"first-batch.npz",allow_pickle=False) as data:
        net=Actor().eval()
        net.load_state_dict(torch.load(before,weights_only=True,map_location="cpu"))
        args=[torch.from_numpy(data[f"x{k}"]) for k in range(5)]
        lp=net(*args)[0].gather(1,torch.from_numpy(data["actions"]).long()[:,None]).squeeze(1)
        delta=lp-torch.from_numpy(data["old_logp"])
        ratio=delta.exp()
        adv=torch.from_numpy(data["adv"])
        loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
        loss.backward()
        norms={g:max(float(p.grad.norm()) for k,p in net.named_parameters() if k.startswith(g)) for g in ("reach","priority")}
        assert np.allclose([norms[g] for g in norms],[measure["gradient"][g] for g in norms],rtol=3e-4,atol=2e-6)
        assert max(abs((lp.detach().numpy()-data["new_logp"]).ravel()))<1e-4
        err=float(delta.detach().abs().max())
    with np.load(root/"panel.npz",allow_pickle=False) as data,torch.inference_mode():
        args=[torch.from_numpy(data[f"x{k}"]) for k in range(5)]
        output={}
        for key,path in (("before",before),("after",after)):
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            output[key]=net(*args)[0].exp().numpy()
            assert np.max(np.abs(output[key]-data[key]))<1e-5
        physical=float(np.max(np.abs(output["before"]-output["after"])))
        assert abs(physical-measure["physical"])<1e-5 and physical>0
    return dict(gradients=norms,max_abs_logp_diff=err,physical_delta=physical)

def main(phase):
    assert phase in ("H04p","H04t")
    out=BR/"runs"/phase
    locks=read(BR/"pretraining-code-lock.json")
    assert sha(BR/"actor61.py")==locks["actor61.py"]
    t01=ROOT/"results/E-0020/train-t01/train.jsonl"
    split_file=ROOT/"results/E-0047/runs/J01/split.json"
    assert sha(t01)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert sha(split_file)=="3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a"
    split=read(split_file)
    sets={}
    for r in rows(t01):
        if split[r["name"]]=="fit":
            sets.setdefault(r["family"],[]).append(r["name"])
    families=sorted(sets)
    assert len(sets)==10 and all(len(v)==720 for v in sets.values())
    head=read(out/"result.json")
    n=head["N"]
    budget=read(BR/"budget.json")
    registered=max([256]+[x for x in (256,512,1024,2048,4096) if x*budget["pilot_seconds"]/32<=1500])
    assert budget["N"]==registered and n==(32 if phase=="H04p" else registered)
    rng=np.random.default_rng(61005+(1000 if phase=="H04p" else 0))
    planned=[sets[families[i%10]][int(rng.integers(720))] for i in range(n)]
    assert planned==read(out/"plan.json")
    rec=sorted(rows(out/"episodes.jsonl"),key=lambda row:row["serial"])
    assert len(rec)==n and [r["serial"] for r in rec]==list(range(n)) and [r["name"] for r in rec]==planned
    assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in rec)
    rewards=[r["success"]+.15*np.clip((r["start_length"]-r["end_length"])/max(1,r["start_length"]),-1,1)-.001*min(r["steps"],150) for r in rec]
    assert np.allclose(rewards,[r["reward"] for r in rec],rtol=0,atol=1e-12)
    old=BR/"runs/H02t/A-2400.pt"
    assert sha(old)==head["initial"]
    measures=rows(out/"updates.jsonl")
    assert len(measures)==n//16
    panels=[]
    for j,m in enumerate(measures):
        start=j*16
        end=start+16
        w=out/f"u-{end:05d}.pt"
        assert sha(w)==m["weight"] and m["completed"]==end
        assert m["steps"]==sum(r["steps"] for r in rec[start:end]) and m["success"]==sum(r["success"] for r in rec[start:end])
        a=np.array(rewards[start:end])
        assert np.allclose(a-(a.sum()-a)/15,m["advantage"],rtol=0,atol=1e-12)
        assert m["max_initial_ratio_error"]<=1e-4
        if phase=="H04p":
            panels.append(check_pilot_panel(out/f"panel-{end:03d}",old,w,m))
        old=w
    assert sha(old)==head["final"]
    audit=dict(phase=phase,episodes=n,unique_maps=len(set(planned)),commands=sum(r["steps"] for r in rec),
               success=sum(r["success"] for r in rec),updates=len(measures),registered_budget=registered,panels=panels,
               weights_sha256=head["final"],episodes_sha256=sha(out/"episodes.jsonl"),updates_sha256=sha(out/"updates.jsonl"))
    with (HERE/(phase+"-audit.json")).open("x",encoding="utf-8") as file:
        json.dump(audit,file,indent=2)
        file.write("\n")
    print(json.dumps(audit))

if __name__=="__main__":
    torch.set_num_threads(1)
    main(sys.argv[1])
