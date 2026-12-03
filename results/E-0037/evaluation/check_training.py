"""Reconstruct the P/S antithetic gradient and Adam updates from saved terminal rewards."""
from pathlib import Path
import sys
import numpy as np
import torch

arm=Path(__file__).resolve().parents[1]
r=arm/"runs"
sys.path.insert(0,str(arm.parent/"E-0025/evaluation"))
from repeat_dev import keyed, paired, rows, sha, save
torch.set_num_threads(1)
trainpath=arm.parent/"E-0020/train-extra/train.jsonl"
assert sha(trainpath)=="def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea"
pool=rows(trainpath)
groups={f:[x["name"] for x in pool if x["family"]==f] for f in sorted({x["family"] for x in pool})}
expected={i:[] for i in range(1,101)}
for u in expected:
    gen=np.random.default_rng(np.random.SeedSequence([37001,1,u]))
    expected[u]=[groups[f][gen.integers(len(groups[f]))] for f in list(groups)[(u-1)%2::2]]
def noise(u,j,n):
    gen=np.random.default_rng(np.random.SeedSequence([37001,2,u,j]))
    return torch.from_numpy(gen.standard_normal((n,26),dtype=np.float32))
def reconstruct(mode):
    sources=[r/("K01"+mode),r/("K02"+mode)]
    logs=[v for p in sources for v in rows(p/"trips.jsonl")]
    stats=[v for p in sources for v in rows(p/"updates.jsonl")]
    assert len(logs)==500 and len(stats)==100
    theta=torch.zeros(26,requires_grad=True)
    opt=torch.optim.Adam([theta],lr=.035)
    errors={}
    differing=control_runs=equal_nonzero=0
    maximum_norm_error=0.
    for pos,u in enumerate(range(1,101)):
        batch=logs[5*pos:5*(pos+1)]
        assert [row["name"] for row in batch]==expected[u]
        terms=[]
        differences=0
        for row in batch:
            assert row["update"]==u and len(row["pairs"])==4
            base=row["control"]
            if mode=="S":
                assert base["success"]==int(base["status"]=="SUCCESS") and len(base["moves"])==base["steps"]
                control_runs+=1
            else:
                assert base is None
            for j,pair in enumerate(row["pairs"]):
                a,b=pair["plus"],pair["minus"]
                assert pair["direction"]==j
                assert all(len(t["moves"])==t["steps"] and t["success"]==int(t["status"]=="SUCCESS") for t in (a,b))
                differences+=int(a["success"]!=b["success"])
                if mode=="P":
                    term=(a["success"]-b["success"])*noise(u,j,1)[0]
                else:
                    seq=noise(u,j,max(a["steps"],b["steps"]))
                    term=(a["success"]-base["success"])*seq[:a["steps"]].sum(0)-(b["success"]-base["success"])*seq[:b["steps"]].sum(0)
                    equal_nonzero+=int(a["success"]==b["success"] and term.abs().max().item()>0.)
                terms.append(term)
        estimate=torch.stack(terms).mean(0)/.9
        norm_error=abs(float(estimate.norm())-stats[pos]["norm"])
        maximum_norm_error=max(maximum_norm_error,norm_error)
        assert norm_error<2.e-5 and differences==stats[pos]["differing_pairs"]
        differing+=differences
        theta.grad=-estimate
        torch.nn.utils.clip_grad_norm_([theta],1.)
        opt.step()
        if u in (20,50,100):
            frozen=torch.load(sources[1]/f"head-{u:03}.pt",weights_only=True,map_location="cpu")
            errors[u]=float((theta.detach()-frozen["head.weight"][0]).abs().max())
    assert max(errors.values())<2.e-5
    return dict(episodes=4000,controls=control_runs,paired=2000,differing=differing,equal_reward_nonzero=equal_nonzero,
       changed_panels=sum(x["changed_commands"]>0 for x in stats),max_gradient_norm_error=maximum_norm_error,weight_errors=errors)
training={mode:reconstruct(mode) for mode in ("P","S")}
control=keyed(rows(r/"K00/initial.jsonl"))
both={}
for mode in ("P","S"):
    out=r/("K03"+mode)
    bytag={k:keyed(rows(out/(k+".jsonl"))) for k in ("head-020","head-050","head-100")}
    winner=max(bytag,key=lambda s:(sum(t["success"] for t in bytag[s].values()),-sum(t["steps"] for t in bytag[s].values() if t["success"])))
    assert sha(out/"frozen.pt")==sha(r/("K02"+mode)/(winner+".pt"))
    both[mode]=dict(selected=winner,scores={n:sum(t["success"] for t in sub.values()) for n,sub in bytag.items()},paired=paired(control,bytag[winner]),weights_sha256=sha(out/"frozen.pt"))
p=keyed(rows(r/"K03P"/(both["P"]["selected"]+".jsonl")))
s=keyed(rows(r/"K03S"/(both["S"]["selected"]+".jsonl")))
cmp=paired(s,p)
save(arm/"evaluation/training-comparison.json",dict(training=training,dev=both,stepwise_to_constant=cmp))
print(training)
print([(m,b["selected"],b["scores"],b["paired"]["changed"]) for m,b in both.items()],cmp["gained"],cmp["lost"])
