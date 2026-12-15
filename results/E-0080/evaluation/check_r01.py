"""Audit the recorded four-replica leave-one-out policy gradient and scalar output-bias Adam trajectory."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BR=HERE.parent
def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]
def params(path):
    return torch.load(path,weights_only=True,map_location="cpu")
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def main():
    rl=json.loads((BR/"L01-split.json").read_bytes())["rl"]
    plan=np.random.default_rng(8030).permutation(len(rl))[:96]
    log=rows(BR/"R01-episodes.jsonl")
    updates=rows(BR/"R01-updates.jsonl")
    assert len(log)==384 and len(updates)==24 and len(set(plan))==96
    start=params(BR/"G01-gate0.pt")
    final_bias="net.2.bias"
    bias=float(start[final_bias].item())
    avg=variance=0.
    step=0
    worst=0.
    conflicts=nonzero=positive_gradient=0
    for u,update in enumerate(updates,1):
        gradient=0.
        n=0
        for g in range(4):
            block=log[(u-1)*16+4*g:(u-1)*16+4*g+4]
            rews=[]
            for j,r in enumerate(block):
                assert (r["update"],r["replicate"],r["name"])==(u,j,rl[plan[(u-1)*4+g]])
                assert r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS")
                assert len(r["decision_steps"])==len(r["accept"])==len(r["p_accept"])==r["metrics"].get("conflicts",0)
                assert r["decision_steps"]==sorted(set(r["decision_steps"])) and all(0<=i<r["steps"] for i in r["decision_steps"])
                assert all(0<=p<=1 for p in r["p_accept"]) and all(a in (0.,1.) for a in r["accept"])
                rews.append(r["success"]+.06*(r["refuels"]>0)+.06*(r["repairs"]>0)-min(.20,.001*r["steps"]))
                assert abs(rews[-1]-r["reward"])<1e-12
            assert np.allclose(rews,update["returns"][g],rtol=0,atol=1e-12)
            for j,r in enumerate(block):
                advantage=rews[j]-sum(rews[:j]+rews[j+1:])/3
                gradient+=advantage*sum(p-a for p,a in zip(r["p_accept"],r["accept"]))/16
                n+=len(r["accept"])
        assert n==update["conflicts"] and abs(gradient)<=update["gradient"]+1e-6
        if n:
            step+=1
            g=gradient*min(1.,1/(update["gradient"]+1e-6))
            avg=.9*avg+.1*g
            variance=.999*variance+.001*g*g
            bias-=.003*(avg/(1-.9**step))/((variance/(1-.999**step))**.5+1e-8)
        state=params(BR/f"R01-u{u:02}.pt")
        err=abs(float(state[final_bias].item())-bias)
        worst=max(worst,err)
        assert err<2e-6,(u,err,gradient)
        deltas=sum(float(torch.sum((state[k]-start[k]).double()**2)) for k in state)**.5
        assert abs(deltas-update["l2"])<1e-5
        conflicts+=n
        nonzero+=abs(gradient)>1e-8
        positive_gradient+=update["gradient"]>0
    result=dict(episodes=384,distinct_geometry=96,updates=24,actual_decisions=conflicts,commands=sum(r["steps"] for r in log),
                nonzero_output_bias_gradient=nonzero,nonzero_gradient_norm=positive_gradient,
                max_bias_error=worst,last_weight_displacement=updates[-1]["l2"],
                primary_sha256=sha(BR/"R01-episodes.jsonl"),final_gate_sha256=sha(BR/"R01-u24.pt"))
    with (HERE/"R01-audit.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
