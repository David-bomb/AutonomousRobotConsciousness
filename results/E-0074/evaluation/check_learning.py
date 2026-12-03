"""Audit T01 witnesses and invert both antithetic updates from recorded rewards, without driving."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"
ROUTES=BANK.parent/"custodian/routes.jsonl"

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def rows(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]

def params(p):
    return torch.load(p,weights_only=True,map_location="cpu")

def teacher(bank):
    assert sha(ROUTES)=="c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9"
    from sys import path
    path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]
    from policy import MOVES
    ds=[m.value for m in MOVES]
    from maze.grid import destination
    witness={r["name"]:r["path"] for r in rows(ROUTES)}
    logs=rows(BR/"T01-witnesses.jsonl")
    selected=np.random.default_rng(7410).permutation(len(bank))[:256]
    assert len(logs)==256
    omitted=total=forced=0
    for i,r in zip(selected,logs):
        m=bank[i]
        route=witness[m["name"]]
        assert m["name"]==r["name"] and r["status"]=="SUCCESS" and len(route)==len(r["moves"])+1
        skip=0
        for j,(p,q,a) in enumerate(zip(route,route[1:],map(int,r["moves"]))):
            neighbors={k:point for k,move in enumerate(MOVES)
                       if (point:=destination(m["grid"],tuple(p),move)) is not None}
            assert neighbors[a]==tuple(q) and ds[a]==(q[0]-p[0],q[1]-p[1])
            reverse=j>0 and q==route[j-1]
            skip+=len(neighbors)>1 and reverse
            if len(neighbors)>1 and reverse:
                continue
            choices=len(neighbors)-int(j>0 and len(neighbors)>1)
            forced+=choices==1
        assert skip==r["omitted_reverse"]
        omitted+=skip
        total+=len(r["moves"])
    fit=rows(BR/"T01-fit.jsonl")
    assert [r["epoch"] for r in fit]==list(range(1,9))
    assert all(r["examples"]==total-omitted and r["choices"]==total-omitted-forced for r in fit)
    return dict(maps=len(logs),commands=total,skipped_reverse=omitted,retained=total-omitted,
                genuine_choices=total-omitted-forced,final_accuracy=fit[-1]["choice_accuracy"],
                witnesses_sha256=sha(BR/"T01-witnesses.jsonl"))

def branch(rule,bank):
    label="R01-"+rule
    episodes=rows(BR/(label+"-episodes.jsonl"))
    logs=rows(BR/(label+"-updates.jsonl"))
    initial=params(BR/"T01-prepared.pt")
    mu=initial["head.bias"].double().numpy().copy()
    start=mu.copy()
    mean=np.zeros_like(mu)
    variance=mean.copy()
    worst=0.
    mapseq=np.random.default_rng(7420).integers(len(bank),size=64)
    generator=torch.Generator(device="cuda").manual_seed(7421)
    assert len(episodes)==128 and len(logs)==8
    for u,update in enumerate(logs,1):
        gradient=np.zeros_like(mu)
        before=mu.copy()
        for pair in range(8):
            idx=(u-1)*8+pair
            noise=torch.randn((len(mu),),generator=generator,device="cuda").cpu().double().numpy()
            pairrows=episodes[idx*2:idx*2+2]
            rewards=[]
            for sign,row in zip((1,-1),pairrows):
                assert (row["update"],row["pair"],row["sign"],row["name"])==(u,pair,sign,bank[mapseq[idx]]["name"])
                assert row["success"]==(row["status"]=="SUCCESS") and row["steps"]==len(row["moves"])
                reward=row["success"]+.08*(row["refuels"]>0)+.08*(row["repairs"]>0)-min(.20,.002*row["steps"])
                assert abs(reward-row["reward"])<1e-12
                rewards.append(reward)
            assert np.allclose(rewards,update["rewards"][pair],atol=1e-12,rtol=0)
            gradient+=noise*((rewards[0]-rewards[1])/(2*.35*8))
        assert abs(np.linalg.norm(gradient)-update["gradient"])<2e-6
        mean=.9*mean+.1*gradient
        variance=.999*variance+.001*gradient**2
        mu+=.035*(mean/(1-.9**u))/(np.sqrt(variance/(1-.999**u))+1e-8)
        state=params(BR/f"{label}-u{u:02d}.pt")
        assert all(torch.equal(state[k],initial[k]) for k in state if k!="head.bias")
        err=float(np.max(abs(mu-state["head.bias"].double().numpy())))
        worst=max(worst,err)
        assert err<2e-6 and abs(np.linalg.norm(mu-before)-update["step_l2"])<3e-6
    assert abs(np.linalg.norm(mu-start)-logs[-1]["total_l2"])<3e-6
    return dict(episodes=128,updates=8,commands=sum(r["steps"] for r in episodes),
                nonzero_gradient=sum(r["gradient"]>0 for r in logs),total_l2=logs[-1]["total_l2"],
                max_parameter_error=worst,episode_sha256=sha(BR/(label+"-episodes.jsonl")),
                final_sha256=sha(BR/(label+"-u08.pt")))

def main():
    assert sha(BANK)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    bank=rows(BANK)
    result=dict(train_sha256=sha(BANK),prepared_sha256=sha(BR/"T01-prepared.pt"),T01=teacher(bank),
                R01={rule:branch(rule,bank) for rule in ("cycle","independent")})
    with (HERE/"learning-audit.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))

if __name__=="__main__":
    main()
