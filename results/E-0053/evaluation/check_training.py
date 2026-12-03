"""Verify long-arm E53 rollouts, recorded PPO inputs and state changes without simulation."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

EV=Path(__file__).resolve().parent
R=EV.parent/"runs"


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def run():
    n=read(EV.parent/"budget.json")["N"]
    both=[]
    summary={}
    original=torch.load(R/"P00/initial.pt",map_location="cpu",weights_only=True)
    for arm in "AB":
        root=R/("P03"+arm)
        schedule=read(root/"schedule.json")
        both.append(schedule)
        rr=sorted(rows(root/"episodes.jsonl"),key=lambda x:x["serial"])
        uu=rows(root/"updates.jsonl")
        assert len(rr)==len(schedule)==n and len(uu)==n//16
        assert schedule==[r["name"] for r in rr] and [r["serial"] for r in rr]==list(range(n))
        max_ratio=0.
        for i,u in enumerate(uu):
            batch=rr[16*i:16*(i+1)]
            rewards=np.array([r["success"]+.1*np.clip((r["d_start"]-r["d_end"])/max(1,r["d_start"]),-1,1)
                              -.001*min(r["steps"],150) for r in batch])
            assert np.allclose(rewards,[r["reward"] for r in batch],atol=1e-12,rtol=0)
            advantage=(rewards-rewards.mean())*16/15
            assert np.allclose(advantage,u["advantages"])
            moves=np.array([int(a) for r in batch for a in r["moves"]])
            assert len(moves)==sum(r["steps"] for r in batch)==u["transitions"]
            probe=u["probe"]
            ids=probe["indices"]
            assert np.array_equal(moves[ids],probe["actions"])
            assert np.allclose(np.repeat(advantage,[r["steps"] for r in batch])[ids],probe["advantages"])
            error=np.max(np.abs(np.array(probe["prob_taken"])/np.exp(probe["old_logp"])-1))
            max_ratio=max(max_ratio,error)
            assert u["peak_reserved"]<=1800*2**20 and u["completed"]==(i+1)*16
            assert sha(root/f"u-{u['completed']:05d}.pt")==u["sha256"]
        assert max_ratio<.00011
        changes={}
        for u in (n//2,n):
            state=torch.load(root/f"u-{u:05d}.pt",map_location="cpu",weights_only=True)
            assert state.keys()==original.keys()
            changed=[k for k in state if not torch.equal(state[k],original[k])]
            groups={k.split(".")[1] if k.startswith("spatial.") else "gate" for k in changed}
            trunk={"overview","context","stem","blocks"}
            assert {"gate","point","direct"}<=groups
            assert (trunk<=groups if arm=="A" else not trunk&groups)
            changes[u]=dict(changed_tensors=len(changed),groups=sorted(groups))
        summary[arm]=dict(episodes=n,commands=sum(r["steps"] for r in rr),success=sum(r["success"] for r in rr),
                          realized_seconds=read(root/"result.json")["seconds"],max_ratio_error=max_ratio,
                          snapshot_changes=changes,raw_sha256=sha(root/"episodes.jsonl"))
    assert both[0]==both[1]
    with (EV/"training-audit.json").open("x",encoding="utf-8") as file:
        json.dump(summary,file,indent=2)
        file.write("\n")
    print(summary)


if __name__=="__main__":
    run()
