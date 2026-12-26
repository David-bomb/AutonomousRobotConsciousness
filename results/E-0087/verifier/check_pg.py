"""V87-PG. First native update, reconstructed only from the saved T01 commands."""
from copy import deepcopy
import json
import sys
from pathlib import Path
import numpy as np
import torch

from data_check import ROOT, HERE, RUN, TRAIN, read, rows, adjacency, wave
from policy_impl import BlindView, MOVES, encode, address_weights, physical_batch, FieldNet


def retained(row,tape):
    raw=row["grid"]
    grid=[line.replace("A",".") for line in raw]
    h,w=len(raw),len(raw[0])
    def pts(c):
        return [(x,y) for y,s in enumerate(raw) for x,v in enumerate(s) if v==c]
    adj=adjacency(grid)
    pos,goal=pts("A")[0],pts("B")[0]
    sensors=[wave(adj,pts(c)) for c in "FR"]
    mem=[[c if c in "FR" else "?" for c in line] for line in grid]
    n=tape["steps"]
    terminal=1. if tape["success"] else -.25
    out=[]
    prev=moved=None
    for t,action in enumerate(map(int,tape["moves"])):
        x,y=pos
        window=[]
        for yy in range(y-1,y+2):
            line=[]
            for xx in range(x-1,x+2):
                c="#"
                if 0<=xx<w and 0<=yy<h:
                    mem[yy][xx]=c=grid[yy][xx]
                line.append(c)
            window.append("".join(line))
        if t%8==tape["phase"]:
            fd,rd=[f.get(pos) for f in sensors]
            v=BlindView(tuple("".join(line) for line in mem),tuple(window),pos,goal[0]-x,goal[1]-y,fd,rd,prev,moved)
            features,legal=encode(v)
            remaining=n-t
            ret=terminal*.99**(remaining-1)-.0005*(1-.99**remaining)/.01
            out.append(((features,legal,address_weights(v)),action,ret))
        nxt=dict(adj[pos]).get(action)
        prev,moved=MOVES[action],nxt is not None
        if moved:
            pos=nxt
    assert len(out)==tape["retained"]
    return out


def main(recheck):
    torch.set_num_threads(1)
    group=rows(RUN/"F87-RP/episodes.jsonl")[:8]
    panel=read(RUN/"F87-LOCK/split.json")["rl"][:8]
    assert [r["name"] for r in group]==panel
    bank={r["name"]:r for r in rows(TRAIN) if r["name"] in panel}
    rng=np.random.default_rng(87007)
    items=[]
    for r in group:
        assert int(rng.integers(8))==r["phase"]
        items+=retained(bank[r["name"]],r)
    ret=np.array([v[2] for v in items],np.float32)
    advantage=(ret-ret.mean())/(ret.std()+1e-8)
    order=rng.permutation(len(items))
    first=order[:8]
    probes=[items[i][0] for i in first]
    proof=np.load(RUN/"F87-RP/first.npz")
    np.testing.assert_array_equal(proof["actions"],[items[i][1] for i in first])
    np.testing.assert_allclose(proof["returns"],ret[first],atol=2e-6,rtol=0.)
    np.testing.assert_allclose(proof["advantage"],advantage[first],atol=2e-6,rtol=0.)
    base=FieldNet().eval()
    base.load_state_dict(torch.load(RUN/"F87-B/final.pt",map_location="cpu",weights_only=True))
    with torch.inference_mode():
        old=physical_batch(base,probes,"cpu").numpy()
    gpu_diff=np.abs(old-proof["old"])
    if not recheck:
        np.testing.assert_allclose(old,proof["old"],atol=1e-5,rtol=0.)
    np.testing.assert_allclose(old,proof["behavior"],atol=1e-5,rtol=0.)
    candidate=deepcopy(base)
    placebo=deepcopy(base)
    full_pg=[torch.zeros_like(p) for p in candidate.parameters()]
    first_grad=None
    for start in range(0,len(order),8):
        ix=order[start:start+8]
        points=[items[i][0] for i in ix]
        moves=torch.tensor([items[i][1] for i in ix])
        adv=torch.from_numpy(advantage[ix])
        p=physical_batch(candidate,points,"cpu")
        log=p.clamp_min(1e-12).log()
        objective=-(log[torch.arange(len(ix)),moves]*adv).sum()/len(items)
        gs=torch.autograd.grad(objective,tuple(candidate.parameters()),retain_graph=True)
        for sums,g in zip(full_pg,gs):
            sums.add_(g)
        if start==0:
            first_grad=float(torch.linalg.vector_norm(gs[-2]))
        (objective+.003*(p*log).sum()/len(items)).backward()
        pp=physical_batch(placebo,points,"cpu")
        (.003*(pp*pp.clamp_min(1e-12).log()).sum()/len(items)).backward()
    for model in (candidate,placebo):
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        torch.optim.AdamW(model.parameters(),lr=.00015).step()
    with torch.inference_mode():
        full=physical_batch(candidate,probes,"cpu").numpy()
        ent=physical_batch(placebo,probes,"cpu").numpy()
    result=dict(episodes=8,commands=sum(r["steps"] for r in group),retained=len(items),reward_gradient_full_norm=float(
        torch.cat([g.flatten() for g in full_pg]).norm()), first_subbatch_output_reward_norm=first_grad,
        saved_subbatch_output_reward_norm=float(proof["first_grad"]),cpu_full_vs_entropy_only=float(abs(full-ent).max()),
        cpu_full_vs_saved_gpu=float(abs(full-proof["new"]).max()),recorded_gpu_delta=float(abs(proof["new"]-proof["old"]).max()),
        cpu_full_delta=float(abs(full-old).max()),cpu_entropy_only_delta=float(abs(ent-old).max()),probe_outcomes=[r["status"] for r in group],
        old_cpu_vs_cuda_max=float(gpu_diff.max()),old_cpu_vs_cuda_over_1e5=int((gpu_diff>1e-5).sum()),
        old_cpu_vs_behavior_max=float(abs(old-proof["behavior"]).max()))
    with (HERE/("V87-PG-R1.json" if recheck else "V87-PG.json")).open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
    assert result["reward_gradient_full_norm"]>0 and result["cpu_full_vs_entropy_only"]>1e-7
    assert np.isclose(first_grad,float(proof["first_grad"]),rtol=1e-3,atol=1e-6)


if __name__=="__main__":
    main(sys.argv[1:]==["--r1"])
