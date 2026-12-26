"""Learn action preferences from episode return differences at the same physical prefix."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from trips import HERE, Environment, Level, MOVES, Status, banks, clone, pair, torch, np
from scorer import Head, features
from torch.nn import functional as F

def snapshots(source, limit, output):
    rows = {r["geometry"]:r for r in banks("fit")}
    records = [json.loads(s) for s in source.read_bytes().splitlines()][:limit]
    X, Y, L, ids, own, states = [],[],[],[],[],[]
    tally = Counter()
    for rec in records:
        row = rows[rec["geometry"]]
        level=Level.parse("\n".join((row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"])))
        env=Environment(level,health_period=2)
        hist=(None,None)
        branches={s["step"]:s for s in rec["branches"]}
        for step, move in enumerate(rec["baseline"]["actions"]):
            v=env.view
            if step in branches:
                sample=branches[step]
                assert sample["own"]==int(move)
                x, legal=features(v,hist,int(move))
                returns=np.zeros((8,2),np.float32)
                assert {str(i) for i in np.flatnonzero(legal)}==set(sample["outcomes"])
                for a,(status,handover,actions) in sample["outcomes"].items():
                    assert actions[0]==a
                    actual=clone(env)
                    for action in actions:
                        actual.step(MOVES[int(action)])
                    assert actual.status.name==status
                    returns[int(a)]=(status=="SUCCESS",handover is not None)
                X.append(x)
                L.append(legal)
                Y.append(returns)
                ids.append(row["geometry"])
                own.append(int(move))
                states.append([v.fuel,v.health,v.fuel_distance,v.repair_distance,step])
                if np.ptp(returns[legal,0]):
                    tally["contrast"]+=1
            env.step(MOVES[int(move)])
            hist=pair(v)
        assert env.status.name==rec["baseline"]["status"]
        tally[env.status.name]+=1
    with open(output,"wb") as f:
        np.savez_compressed(f,x=np.stack(X),legal=np.stack(L),y=np.stack(Y),geom=ids,own=own,states=states)
    summary=dict(n=len(records),samples=len(own),outcomes=dict(tally),
                 source=source.name, prefix_sha256=hashlib.sha256(("\n".join(json.dumps(r,sort_keys=True) for r in records)).encode()).hexdigest(),
                 feature_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix(".json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

def fit(cache, output):
    data=np.load(cache,allow_pickle=False)
    x=torch.from_numpy(data["x"])
    y=torch.from_numpy(data["y"])
    legal=torch.from_numpy(data["legal"])
    own=torch.from_numpy(data["own"])
    # The per-state mean is unnecessary for paired action ranking. Normalize each
    # prefix contribution by number of comparisons and each geometry by its opportunities.
    n=len(x)
    qtarget=y[:,:,0]+.12*y[:,:,1]
    diffs=qtarget[:,:,None]-qtarget[:,None,:]
    mask=legal[:,:,None]&legal[:,None,:]
    pos=(diffs>.04)&mask
    incumbent=torch.nn.functional.one_hot(own,8).bool()
    # Tie outcomes support minimal intervention; successes that survive every
    # one-step deviation should not overwhelm actual discriminating outcomes.
    ties=incumbent[:,:,None]&mask&(diffs.abs()<.04)&(~incumbent[:,None,:])
    weight=(torch.abs(diffs)*pos+0.040*ties)
    nc=Counter(str(g) for g in data["geom"])
    gw=torch.tensor([1/(nc[str(g)]**.35) for g in data["geom"]],dtype=torch.float32)
    weight=weight * gw[:,None,None] / torch.clamp((pos+ties).sum((1,2)),min=1)[:,None,None].sqrt()
    metadata={}
    for hidden in (0,16):
        torch.manual_seed(580061+hidden)
        net=Head(x.shape[2],hidden)
        torch.nn.init.zeros_(net.utility.weight)
        torch.nn.init.zeros_(net.utility.bias)
        if hidden:
            torch.nn.init.zeros_(net.mlp[-1].weight)
            torch.nn.init.zeros_(net.mlp[-1].bias)
        optimizer=torch.optim.AdamW(net.parameters(),lr=.013 if not hidden else .004,weight_decay=.035)
        for epoch in range(60 if not hidden else 55):
            logits=net(x)
            delta=logits[:,:,None]-logits[:,None,:]
            loss=(F.softplus(-delta)*weight).sum()/weight.sum()
            reg=.012*net.utility.weight.square().sum()
            if hidden:
                reg=reg+.0012*sum(p.square().sum() for p in net.mlp.parameters())
            optimizer.zero_grad()
            (loss+reg).backward()
            optimizer.step()
        path=output.with_name(output.name+("-linear.pt" if hidden==0 else "-small.pt"))
        net.eval().requires_grad_(False)
        torch.save(dict(dim=x.shape[2],hidden=hidden,state=net.state_dict(),threshold=.70,
                        cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest()),path)
        choices=net(x).masked_fill(~legal,-1.e9).argmax(1)
        out=y[torch.arange(n),choices,0]-y[torch.arange(n),own,0]
        metadata[path.name]=dict(loss=loss.item(),gains=int((out>0).sum()),losses=int((out<0).sum()),
                                 intervention=int((choices!=own).sum()),hash=hashlib.sha256(path.read_bytes()).hexdigest())
    output.with_suffix(".json").write_text(json.dumps(metadata,indent=2))
    print(metadata,flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("limit",type=int)
    ap.add_argument("tag")
    args=ap.parse_args()
    src=HERE/"branches.jsonl"
    cache=HERE/(args.tag+"-features.npz")
    snapshots(src,args.limit,cache)
    fit(cache,HERE/args.tag)
