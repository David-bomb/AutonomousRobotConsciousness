"""U01d/U01s. Full simulator stocks are labels in these training branches only."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
import argparse
import hashlib
import json

from common import (J01,RUNS,BlindView,Encoder,MOVES,Status,append,bank,environment,
                    initial,np,output,sha,torch,write)
from policy_impl import UPPER, context
from route_base import geometry


def collect(job):
    out,i,row,trip=job
    torch.set_num_threads(1)
    env=environment(row)
    geos=lru_cache(maxsize=3)(geometry)
    net=initial().eval() if trip is None else None
    enc=Encoder(net) if net is not None else None
    inputs,targets,seq=[],[],[]
    while env.status is Status.RUNNING:
        view=BlindView.observe(env.view)
        if env.steps%3==0 and env.steps<180:
            inputs.append(context(view,geos))
            targets.append((env.fuel,2*env.health-env.steps%2))
        if trip is None:
            _,base,_=enc.encode(view)
            a=int(base.max(axis=-1).argmax())
        else:
            a=int(trip["moves"][env.steps])
        seq.append(str(a))
        env.step(MOVES[a])
    if trip is not None and ("".join(seq)!=trip["moves"] or len(seq)!=trip["steps"]
                             or env.status.name!=trip["status"]):
        raise ValueError("J01t replay length changed")
    np.savez_compressed(out/f"case-{i:04}.npz",obs=np.stack(inputs),hours=np.asarray(targets,np.int16))
    write(out/f"case-{i:04}.json",dict(name=row["name"],family=row["family"],
        source="I02" if trip is None else "J01t",status=env.status.name,
        moves="".join(seq),observations=len(inputs)))
    return len(inputs)


def labels(out):
    pool={r["name"]:r for r in bank("train")}
    shards=sorted(J01.glob("shard-*.json"))
    digest=hashlib.sha256(b"".join(bytes.fromhex(sha(p)) for p in shards)).hexdigest()
    if digest!="fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3":
        raise ValueError("J01t changed")
    trips=[r for p in shards for r in json.loads(p.read_bytes())]
    sample=environment(pool[trips[0]["name"]]).view
    views=[BlindView.observe(replace(sample,fuel=f,health=h)) for f,h in ((3,2),(80,70))]
    net=initial().eval()
    net.strength.fill_(1)
    pairs=[Encoder(net).encode(v) for v in views]
    equal=all(np.array_equal(a,b) for a,b in zip(*pairs))
    with torch.no_grad():
        decisions=[net(*(torch.from_numpy(a) for a in p)) for p in pairs]
    same=bool(torch.equal(*decisions))
    write(out/"teacher-boundary.json",dict(equal_inputs=equal,equal_logits=same,hypothetical_labels=[[3,4],[80,139]],moves=0))
    if not equal or not same: raise ValueError("stock leakage in actor")

    used={r["name"] for r in trips}
    hold=set()
    extra=[]
    rng=np.random.default_rng(30002)
    for family in sorted({r["family"] for r in trips}):
        names=[r["name"] for r in trips if r["family"]==family]
        names.sort(key=lambda s:hashlib.sha256(("30001/"+s).encode()).hexdigest())
        hold.update(names[:10])
        rem=[name for name,r in pool.items() if r["family"]==family and name not in used]
        extra.extend(rem[i] for i in rng.choice(len(rem),size=20,replace=False))
    schedule=[(r["name"],r) for r in trips]+[(name,None) for name in extra]
    write(out/"split.json",dict(held=sorted(hold),extra=extra,source=digest,
          cases=[name for name,_ in schedule]))
    jobs=[(out,i,pool[name],traj) for i,(name,traj) in enumerate(schedule)]
    with ProcessPoolExecutor(max_workers=4) as executor:
        n=sum(executor.map(collect,jobs,chunksize=4))
    write(out/"ready.json",dict(maps=len(schedule),trajectories=len(trips),
        native_extra=len(extra),held=len(hold),observations=n))


def calibration(logits,labels,upper):
    probs=logits.softmax(-1)
    lower=torch.cat((upper.new_zeros(1),upper[:-1]))+1
    expect=(probs*(upper+lower)/2).sum(-1)
    index=torch.bucketize(labels.contiguous(),upper)
    ce=torch.nn.functional.cross_entropy(logits.reshape(-1,len(upper)),index.reshape(-1))
    scores={}
    for cutoff in (10,25,50):
        survive=((upper-cutoff+1)/(upper-lower+1)).clamp(0,1)
        prob=(probs*survive).sum(-1)
        scores[str(cutoff)]=((prob-(labels>=cutoff).float()).square().mean(0)).cpu().tolist()
    return dict(logloss=float(ce),loss_by_resource=[float(torch.nn.functional.cross_entropy(logits[:,k],index[:,k])) for k in range(2)],mae=(expect-labels).abs().mean(0).cpu().tolist(),brier=scores)


def fit(out):
    source=RUNS/"U01d"
    if not (source/"ready.json").is_file(): raise ValueError("missing labels")
    split=json.loads((source/"split.json").read_bytes()); hold=set(split["held"])
    xx=[[],[]]; yy=[[],[]]
    for i,name in enumerate(split["cases"]):
        with np.load(source/f"case-{i:04}.npz") as data:
            group=int(name in hold)
            xx[group].append(data["obs"]); yy[group].append(data["hours"])
    x,hx=[torch.from_numpy(np.concatenate(a)).float().cuda() for a in xx]
    y,hy=[torch.from_numpy(np.concatenate(a)).float().cuda() for a in yy]
    net=initial().cuda(); opt=torch.optim.AdamW(net.stock.parameters(),lr=.001)
    targets=torch.bucketize(y.contiguous(),net.upper)
    frequency=torch.stack([torch.bincount(targets[:,k],minlength=len(UPPER)) for k in range(2)]).float()+1
    net.marginal.copy_(frequency/frequency.sum(-1,keepdim=True))
    rng=np.random.default_rng(30003)
    best=float("inf")
    with torch.no_grad():
        append(out/"calibration.jsonl",dict(epoch=0,
            **calibration(net.marginal.log().expand(len(hy),-1,-1),hy,net.upper)))
    for epoch in range(1,21):
        for selected in np.array_split(rng.permutation(len(y)),(len(y)+255)//256):
            logits=net.stock_logits(x[selected])
            loss=torch.nn.functional.cross_entropy(logits.reshape(-1,len(UPPER)),targets[selected].reshape(-1))
            opt.zero_grad();loss.backward();opt.step()
        if epoch in (5,10,20):
            with torch.no_grad():
                scores=calibration(net.stock_logits(hx),hy,net.upper)
            append(out/"calibration.jsonl",dict(epoch=epoch,**scores))
            p=out/f"epoch-{epoch:02}.pt";torch.save(net.state_dict(),p)
            if scores["logloss"]<best:
                best=scores["logloss"];(out/"frozen.pt").write_bytes(p.read_bytes())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",choices=("U01d","U01s"))
    tag=p.parse_args().run
    (labels if tag=="U01d" else fit)(output(tag))
