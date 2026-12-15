"""Общие обучающие строки и численная проверка первого шага акторов на CPU."""
import copy
import hashlib
import sys
import time
import numpy as np
from lock91 import BR,HERE,get,rows,sha,write

sys.path.insert(0,str(BR))
from policy_impl import Actor,mlp,torch
from torch.nn.functional import cross_entropy


def main():
    before=time.perf_counter()
    torch.set_num_threads(1)
    directory=BR/"runs/EX-OFF"
    source=BR/"runs/EX-BUF"
    expected=get(directory/"summary.json")
    sets=get(BR/"runs/EX-LOCK/split.json")
    rows_by_name={r["name"]:r for r in rows(source/"decoded.jsonl")}
    support=np.array(get(source/"summary.json")["support"])
    count=0;offset=0
    xx=[];indices=[];slots=[];allowed=[]
    for name in sorted(sets["fit"]):
        if name not in rows_by_name:
            continue
        p=source/"maps"/(name+".npz")
        assert sha(p)==rows_by_name[name]["sha256"]
        with np.load(p) as data:
            t=data["transitions"]
            ids=t[:,0]
            bucket=data["bucket"][ids]
            pair=data["pair"][ids]
            valid=np.all(support[bucket],axis=1)&(pair[:,0]!=pair[:,1])
            xx.append(data["x"]);indices.append(ids+offset);slots.append(t[:,2])
            allowed.append(np.flatnonzero(valid)+count)
            offset+=len(data["x"]);count+=len(ids)
    x=np.concatenate(xx);sid=np.concatenate(indices);act=np.concatenate(slots);dec=np.concatenate(allowed)
    assert (count,len(x),len(dec))==(expected["transitions"],expected["distinct_inputs"],expected["decisions"])
    digests={}
    for seed,epochs in ((91003,16000),(91004,6000)):
        digest=hashlib.sha256();rng=np.random.default_rng(seed)
        for u in range(epochs):
            sample=rng.integers(count if seed==91003 else len(dec),size=512)
            if seed==91004:
                sample=dec[sample]
                if u==0:
                    first=sample.copy()
            digest.update(sample.tobytes())
        digests[seed]=digest.hexdigest()
    assert digests[91003]==expected["critic_draws"] and digests[91004]==expected["shared_actor_draws"]
    initial=torch.load(directory/"initial.pt",map_location="cpu",weights_only=True)
    critic=torch.load(directory/"critics.pt",map_location="cpu",weights_only=True)
    frozen=[]
    for key in ("T1","T2","V"):
        m=mlp(1 if key=="V" else 2).eval()
        m.load_state_dict(critic[key])
        frozen.append(m)
    batch=torch.from_numpy(x[sid[first]]);actions=torch.from_numpy(act[first]).long()
    idx=torch.arange(len(first))
    with torch.inference_mode():
        av=torch.minimum(frozen[0](batch)[idx,actions],frozen[1](batch)[idx,actions])-frozen[2](batch).flatten()
        weight=(3*av).exp().clamp_max(20.)
    policy=Actor();policy.load_state_dict(initial["head"])
    models=[copy.deepcopy(policy) for _ in range(3)]
    result=[]
    for m,method in zip(models,("bc","unit","iql"),strict=True):
        opt=torch.optim.Adam(m.parameters(),lr=0.001)
        costs=cross_entropy(m(batch),actions,reduction="none")
        if method=="unit":
            costs=costs*torch.ones_like(costs)
        elif method=="iql":
            costs=costs*weight.clone()
        loss=costs.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
        opt.step()
        result.append(float(loss.detach()))
    assert all(torch.equal(a,b) for a,b in zip(models[0].parameters(),models[1].parameters(),strict=True))
    with torch.inference_mode():
        delta=float((models[2](batch).softmax(-1)-models[0](batch).softmax(-1)).abs().max())
    logged=rows(directory/"extraction.jsonl")[0]
    unit=expected["unit_step"]
    errs=dict(bc=abs(result[0]-logged["BC"]),iql=abs(result[2]-logged["IQL"]),
              dp=abs(delta-unit["weighted_probability_delta"]),low=abs(float(weight.min())-unit["min_weight"]),
              high=abs(float(weight.max())-unit["max_weight"]))
    match=all(v<=(1e-4 if k in ("low","high") else 5e-5) for k,v in errs.items())
    report=dict(matches=match,errors=errs,loss_bc=result[0],loss_iql=result[2],weighted_probability_delta=delta,
                weight_span=[float(weight.min()),float(weight.max())],unit_step_bitwise=True,
                draws=digests,transitions=count,states=len(x),decisions=len(dec),seconds=time.perf_counter()-before)
    write(HERE/"RV91-Coff.json",report)
    print(report)
    assert match
if __name__=="__main__":
    main()

