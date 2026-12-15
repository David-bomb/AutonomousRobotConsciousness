"""Перенос результатов замены команды в полные успешные ленты дополнительного train."""
from collections import Counter,defaultdict
import torch
import numpy as np
from pathlib import Path
import gzip
import json
from protocol import HERE,digest,course,read
from service_leaf_training import policy
from service_postskills48 import source,verified,SOURCE,OUT as BANK
from policy_impl import batch,encode

OUT=HERE/"skilltapes48"
MODES=("reward","close")

def select(mode):
    rows,tapes=source()
    z,(a,b,r),_=verified()
    q=z["q"]
    gaps=q.max(1,keepdim=True).values-q
    good=[]
    missed=[]
    for i,(row,t) in enumerate(zip(rows,tapes,strict=True)):
        if t["success"]:
            good.append((i,row,t,-1))
            continue
        idx=torch.where(z["index"]==i)[0]
        assert torch.equal(z["step"][idx],torch.arange(len(idx)))
        pos=torch.nonzero(r[idx]>0).tolist()
        if not pos:
            missed.append(i)
            continue
        def key(pair):
            j,c=pair
            outcome=float(r[idx[j],c])
            distance=-float(gaps[idx[j],c])
            return (outcome,distance,-j,-c)if mode=="reward"else(distance,outcome,-j,-c)
        j,c=max(pos,key=key)
        rec=json.loads(gzip.decompress((BANK/f"{i:04d}.json.gz").read_bytes()))
        changes=[v for u,d,v in rec["records"]if j==u and c==d]
        assert len(changes)==1
        chosen=changes[0]
        assert chosen["success"] and chosen["name"]==row["name"]==t["name"]
        assert chosen["commands"].startswith(t["commands"][:j]+str(c))
        good.append((i,row,chosen,j))
    assert len(good)==228+read(BANK/"result.json")["counts"]["rescue_parents"]
    assert len(good)+len(missed)==1000
    return good,missed

def verify(mode):
    path=OUT/mode
    receipt=read(path/"result.json")
    assert receipt["registration"]==digest(path/"registration.json") and read(path/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    assert digest(path/"selected.json")==receipt["selected"] and digest(path/"views.npz")==receipt["features"]
    with np.load(path/"views.npz",allow_pickle=False) as t:return {k:torch.from_numpy(t[k]) for k in t.files}

@torch.inference_mode()
def compile_views(mode):
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    path=OUT/mode
    course.register(path/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),baseline=digest(BANK/"result.json"),
        bank_code=digest(HERE/"service_postskills48.py"),train=digest(HERE/"service-skills-v1/train.json"),mode=mode,
        design="Every original success and one successful single substitution for each other solvable training map. Choose by highest actual reward or by smallest original score gap, then by the other metric and earliest occurrence. Recheck each full episode and all greedy labels. Obtain only ordinary Navigator features. Report repeated observations requiring contradictory targets. No validation or parameter updates."))
    good,missed=select(mode)
    course.register(path/"selected.json",dict(records=[dict(parent=i,task=row["task_id"],ride=t,change=j)for i,row,t,j in good],missed=missed))
    net=policy(actor,"cpu")
    inputs=[]
    info=[]
    counts=Counter()
    for i,row,t,change in good:
        if (HERE/"verified-target.json").exists():return
        ride=course.CourseRide(row)
        counts["tapes"+str(int(change>=0))]+=1
        seen={}
        repeated=False
        visible=False
        for j,c in enumerate(t["commands"]):
            view=ride.view()
            repeated|=view in seen and seen[view]!=int(c)
            seen[view]=int(c)
            inputs.append(encode(view))
            now=any("F" in line or "R" in line for line in view.window)
            visible|=now
            info.append((i,j,int(c),int(j==change),int(change>=0),row["group"],row["band"],int(visible),int(now),t["actual_return"]))
            assert ride.step(int(c))[1]==(j+1==t["steps"])
        counts["conflicting_tapes"]+=int(repeated)
        assert ride.record()==t
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    q=torch.cat([net(*batch(inputs[j:j+32],"cpu")) for j in range(0,len(inputs),32)])
    hook.remove()
    x=torch.cat(captured)
    values=np.array(info)
    arrays={k:values[:,i].astype(np.int64 if k!="reward" else np.float32)for i,k in enumerate(("index","step","action","change","amount","group","band","seen","near","reward"))}
    diff=q.argmax(1).numpy()!=arrays["action"]
    assert np.array_equal(diff,arrays["change"]>0)
    assert counts["tapes0"]==228 and counts["tapes1"]==diff.sum()
    arrays.update(q=q.numpy(),head=x.numpy())
    assert np.array_equal(arrays["near"].astype(bool),arrays["head"][:,552:615].reshape(-1,9,7)[:,:,5:].sum((1,2))>0)
    dest=path/"views.npz"
    if not dest.exists():
        tmp=path/"views-temp.npz"
        np.savez(tmp,**arrays)
        tmp.replace(dest)
    with np.load(dest,allow_pickle=False)as data:
        assert all(np.array_equal(data[k],v)for k,v in arrays.items())
    counts.update(steps=len(q),sites=int(diff.sum()),tapes=len(good),missed=len(missed),
        first=int((diff&(arrays["step"]==0)).sum()),before=int((diff&(arrays["seen"]==0)).sum()),
        near=int((diff&(arrays["near"]==1)).sum()),mandatory=int((diff&(arrays["group"]<4)).sum()))
    gap=q.max(1).values-q[torch.arange(len(q)),torch.as_tensor(arrays["action"])]
    course.register(path/"result.json",dict(registration=digest(path/"registration.json"),selected=digest(path/"selected.json"),counts=counts,
        quantiles=torch.quantile(gap[torch.as_tensor(diff)],torch.tensor([0.,.25,.5,.75,1.])).tolist(),features=digest(dest)))
    verify(mode)
    print(mode,counts,flush=True)

if __name__=="__main__":
    torch.set_num_threads(1)
    for mode in MODES:
        if (HERE/"verified-target.json").exists():break
        compile_views(mode)
    if not (HERE/"verified-target.json").exists():
        pairs=[read(OUT/k/"selected.json")["records"]for k in MODES]
        assert all(a["task"]==b["task"]for a,b in zip(*pairs,strict=True))
        course.register(OUT/"result.json",dict(code=digest(Path(__file__)),sources={k:digest(OUT/k/"result.json")for k in MODES},
            different=sum(a["ride"]!=b["ride"]for a,b in zip(*pairs,strict=True))))
