"""Сопоставить одну замену и всю поездку при одних и тех же новых весах. Только train."""
from pathlib import Path
import sys
import torch
from collections import Counter
from protocol import HERE,digest,read,SEED,course
from service_postcredit48_v2 import load,SOURCE,BANK
from service_radial47 import policy,state
from service_post48 import rows_of,mask
from retry_candidates import rides
from frontier_data import FOLDER

OUT=HERE/"sequence48"
TAGS=("bias48b","wake48","cem48")
def pick(name):
    assert name in TAGS
    src=HERE/name
    p=read(src/"screening.json")["picks"]
    if name=="bias48b":
        return [max((k for k in p if k.startswith(a)),key=lambda k:p[k]["score"]) for a in ("donors","axes","compass")]
    if name=="wake48":
        return [max([k for k in p if k.startswith(a)],key=lambda k:int(k[len(a):]))for a in ("all","kind","move") if any(k.startswith(a)for k in p)]
    return [max((k for k in p if k.startswith(a)),key=lambda k:p[k]["fit"])for a in ("joint","turn","angle")]

def expected(net,z,a,reward):
    q=net.head(z["head"])
    new=q.argmax(1)
    n=len(a)
    original=torch.zeros(960)
    original.scatter_add_(0,z["index"],reward[torch.arange(n),a])
    first=torch.full((960,),n,dtype=torch.long)
    first.scatter_reduce_(0,z["index"],torch.where(new!=a,torch.arange(n),n),reduce="amin")
    safe=first.clamp(max=n-1)
    alt=reward[safe,new[safe]]
    measured=torch.from_numpy(mask({k:v.numpy()for k,v in z.items() if k in ("q","step","action")}))
    known=(first==n)|measured[safe,new[safe]]
    steps=torch.where(first<n,z["step"][safe],-1)
    return torch.where(first<n,alt,original),original,steps,new[safe],known

@torch.inference_mode()
def main(name):
    assert name in TAGS
    torch.set_num_threads(1)
    src=HERE/name
    dst=OUT/name
    tags=pick(name)
    weights={k:digest(src/k/"0/weights.pt")for k in tags}
    course.register(dst/"registration.json",dict(code=digest(Path(__file__)),actor=digest(SOURCE/"weights.pt"),source=name,
        train=digest(FOLDER/"train.json"),measured=digest(BANK/"0/result.json"),screening=digest(src/"screening.json"),
        collect=digest(HERE/"retry_candidates.py"),seed=SEED,weights=weights,
        design="Frozen CPU diagnostic on the same native train maps. Select by training first-change estimate only. Compare full new rollouts to estimate, report first disagreement, gains, losses and unresolved alternatives separately. No updates, no assessment data."))
    original,rows,tapes,_=rows_of(0)
    z,(a,b,reward)=load()
    prev=state(SOURCE)
    stats={}
    for tag in tags:
        net=policy(src/tag/"0/weights.pt","cpu")
        assert digest(src/tag/"0/weights.pt")==weights[tag]
        assert all(torch.equal(net.state_dict()[k],v)for k,v in prev.items() if k.startswith("layers."))
        proxy,ref,step,cmd,known=expected(net,z,a,reward)
        assert int((ref>0).sum())==373 and len(proxy)==len(rows)==960
        part=dst/tag
        hashes={}
        group={k:Counter()for k in ("total","fit","remaining")}
        for start in range(0,960,20):
            if (HERE/"verified-target.json").exists():return
            path=part/f"{start:04d}.json"
            if not path.exists():course.register(path,rides(net,rows[start:start+20],0.,SEED))
            hashes[path.name]=digest(path)
            for i,t in enumerate(read(path),start):
                p=tapes[i]
                assert t["name"]==p["name"]==rows[i]["name"]
                assert t["success"]==(t["status"]=="SUCCESS") and len(t["commands"])==t["steps"]
                j=next((k for k,(u,v)in enumerate(zip(t["commands"],p["commands"]))if u!=v),-1)
                exact=(j==int(step[i])) and (j<0 or int(t["commands"][j])==int(cmd[i]))
                if j<0:assert t==p
                pr=int(proxy[i]>0)
                base=int(ref[i]>0)
                new=t["success"]
                ct=dict(n=1,actual=new,proxy=pr,prior=base,added=(1-base)*new,lost=base*(1-new),changed=int(j>=0),
                        predicted_change=int(step[i]>=0),mismatch=int(not exact),unknown=int(not known[i]),
                        predicted_added=(1-base)*pr,predicted_lost=base*(1-pr),
                        retained_added=(1-base)*pr*new,extra_added=(1-base)*(1-pr)*new,
                        false_pos=pr*(1-new),false_neg=(1-pr)*new,commands=t["steps"])
                for key in ("total","remaining" if i%5==0 else "fit"):group[key].update(ct)
            if start%200==0:print(name,tag,start,group["total"]["actual"],flush=True)
        assert group["total"]["n"]==960
        course.register(part/"result.json",dict(registration=digest(dst/"registration.json"),files=hashes,counts=group))
        stats[tag]=dict(counts=group,receipt=digest(part/"result.json"))
        print(tag,dict(group["total"]),flush=True)
    course.register(dst/"result.json",dict(registration=digest(dst/"registration.json"),results=stats))

if __name__=="__main__":main(sys.argv[1])
