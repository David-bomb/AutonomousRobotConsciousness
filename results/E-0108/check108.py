"""Verify the entire new chain on read-back. Reexecute only recorded actions, never fit."""
from collections import Counter
import json
import random
from pathlib import Path
import sys
import math
from core108 import (I,F,D,BR,STEPS,ARMS,DEV,MARK,ARCH,SEED,MAN,engine,read,digest,sha,pack,pinned,check,normalize,
    Store,bind,decode,parts,config,fingerprint)
from train108 import TR,registration,LABELS
from history108 import block

def archived(tag):
    return [json.loads(x) for x in pinned(BR[tag]/"groups.jsonl").read_bytes().splitlines()]

def pairing(left,right):
    n=min(len(left),len(right))
    changes={}
    for k in ("task","kind","rides","commands","updates","mean_loss","max_grad","wins","varying"):
        ix=[i+1 for i,(l,r) in enumerate(zip(left,right)) if l[k]!=r[k]]
        changes[k]=dict(different=len(ix),first=ix[0] if ix else None)
    a,b=left[n-1],right[n-1]
    return dict(compared_groups=n,full_groups=[len(left),len(right)],commands_at_n=[a["commands"],b["commands"]],
                updates_at_n=[a["updates"],b["updates"]],changes=changes)

def verify_run(e,label):
    root=I/"runs"/label
    tag,arm=label.split("-")
    item=MAN["parents"][tag][arm]
    check(read(root/"run.json")==dict(label=label,registration=digest(TR),donor=item),"Binding")
    log=Store(root/"generations",label,digest(TR),STEPS[tag])
    last=log.recover()
    check(not log.rejected and read(root/"closed.json")==dict(key=last.key,registration=digest(TR),end=last.end),"Not closed")
    q=e.schedule(e.pools,SEED)
    rng=random.Random(SEED+1)
    g=c=0
    stats=Counter()
    allrows=[]
    old=archived(tag)
    points={}
    for j,f in enumerate(log.frames):
        r=f.receipt
        b=r["budget"]
        q.begin_block(config(tag,arm,b))
        st=decode((f.folder/"state.pt").read_bytes(),r)
        rows=[json.loads(line) for line in (f.folder/"groups.jsonl").read_bytes().splitlines()]
        optim=st["adam"]
        check(len(optim["param_groups"])==1 and optim["param_groups"][0]["lr"]==.000025,"Optimizer settings")
        if not j:
            check(not rows and not optim["state"] and fingerprint(dict(st["net"]))==item["tensors"],"Parent state")
            init=dict(key=f.key,components=r["parts"],file=r["file"])
        else:
            counts,c=block(e,q,rng,g,rows,c,True)
            check(len(rows)==16 or c>=b,"Spurious flush")
            stats.update(counts)
            g+=len(rows)
            allrows.extend(rows)
            fit=rows[-1]["fit"]
            norms=fit["norms"]
            rewards=[[v["actual_return"] for v in x["rides"]] for x in rows]
            nonzero=sum(a!=0 for x,v in zip(rows,rewards) for a in e.obj.advantages(v,"grpo",x["task"],{}))
            check(len(rows)==fit["groups"] and len(norms)==2*len(rows) and max(norms)==rows[-1]["max_grad"] and
                all(0<=v and math.isfinite(v) for v in norms) and fit["nonzero_advantages"]==nonzero,"Batch statistics")
            stats.update(blocks=1,positive_norms=sum(x>0 for x in norms),zero_norms=sum(x==0 for x in norms),nonzero_advantages=nonzero)
            check(len(optim["state"])==10 and all(int(v["step"])==2*g for v in optim["state"].values()),"Adam steps")
            check(all(e.torch.isfinite(t).all().item() for t in list(st["net"].values())+
                      [t for v in optim["state"].values() for t in v.values()]),"NaN")
        check(f.end==dict(groups=g,commands=c,updates=2*g) and fingerprint(normalize(q))==r["parts"]["queue"]
              and st["rng"]["shuffle"]==rng.getstate() and st["history"]=={},"Ledger")
        if not r["closed"]:continue
        oldinfo=MAN["runs"][tag]["snapshots"][str(b)]
        hist=old[:oldinfo["groups"]]
        ref=e.torch.load(pinned(BR[tag]/str(b)/"weights.pt"),map_location="cpu",weights_only=True)["state"]
        exact=all(e.torch.equal(v,ref[k]) for k,v in st["net"].items())
        entry=dict(key=f.key,state=r["file"],path=f.folder.relative_to(I).as_posix(),parts=r["parts"],end=f.end,prefix=r["prefix"],
                   stats=dict(stats),vs_archive=pairing(hist,allrows),same_tensor_as_archive=exact,
                   max_abs_delta=max((t-ref[k]).abs().max().item() for k,t in st["net"].items()))
        if oldinfo["state"]:
            from archive108 import old_state
            s=old_state(pinned(D/oldinfo["state"]["file"]))
            entry["same_legacy_state_fields"]=dict(adam=fingerprint(s["adam"])==r["parts"]["adam"],
                shuffle=s["rng"]==st["rng"]["shuffle"],queue=normalize(s["schedule"])==st["queue"],
                cpu=e.torch.equal(s["cpu"],st["rng"]["cpu"]),cuda=e.torch.equal(s["cuda"],st["rng"]["gpu"]))
        points[str(b)]=entry
        print(label,b,g,c,stats["positive_norms"],exact,entry["vs_archive"]["changes"]["rides"],flush=True)
    check(list(map(int,points))==STEPS[tag],"Checkpoints")
    return dict(label=label,registration=digest(TR),source=digest(Path(__file__)),initial=init,points=points)

def main():
    e=engine(False)
    check(TR.read_bytes()==pack(registration()),"Plan")
    for label in sys.argv[1:] or LABELS:
        check(label in LABELS,"Name")
        path=I/"verified"/(label+".json")
        result=verify_run(e,label)
        bind(path,result)

if __name__=="__main__":main()
