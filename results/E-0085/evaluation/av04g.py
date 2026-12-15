import sys
import time
from pathlib import Path
import numpy as np
from audit85 import BR,HERE,rows,sha,write,get
sys.path.insert(0,str(BR))
from addressed85 import Sequence
import torch

def main():
    before=time.perf_counter()
    torch.set_num_threads(1)
    folder=BR/"runs/AP02t";truth=rows(folder/"tune.jsonl")
    models={}
    for u in (1200,2400,3600):
        m=Sequence().eval();p=folder/f"route-{u}.pt"
        assert sha(p)==next(r["sha"] for r in truth if r["update"]==u)
        m.load_state_dict(torch.load(p,weights_only=True,map_location="cpu"))
        models[u]=m
    entries=[r for r in rows(BR/"runs/AP01t/index.jsonl") if r["role"]=="tune"]
    assert len(entries)==400
    names=[];groups=[];a={k:[] for k in ("local","overview","scalar","target","moves")}
    for i,r in enumerate(entries):
        p=BR/"runs/AP01t"/r["file"]
        assert sha(p)==r["sha"]
        with np.load(p) as data:
            slots=data["slot"]
            for key,vals in a.items():
                vals.append(data[key][slots] if key in ("local","overview","scalar") else data[key])
            groups.extend([i]*len(slots));names.append(r["name"])
    values={k:torch.from_numpy(np.concatenate(v)) for k,v in a.items()}
    groups=np.array(groups);counts=np.bincount(groups);scores={}
    with torch.inference_mode():
        for u,model in models.items():
            totals=np.zeros(len(entries))
            for ix in torch.arange(len(groups)).split(128):
                mix,step=model(*(values[k][ix] for k in ("local","overview","scalar","target")))
                cmds=values["moves"][ix].long()
                numerator=mix.double().log_softmax(1)
                logp=step.double().log_softmax(-1)
                for pos in range(cmds.shape[1]):
                    valid=cmds[:,pos]>=0
                    select=cmds[:,pos].clamp_min(0)[:,None,None].expand(-1,4,1)
                    numerator+=logp[:,:,pos,:].gather(2,select).squeeze(2)*valid[:,None]
                ll=numerator.logsumexp(1)/(cmds>=0).sum(1)
                np.add.at(totals,groups[ix],-ll.numpy())
            scores[u]=float((totals/counts).mean())
    errors={r["update"]:abs(r["nll"]-scores[r["update"]]) for r in truth}
    selection=min(scores,key=lambda u:(scores[u],u))
    result=dict(maps=len(entries),queries=len(groups),nll=scores,errors=errors,selected=selection,
                seconds=time.perf_counter()-before)
    write(HERE/"AV04g.json",result)
    assert max(errors.values())<5e-5 and selection==get(folder/"selected.json")["update"]
    print(result)
if __name__=="__main__":
    main()

