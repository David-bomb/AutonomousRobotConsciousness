"""Export per-query diagnostics from the fixed T00 split. Does not run the environment."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from labels import J
from policy_impl import Distance
from runs import HERE,RUN,geonet,shared,t00


if __name__=="__main__":
    torch.set_num_threads(1)
    net=geonet()
    split=json.loads((RUN/"E21-L01/split.json").read_text())
    maps=sorted(split["hold"],key=lambda n:hashlib.sha256(("211701:"+n).encode()).hexdigest())
    bank={r["name"]:r for r in t00() if r["name"] in split["hold"]}
    traces={r["name"]:r for file in sorted(J.glob("shard-*.json")) for r in json.loads(file.read_text())}
    sums={}
    with (HERE/"held-queries.jsonl").open("x",encoding="utf-8") as file,torch.inference_mode():
        for shard,start in enumerate(range(0,100,20)):
            path=RUN/f"E21-L01/hold-{shard:03}.npz"
            with np.load(path) as a:
                x=a["x"];y=a["y"];prefix=a["prefix"];groups=a["g"];truth=a["oracle"]
            pred=np.concatenate([net(torch.as_tensor(x[i:i+2048],dtype=torch.float32)).numpy() for i in range(0,len(x),2048)])
            choices=[]
            for prediction in (x[:,1].astype(np.float32),pred):
                score=prediction+prefix
                vals=np.full(len(truth),np.inf,np.float32);np.minimum.at(vals,groups,score)
                keep=np.flatnonzero(score==vals[groups]);first=np.full(len(truth),len(x),int)
                np.minimum.at(first,groups[keep],keep)
                choices.append(prefix[first].astype(np.int32)+y[first]-truth)
            gi=0
            for name in maps[start:start+20]:
                row=bank[name];grid=row["grid"]
                targets=[(sx,sy,sym) for sym in "BFR" for sy,line in enumerate(grid) for sx,c in enumerate(line) if c==sym]
                moves=traces[name]["moves"]
                for step in np.linspace(0,len(moves)-1,min(8,len(moves)),dtype=int):
                    for xx,yy,sym in targets:
                        z0,z1=int(choices[0][gi]),int(choices[1][gi]);assert min(z0,z1)>=0
                        record=dict(name=name,family=row["family"],step=int(step),target=[xx,yy],kind=sym,
                                    true_length=int(truth[gi]),initial_regret=z0,selected_regret=z1)
                        file.write(json.dumps(record,separators=(",",":"))+"\n");gi+=1
                        stats=sums.setdefault(row["family"],[0,0,0,0,0])
                        for k,v in enumerate((1,z0,z1,int(z0==0),int(z1==0))):stats[k]+=v
            assert gi==len(truth)
    shared.save(HERE/"held-by-family.json",{k:dict(n=n,initial_regret=b/n,selected_regret=a/n,
                initial_optimal=bo/n,selected_optimal=ao/n) for k,(n,b,a,bo,ao) in sorted(sums.items())})
