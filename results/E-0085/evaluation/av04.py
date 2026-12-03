"""Прямое сопоставление рабочего декодера и координат маркера с независимым эталоном."""
import json
from pathlib import Path
import sys
import hashlib
import numpy as np
Here=Path(__file__).resolve().parent
sys.path.insert(0,str(Here.parent))
from addressed85 import decode,normalized,Sequence
import torch

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,result):
    with (Here/(name+".json")).open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)

def av04a():
    cases=json.loads((Here/"AV01.json").read_bytes())["cases"]
    stats=[]
    table={"#":2,"?":1,".":3,"A":3,"B":6,"F":4,"R":5}
    for obj in cases:
        grid=obj["grid"]
        ex=np.array(obj["enumerated"])
        x,y=obj["start"]
        board=np.zeros((17,17),np.uint8)
        ends=list(map(tuple,obj["absorbers"]))
        extra=[p for p in ends if grid[p[1]][p[0]]!="B"]
        tx,ty=(extra or ends)[0]
        for j,row in enumerate(grid):
            for i,ch in enumerate(row):
                board[8+j-y,8+i-x]=table[ch]
        pi=np.array(obj["pi"])[None];p=np.array(obj["prob"])[None]
        query=np.array([[tx-x,ty-y]])
        answers=[decode(board,pi,p,query,m,p.shape[2])[0] for m in ("joint","independent")]
        err=float(abs(np.array(answers)-ex).max())
        first=decode(board,pi,p,query,"single")[0]
        # Закон окна определяет только центр и две опоры диагонали.
        legal=[]
        for dx,dy in ((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)):
            legal.append(all(board[8+j,8+i] not in (0,2) for i,j in ((dx,dy),(0,dy),(dx,0))))
        marginal=pi[0]@p[0,:,0]
        assert np.allclose(first,np.array(legal)*marginal,rtol=0,atol=1e-14)
        assert err<1e-10
        for raw in answers:
            dist=normalized(raw[None],legal)[0]
            assert np.isclose(dist.sum(),1.) and (dist[np.logical_not(legal)]==0).all()
        stats.append({"case":obj["label"],"error":err,"mass":[float(a.sum()) for a in answers]})
    fallback=normalized(np.zeros((1,8)),[False]*8)[0]
    assert fallback[0]==1 and fallback[1:].sum()==0
    save("AV04a",dict(tests=len(stats),max_error=max(r["error"] for r in stats),details=stats,
         actor_sha256=digest(Here.parent/"addressed85.py")))
    print("AV04a",len(stats),max(r["error"] for r in stats))

def av04b():
    torch.set_num_threads(1);torch.manual_seed(85192)
    net=Sequence().eval()
    seen=[]
    def record(module,args):
        seen.extend(args[0][:,-1].detach().flatten(1).argmax(1).tolist())
    net.overview.register_forward_pre_hook(record)
    checks=[]
    for w,h in ((1,1),(20,13),(13,20),(41,17)):
        coords=[(i,j) for j in range(h) for i in range(w)]
        target=torch.zeros(len(coords),9)
        target[:,0:2]=torch.tensor(coords,dtype=torch.float32)
        target[:,4:6]=target[:,0:2]/torch.tensor([max(1,w-1),max(1,h-1)])
        scal=torch.zeros(len(coords),18)
        scal[:,4:6]=torch.log1p(torch.tensor([w,h]))/5
        seen.clear()
        for ids in torch.arange(len(coords)).split(64):
            n=len(ids)
            with torch.no_grad():
                net(torch.full((n,17,17),3),torch.zeros(n,7,9,9),scal[ids],target[ids])
        gt=[(9*y//h)*9+9*x//w for x,y in coords]
        bad=sum(a!=b for a,b in zip(gt,seen,strict=True))
        checks.append(dict(width=w,height=h,positions=len(gt),errors=bad))
    save("AV04b",dict(checks=checks,actor_sha256=digest(Here.parent/"addressed85.py")))
    print("AV04b",checks)
    assert all(r["errors"]==0 for r in checks)

if __name__=="__main__":
    stage,=sys.argv[1:]
    {"AV04a":av04a,"AV04b":av04b}[stage]()

