"""Verify the fixed-target navigation property before evaluating finite-resource controllers."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from clone_wave4 import SOURCE
from rotor_policy import HERE,MOVES,select
from maze.grid import locations,wave,destination


def main():
    torch.set_num_threads(1)
    rows=list(map(json.loads,SOURCE.read_bytes().splitlines()[7500:7600]))
    trips=[]
    for row in rows:
        grid=row["grid"];start=next(iter(locations(grid,"A")));goal=next(iter(locations(grid,"B")))
        memory=tuple("".join(c if c in "FR" else "?" for c in line) for line in grid)
        ds=[{p:d for p,d,_ in wave(grid,locations(grid,k))} for k in "FR"]
        for k in (0,1):
            cur=start;pair=(None,None);last=None
            for t in range(16*len(ds[0])+1):
                demand=tuple(d[cur] for d in ds)
                if demand[k]==0:break
                x,y=cur;win=tuple(s[x-1:x+2] for s in grid[y-1:y+2])
                v=SimpleNamespace(memory=memory,position=cur,window=win,dx=goal[0]-x,dy=goal[1]-y,
                                  fuel_distance=demand[0],repair_distance=demand[1],moved=last is not None,last_move=last)
                a,_,_=select(v,pair,k)
                last=MOVES[a];pair=demand;cur=destination(grid,cur,last)
                assert cur is not None
            else:raise ValueError(("Fixed target failed",row["name"],k))
            trips.append(dict(id=row["name"],geometry=row["geometry"],target="FR"[k],optimal=ds[k][start],moves=t))
    extra=np.array([r["moves"]-r["optimal"] for r in trips])
    out=dict(trips=trips,unlimited_resources=True,targets=len(trips),median_extra=float(np.median(extra)),
             mean_extra=float(extra.mean()),largest_extra=int(extra.max()))
    (HERE/"rotor-navigation.json").write_text(json.dumps(out,indent=2))
    print({k:v for k,v in out.items() if k!="trips"},flush=True)


if __name__=="__main__":main()
