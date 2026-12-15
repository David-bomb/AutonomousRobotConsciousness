"""Independent direct enumeration at small distances and support on original public snapshots."""
from common import HERE, MOVES, read,write,restore,env,step,legal
from graph import args,masses
from collections import deque,Counter
from types import SimpleNamespace
from pathlib import Path
import numpy as np

def exhaustive(v,old,theta,t):
    b=v.memory;h=len(b);w=len(b[0]);d=(v.fuel_distance,v.repair_distance)[t];target="FR"[t]
    def cell(p):
        x,y=p
        return b[y][x] if 0<x<w-1 and 0<y<h-1 else "#"
    def edge(p,a):
        x,y=p;dx,dy=MOVES[a].value;q=x+dx,y+dy;side=(cell((q[0],y)),cell((x,q[1])))
        if cell(q)=="#" or "#" in side:return
        diag=bool(dx and dy);u=cell(q)=="?";sides=side.count("?")*diag
        coeff=np.array([diag,u and sum((q[0]%2,q[1]%2))==0,u and sum((q[0]%2,q[1]%2))==1,
                        u and sum((q[0]%2,q[1]%2))==2,sides,u and cell(p)=="?",u and diag])
        return q, np.exp(coeff@theta)/4, not (u or sides or cell(p)=="?")
    def known(p):
        if p is None:return {}
        seen={p:0};queue=deque([p])
        while queue:
            p=queue.popleft()
            for a in range(8):
                e=edge(p,a)
                if e and e[2] and e[0] not in seen:seen[e[0]]=seen[p]+1;queue.append(e[0])
        return seen
    p=v.position;pr=None if v.last_move is None else (p[0]-v.last_move.value[0],p[1]-v.last_move.value[1])
    if v.moved is False:pr=p
    dc,dp=known(p),known(pr);total=np.zeros(8)
    def walk(p,prev,left,a0,weight):
        if not left or cell(p)==target:
            if left==0 and cell(p)==target:total[a0]+=weight
            return
        if dc.get(p,10000)+left<d or (old[t] is not None and dp.get(p,10000)+left<old[t]):return
        for a in range(8):
            e=edge(p,a)
            if e and e[0]!=prev:walk(e[0],p,left-1,a if a0 is None else a0,weight*e[1])
    if d:walk(p,None,d,None,1)
    return total

def main():
    theta=np.array([-.5,-1.1,-.3,-.1,-.4,.12,-.2])
    rng=np.random.default_rng(761);counts=Counter()
    for i in range(48):
        board=rng.choice(list("??...#"),size=(7,7));board[0,:]="#";board[-1,:]="#";board[:,0]="#";board[:,-1]="#"
        for s,p in zip("FFRR",((1,2),(5,4),(5,1),(2,5))):board[p[1],p[0]]=s
        board[3,3]=".";board[3,2]="."
        v=SimpleNamespace(memory=tuple("".join(r) for r in board),position=(3,3),last_move=MOVES[1],moved=True,
                          fuel_distance=int(rng.integers(1,6)),repair_distance=int(rng.integers(1,6)))
        old=(v.fuel_distance+int(rng.integers(-1,2)),v.repair_distance+int(rng.integers(-1,2)))
        raw=masses(args(v,old),theta)
        for t in range(2):
            ref=exhaustive(v,old,theta,t)
            assert np.allclose(raw[t],ref,rtol=1e-10,atol=1e-13),(i,t,raw[t],ref)
            counts["exhaustive_direction_scores"]+=8
        counts["tiny_boards"]+=1
    files=sorted((HERE/"observations").glob("*.json"))
    for file in files:
        r=read(file)
        counts[r["split"]+"_geometries"]+=1
        for _,snap,old,y in r["samples"]:
            v=restore(snap)
            counts["native_observations"]+=1
            for full in (False,True):
                if full:
                    from dataclasses import replace
                    v=replace(v,memory=tuple(r["row"]["grid"]))
                raw=masses(args(v,old),theta)
                for t,d in enumerate((v.fuel_distance,v.repair_distance)):
                    if not 1<=d<=32:continue
                    true=np.asarray(y[t])==1
                    assert not np.any(true & (raw[t]==0))
                    if full:assert np.array_equal(raw[t]>0,true)
                    counts["full_labels" if full else "public_labels"]+=int(true.sum())
                    if not full:counts["additional_public_directions"]+=int(((raw[t]>0)&~true).sum())
    write(HERE/"graph-audit.json",dict(counts=counts,tolerance=1e-10));print(counts)
if __name__=="__main__":main()
