"""Independent complete enumeration using the native movement rule on tiny specifications."""
import itertools
from run import save
from policy import MOVES,BlindView
from maze.grid import cell,destination,locations,wave
from policy_impl import search,NO,YES,UNKNOWN
from proposals import encode
import numpy as np


def view(grid,pos,goal,f,r):
    x,y=pos
    win=tuple("".join(cell(grid,x+dx,y+dy) for dx in (-1,0,1)) for dy in (-1,0,1))
    return BlindView(tuple(grid),win,pos,goal[0]-x,goal[1]-y,f,r,None,None)


def native(grid,pos,goal):
    out=[]
    for group in ([goal],locations(grid,"F"),locations(grid,"R")):
        d={p:l for p,l,_ in wave(grid,group)}
        length=d.get(pos,-1);mask=0
        for a,m in enumerate(MOVES):
            q=destination(grid,pos,m)
            if length>0 and q is not None and d.get(q)==length-1:mask|=1<<a
        out.append((length,mask))
    return out


def completions(grid):
    cells=[(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c=="?"]
    for states in itertools.product(".#",repeat=len(cells)):
        g=[list(v) for v in grid]
        for (x,y),c in zip(cells,states):g[y][x]=c
        yield tuple("".join(x) for x in g)


def check(grid,pos,goal,rng,forced=True):
    worlds=list(completions(grid));n=len(worlds)
    tables=[native(g,pos,goal) for g in worlds]
    fs=set(t[1][0] for t in tables)|{-1,0,1,6};rs=set(t[2][0] for t in tables)|{-1,0,1,6}
    choices=rng.integers(n,size=8)
    panel=np.stack([np.asarray([[c!="#" for c in row] for row in worlds[i]]) for i in choices])
    tested=0;direction=0;rejected=0
    for f,r in sorted(itertools.product(fs,rs)):
        v=view(grid,pos,goal,None if f<0 else f,None if r<0 else r);pub=encode(v)
        dest=goal[1]*len(grid[0])+goal[0]
        result=search(v,pub,panel,dest,anchors=1,budget=2*n+1,keep=True)
        allowed=[i for i,t in enumerate(tables) if (t[1][0],t[2][0])==(f,r)]
        assert result.stats[3]==(YES if allowed else NO),(grid,pos,goal,f,r,result.stats,allowed)
        for i,b in enumerate(result.boards):
            actual=tuple("".join(c if c!="?" else ("." if b[y,x] else "#") for x,c in enumerate(row)) for y,row in enumerate(grid))
            ix=worlds.index(actual)
            assert all(result.distances[i,j]==tables[ix][j][0] and result.masks[i,j]==tables[ix][j][1] for j in range(3))
        if forced:
            for a,m in enumerate(MOVES):
                q=destination(grid,pos,m)
                if q is None:continue
                neighbor=q[1]*len(grid[0])+q[0]
                for kind,d in ((1,f),(2,r)):
                    if d<=0:continue
                    proof=search(v,pub,panel,dest,extra=kind,neighbor=neighbor,wanted=d-1,anchors=1,budget=2*n+1)
                    possible=any(tables[i][kind][1]&(1<<a) for i in allowed)
                    assert proof.stats[3]==(YES if possible else NO),(grid,f,r,a,kind,proof.stats,allowed)
                    direction+=1;rejected+=int(not possible)
        tested+=1
    return dict(tasks=tested,directions=direction,excluded=rejected,worlds=n)


def main():
    rng=np.random.default_rng(56005);spec=[]
    gate=("#####F#","..?B..#","#####R#")
    spec.append(check(gate,(0,1),(3,1),rng))
    spec.append(check(tuple(row[::-1] for row in gate),(6,1),(3,1),rng))
    spec.append(check(tuple(gate[::-1]),(0,1),(3,1),rng))
    mirror=("#######","#F.?..#","#.###B#","#R.?..#","#######")
    spec.append(check(mirror,(1,2),(5,2),rng))
    # Equidistant stations, starts on a station, a blocked diagonal, and a long distance > 96.
    spec.append(check(("##F##","#F.F#","##.B#","#####"),(2,1),(3,2),rng))
    spec.append(check(("#####","#F..#","##.B#","#####"),(1,1),(3,2),rng))
    longgrid=("."*112+"FB",)
    spec.append(check(longgrid,(0,0),(113,0),rng,False))
    v=view(gate,(0,1),(3,1),6,None);pub=encode(v)
    raw=np.broadcast_to(pub[1].astype(bool),(8,*pub.shape[1:])).copy()
    bounded=search(v,pub,raw,10,anchors=1,budget=0)
    assert bounded.stats[3]==UNKNOWN
    unsat=search(v,pub,raw,10,anchors=1,budget=12)
    assert unsat.stats[3]==NO
    vals={tuple(a[0] for a in native(g,(0,1),(3,1))[1:]) for g in completions(gate)}
    assert vals=={(6,6),(-1,-1)}
    v=view(("#####","#F..#","##.B#","#####"),(1,1),(3,2),0,None);f=encode(v)
    raw=np.broadcast_to(f[1].astype(bool),(8,*f.shape[1:])).copy()
    try:search(v,f,raw,13,extra=1,neighbor=12,wanted=0)
    except ValueError:pass
    else:raise AssertionError("Blocked diagonal was admitted")
    t=[native(g,(1,2),(5,2)) for g in completions(mirror)]
    assert {q[0][1] for q in t if q[0][0]>0}>={1,4}
    save("DS-M-result.json",dict(cases=spec,isolated_joint_conflict=True,unknown_cap=True,
         forbidden_diagonal_rejected=True,nonidentifiable_B=True,rotations="horizontal and vertical reflections",
         long_distance=112))
