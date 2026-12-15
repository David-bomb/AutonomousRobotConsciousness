"""Publish target-conditioned geometric labels. Measurements stay outside the actor."""
import argparse
from collections import defaultdict
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from common85 import (BANK, INDEX, J01, MOVES, OFFSETS, RUN, admitted, append, lock, np,
                      output, read, save, sha, split)
from maze.grid import destination, wave
from policy import edges


def target_input(position, target, kind, height, width):
    x,y=position
    tx,ty=target
    dx,dy=tx-x,ty-y
    return np.array([dx,dy,dx/max(1,width-1),dy/max(1,height-1),tx/max(1,width-1),
                     ty/max(1,height-1),kind==0,kind==1,kind==2],np.float32)


def public_targets(memory, obs):
    x,y,gx,gy=map(int,obs[:4])
    yield 0,(x+gx,y+gy)
    for kind,symbol in ((1,4),(2,5)):
        for ty,tx in np.argwhere(memory==symbol):
            yield kind,(int(tx),int(ty))


def oracle_field(grid,target,goal):
    stop=frozenset({goal}) if target!=goal else frozenset()
    return {p:d for p,d,_ in wave(grid,[target],stop_at=stop) if p not in stop}


def canonical(grid,field,position):
    d=field.get(position,0)
    if not d:
        return None
    moves=np.full(8,-1,np.int8)
    correct=np.zeros(8,bool)
    p=position
    for j in range(min(8,d)):
        successors=[destination(grid,p,a) for a in MOVES]
        legal=[a for a,nxt in enumerate(successors) if field.get(nxt)==field[p]-1]
        if not legal:
            raise RuntimeError("no shortest-path successor")
        if j==0:
            correct[legal]=True
        moves[j]=legal[0]
        p=successors[legal[0]]
    return moves,correct,d


def independent_adjacency(grid,blocked=None):
    h,w=len(grid),len(grid[0])
    s,t,l,r=edges(h,w)
    road=np.frombuffer("".join(grid).encode("ascii"),np.uint8)!=ord("#")
    keep=road[s]&road[t]&road[l]&road[r]
    if blocked is not None:
        # A physical terminal can support a diagonal but cannot be its center.
        center=blocked[1]*w+blocked[0]
        keep&=(s!=center)&(t!=center)
    return csr_matrix((np.ones(int(keep.sum()),np.uint8),(s[keep],t[keep])),shape=(h*w,h*w))


def independent_check(graph,target,position,moves,true_mask,d,w,cache):
    tx,ty=target
    if target not in cache:
        cache[target]=shortest_path(graph,indices=ty*w+tx,unweighted=True)
    ds=cache[target]
    p=position[1]*w+position[0]
    assert ds[p]==d
    for j,a in enumerate(moves[moves>=0]):
        choices=graph.indices[graph.indptr[p]:graph.indptr[p+1]]
        best=set(choices[ds[choices]==ds[p]-1])
        succ=p+OFFSETS[:,1]*w+OFFSETS[:,0]
        mask=np.array([i in best for i in succ])
        # Width may be one, when several offsets have the same linear index.
        xy=np.array([p%w,p//w])+OFFSETS
        mask&=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<graph.shape[0]//w)
        if j==0:
            assert np.array_equal(mask,true_mask)
        assert int(a)==np.flatnonzero(mask)[0]
        p=succ[a]


def make_map(i,row,entry,out,pilot):
    grid=tuple(row["grid"])
    h,w=len(grid),len(grid[0])
    fields,check_cache={},{}
    goals=[(x,y) for y,s in enumerate(grid) for x,v in enumerate(s) if v=="B"]
    if len(goals)!=1:
        raise ValueError("ambiguous goal")
    goal=goals[0]
    graphs=[independent_adjacency(grid),independent_adjacency(grid,goal)] if pilot else []
    skips=[]
    xp=J01/entry["observed"]
    if sha(xp)!=entry["xsha"]:
        raise ValueError(f"observations changed: {i}")
    parts=defaultdict(list)
    with np.load(xp) as obs:
        count=entry["samples"]
        positions=np.unique(np.linspace(0,count-1,min(4,count)).round().astype(int))
        arrays={key:obs[key][positions] for key in ("local","overview","scalar","legal","memory","observation")}
        for j,t in enumerate(positions):
            raw=arrays["observation"][j]
            position=tuple(map(int,raw[:2]))
            for kind,target in public_targets(arrays["memory"][j],raw):
                if target==position:
                    skips.append(dict(position=int(t),kind=kind,target=target,reason="at-address"))
                    continue
                if target not in fields:
                    fields[target]=oracle_field(grid,target,goal)
                result=canonical(grid,fields[target],position)
                if result is None:
                    skips.append(dict(position=int(t),kind=kind,target=target,reason="unreachable-before-goal"))
                    if pilot:
                        z=shortest_path(graphs[int(kind!=0)],indices=target[1]*w+target[0],unweighted=True)
                        assert not np.isfinite(z[position[1]*w+position[0]])
                    continue
                moves,mask,d=result
                if pilot:
                    independent_check(graphs[int(kind!=0)],target,position,moves,mask,d,w,check_cache)
                assert arrays["legal"][j][mask].all()
                for key,val in (("slot",j),("target",target_input(position,target,kind,h,w)),
                                ("moves",moves),("mask",mask),("distance",d)):
                    parts[key].append(val)
    if not parts["slot"]:
        raise ValueError(f"no reachable query on a witnessed map: {i}")
    dest=out/f"map-{i:04}.npz"
    np.savez_compressed(dest,**{k:arrays[k] for k in ("local","overview","scalar","legal")},
                        sample_positions=positions,**{k:np.asarray(v) for k,v in parts.items()})
    return dict(i=i,name=row["name"],family=row["family"],positions=len(positions),
                queries=len(parts["slot"]),excluded=skips,file=dest.name,sha=sha(dest))


def prepare(tag,out):
    pilot=tag=="AP01p"
    if not pilot:
        check=__import__("json").loads((RUN/"AP01p/result.json").read_bytes())
        assert check["maps"]==20 and check["all_checked"]
    bank,index=read(admitted(BANK)),read(admitted(INDEX))
    totals=defaultdict(int)
    for role,groups in split().items():
        if role=="rl" or (pilot and role!="fit"):
            continue
        for group in groups:
            ids=group[:2] if pilot else (group[2:] if role=="fit" else group)
            for i in ids:
                record=make_map(i,bank[i],index[i],out,pilot)
                append(out/"index.jsonl",dict(role=role,**record))
                for key in ("queries","positions"):
                    totals[key]+=record[key]
                totals["maps"]+=1
    save(out/"result.json",dict(**totals,all_checked=pilot,index=sha(out/"index.jsonl")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("AP-LOCK","AP01p","AP01t"))
    tag=parser.parse_args().tag
    out=output(tag)
    try:
        if tag=="AP-LOCK":
            lock(out)
        else:
            prepare(tag,out)
    except Exception as error:
        save(out/"failure.json",dict(reason=repr(error)))
        raise
