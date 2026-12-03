"""Independent enumeration of labelled trees, physical legal ports, and repeated clean actor calls."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import permutations,product
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BR=HERE.parent
sys.path.insert(0,str(BR))
from ports import Actor,BlindView,MOVES,PortNet,entry,legal,resolve,static_features
OFF=[m.value for m in MOVES]

def cycles(mapping):
    seen=set()
    parts=[]
    for start in mapping:
        if start in seen:continue
        pos=start
        component=set()
        while pos not in component:
            assert pos not in seen
            component.add(pos)
            pos=mapping[pos]
        assert pos==start
        parts.append(component)
        seen.update(component)
    return parts

def rotation_mapping(order):
    return {(u,v):(v,ns[(i+1)%len(ns)]) for v,ns in order.items() for i,u in enumerate(ns)}

def sequences(n):
    for seq in product(range(n),repeat=n-2):
        ports={k:[] for k in range(n)}
        degree=[1+seq.count(i) for i in range(n)]
        def edge(u,v):
            ports[u].append(v)
            ports[v].append(u)
        for u in seq:
            leaf=next(i for i,d in enumerate(degree) if d==1)
            edge(leaf,u)
            degree[leaf]-=1
            degree[u]-=1
        edge(*(i for i,d in enumerate(degree) if d==1))
        yield ports

def all_orders(ports):
    for rr in product(*[[(min(ps),*rest) for rest in permutations(sorted(set(ps)-{min(ps)}))] for ps in ports.values()]):
        yield dict(zip(ports,rr))

def legal_ref(v):
    dxdy=[]
    for dx,dy in OFF:
        if v.window[1+dy][1+dx]=="#":continue
        if dx and dy and (v.window[1+dy][1]=="#" or v.window[1][1+dx]=="#"):continue
        dxdy.append((dx,dy))
    return [OFF.index(o) for o in dxdy]

def observed(rows,pos,b,far_mask=()):
    x,y=pos
    window=tuple("".join(rows[j][i] if 0<=i<len(rows[0]) and 0<=j<len(rows) else "#"
                       for i in range(x-1,x+2)) for j in range(y-1,y+2))
    mem=[list(r) for r in rows]
    for i,j in far_mask:
        assert max(abs(i-x),abs(j-y))>1 and mem[j][i] not in "FR"
        mem[j][i]="?"
    return BlindView(tuple("".join(r) for r in mem),window,pos,b[0]-x,b[1]-y,2,2,None,None)

def main():
    stats=Counter()
    for n in range(2,6):
        for tree in sequences(n):
            stats["labelled_trees"]+=1
            for order in all_orders(tree):
                mapping=rotation_mapping(order)
                cs=cycles(mapping)
                assert len(cs)==1 and len(cs[0])==2*(n-1)
                stats["rotations"]+=1
                stats["directed_starts"]+=len(cs[0])
    rows=("F.B.....R","..#.#....",".........","..#.#....",".........")
    v=observed(rows,(3,2),(2,0))
    alt=observed(rows,(3,2),(2,0),[(7,1),(8,3),(0,4)])
    # Set exact geometrical service readings for both shapes from the same underlying grid.
    from maze.grid import wave
    for field,symbol in (("fuel_distance","F"),("repair_distance","R")):
        sites=[(i,j) for j,row in enumerate(rows) for i,c in enumerate(row) if c==symbol]
        d=next(dist for pos,dist,_ in wave(rows,sites) if pos==v.position)
        v=replace(v,**{field:d});alt=replace(alt,**{field:d})
    assert np.array_equal(static_features(v),static_features(alt))
    torch.manual_seed(7401)
    net=PortNet()
    actor=Actor(net,"C","cycle")
    ports=legal_ref(v)
    assert list(legal(v))==ports and len(ports)==4
    def mapping_for(ctrl,obs):
        result={}
        for i in ports:
            dx,dy=OFF[i];src=MOVES[OFF.index((-dx,-dy))]
            point=replace(obs,last_move=src,moved=True)
            assert entry(point)==i
            result[i]=MOVES.index(ctrl.choose(point))
        return result
    mapping=mapping_for(actor,v)
    assert len(cycles(mapping))==1 and mapping_for(actor,alt)==mapping
    with torch.inference_mode():
        scores=net(torch.tensor(static_features(v))).numpy()
    possible=[(ports[0],*p) for p in permutations(ports[1:])]
    best=max(possible,key=lambda ps:sum(float(scores[a,b]) for a,b in zip(ps,ps[1:]+ps[:1])))
    assert mapping=={a:b for a,b in zip(best,best[1:]+best[:1])}
    # Reuse an actor after another input and compare against a fresh one.
    other=replace(v,position=(7,2),dx=-5,dy=-2,window=("...","...","..."))
    actor.choose(other)
    assert mapping_for(actor,v)==mapping_for(Actor(net,"C","cycle"),v)==mapping
    for i in range(8):
        assert entry(replace(v,last_move=MOVES[i],moved=False))==8
    for ix in range(256):
        around=[(x,y) for y in range(3) for x in range(3) if (x,y)!=(1,1)]
        win=[list("...") for _ in range(3)]
        for bit,(x,y) in enumerate(around):
            if ix>>bit&1:win[y][x]="#"
        test=replace(v,window=tuple("".join(row) for row in win))
        assert list(legal(test))==legal_ref(test)
    cycle_grid=("#.###","#...#","#.#.#","#...#","#####")
    graph={}
    for y,row in enumerate(cycle_grid):
        for x,c in enumerate(row):
            if c!="#":
                test=observed(cycle_grid,(x,y),(1,0))
                graph[x,y]=[(x+OFF[k][0],y+OFF[k][1]) for k in legal_ref(test)]
    graph[1,1]=[(1,2),(2,1),(1,0)]
    orbit=cycles(rotation_mapping(graph))
    assert sorted(map(len,orbit))==[8,10]
    leaf=(1,0)
    assert all(leaf not in e for e in next(part for part in orbit if len(part)==8))
    raw=np.zeros((9,8))
    raw[0,1]=raw[1,0]=4
    star=[resolve(raw,(0,1,2),(0,1,2),i,"independent") for i in range(3)]
    assert star[:2]==[1,0]
    result=dict(**stats,legal_windows=256,relative_sensor_readings=[v.fuel_distance,v.repair_distance],
        repeated_full_view=True,changed_distant_memory_same_ring=True,ring=mapping,
        tail_orbits=sorted(map(len,orbit)),independent_star_successors=star,
        ports_sha256=sha256((BR/"ports.py").read_bytes()).hexdigest(),
        author_primary_sha256=sha256((BR/"P01.json").read_bytes()).hexdigest())
    with (HERE/"P01-independent.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(json.dumps(result))

if __name__=="__main__":
    torch.set_num_threads(1)
    main()
