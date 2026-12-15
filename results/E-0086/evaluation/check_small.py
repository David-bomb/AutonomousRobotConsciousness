"""F86-M. Enumerate every completion of the registered small layouts, then group equal observations."""
from collections import Counter, defaultdict
from dataclasses import fields
from hashlib import sha256
from itertools import product, combinations
import json
from pathlib import Path
import sys
import numpy as np
from reference86 import OFF,address,distances,memory,neighbors,points,require_board,sensors

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def all_pairs(board, stop=None):
    nodes=points(board,".BFR")
    index={p:i for i,p in enumerate(nodes)}
    inf=4*len(nodes)+10
    matrix=np.full((len(nodes),len(nodes)),inf,int)
    np.fill_diagonal(matrix,0)
    for i,(x,y) in enumerate(nodes):
        if (x,y)==stop:
            continue
        for j,(u,v) in enumerate(nodes):
            if i==j or max(abs(x-u),abs(y-v))!=1:
                continue
            if (x==u or y==v) or ((u,y) in index and (x,v) in index):
                matrix[i,j]=1
    direct=matrix.copy()
    for k in range(len(nodes)):
        matrix=np.minimum(matrix,matrix[:,k,None]+matrix[None,k,:])
    return index,direct,matrix,inf

def equal_dist(board,p,readings,answers):
    idx,_,d,inf=all_pairs(board)
    for k,v in zip("FR",readings):
        m=min([d[idx[p],idx[q]] for q in points(board,k)]+[inf])
        assert v==(None if m==inf else m)
    goal,=points(board,"B")
    idx,edges,d,inf=all_pairs(board,stop=goal)
    for t,(length,mask) in answers.items():
        row=d[idx[p],idx[t]]
        assert length==(None if row==inf else row)
        moves=0
        if row not in (0,inf):
            for q,j in idx.items():
                if edges[idx[p],j]==1 and d[j,idx[t]]+1==row:
                    moves|=1<<OFF.index((q[0]-p[0],q[1]-p[1]))
        assert mask==moves

def enumerate_case(tag,fs,rs,previous):
    p=(1,1); goal=(4,1)
    fixed={goal:"B",p:".",**{s:"F" for s in fs},**{s:"R" for s in rs}}
    if previous:
        fixed[previous]="."
    free=[(x,y) for y in range(3) for x in range(5) if (x,y) not in fixed]
    groups=defaultdict(dict)
    counts=Counter()
    for bits in product(".#",repeat=len(free)):
        values=fixed|dict(zip(free,bits))
        board=tuple("".join(values[x,y] for x in range(5)) for y in range(3))
        readings=sensors(board,p)
        answers={t:address(board,p,t) for t in (goal,*fs,*rs)}
        equal_dist(board,p,readings,answers)
        observed=memory(board,p,previous)
        for t,(length,mask) in answers.items():
            key=(observed,readings,t)
            label="unreachable" if length is None else "at_address" if length==0 else str(mask)
            entry=groups[key].setdefault(label,dict(worlds=0,example=board))
            entry["worlds"]+=1
        counts["worlds"]+=1
    rows=[]
    for (view,values,t),by in groups.items():
        masks=[int(m) for m in by if m.isdecimal()]
        weak=len(masks)>=2
        strong=any(not (a&b) for a,b in combinations(masks,2))
        counts.update(view_addresses=1,mask_membership_varies=int(weak),disjoint_nonempty=int(strong),
                      both_reachable_and_unreachable=int(bool(masks) and "unreachable" in by))
        rows.append(dict(case=tag,memory=view,sensors=values,target=t,previous=previous,outcomes=by))
    return dict(counts),rows

def corner_cases():
    sys.path[:0]=[str(ROOT/"results/E-0018"),str(ROOT)]
    from maze.levels import Level
    from maze.environment import Environment
    from policy import BlindView
    p=(1,3)
    mirror=[]
    views=[]
    for closed in [(3,5),(3,1)]:
        chars=[["#"]*7 for _ in range(7)]
        for x in range(1,6):
            chars[1][x]=chars[5][x]="."
        for y in range(1,6):
            chars[y][1]=chars[y][5]="."
        chars[2][1]="F";chars[4][1]="R";chars[3][5]="B";chars[closed[1]][closed[0]]="#"
        board=tuple("".join(r) for r in chars)
        require_board(board)
        length,mask=address(board,p,(5,3))
        rd=sensors(board,p)
        equal_dist(board,p,rd,{(5,3):(length,mask)})
        chars[3][1]="A"
        level=Level.parse("\n".join(["F86-M mirror","100 100",*["".join(r) for r in chars]]))
        v=BlindView.observe(Environment(level).view)
        assert v.memory==memory(board,p) and rd==(v.fuel_distance,v.repair_distance)==(1,1)
        views.append(v)
        mirror.append(dict(board=board,address_distance=length,shortest_mask=mask,sensors=rd))
    assert views[0]==views[1] and len(fields(views[0]))==9 and [r["shortest_mask"] for r in mirror]==[1,4]
    line=(".B.F",)
    assert sensors(line,(0,0))==(3,None) and address(line,(0,0),(3,0))==(None,0)
    support=(".B",".F")
    assert address(support,(0,0),(1,1))==(1,1<<5)
    isolated=("...#..B","...#...","...#...")
    current=(1,1)
    possible=distances(isolated,[current])
    island=(6,1)
    assert min(max(abs(x-island[0]),abs(y-island[1])) for x,y in possible)>1
    return dict(mirror=mirror,equal_blind_fields=9,sensor_through_finish=3,terminal_station_unreachable=True,
                diagonal_with_finish_support=1<<5,unobservable_island=list(island))

def main():
    out=HERE/"F86-M"
    out.mkdir(exist_ok=False)
    all_counts={}
    corner=corner_cases()
    path=out/"exact-views.jsonl"
    with path.open("x",encoding="utf-8") as file:
        for tag,fs,rs,prev in (("A",[],[],None),("B",[(4,0),(3,2)],[(3,0)],None),
                              ("C",[(1,1),(4,2)],[(4,0)],(0,1)),("D",[(4,2)],[],None)):
            all_counts[tag],rows=enumerate_case(tag,fs,rs,prev)
            for row in rows:
                file.write(json.dumps(row,separators=(",",":"))+"\n")
    result=dict(counts=all_counts,corners=corner,views_sha256=sha256(path.read_bytes()).hexdigest())
    (out/"result.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result))
if __name__=="__main__":
    main()
