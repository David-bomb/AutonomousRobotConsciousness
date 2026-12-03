"""Контрпримеры к PH-MATH. Перебор всех достроек маленьких искусственных сеток без симулятора."""
from collections import Counter, deque
from itertools import product
import json
from pathlib import Path


MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def shortest(rows,source):
    roads={(x,y) for y,row in enumerate(rows) for x,ch in enumerate(row) if ch!="#"}
    distance={source:0}
    ways={source:Counter({"start":1})}
    queue=deque([source])
    while queue:
        x,y=queue.popleft()
        for i,(dx,dy) in enumerate(MOVES):
            dest=(x+dx,y+dy)
            if not {dest,(x+dx,y),(x,y+dy)}<=roads:
                continue
            length=distance[x,y]+1
            if dest not in distance:
                distance[dest]=length
                ways[dest]=Counter()
                queue.append(dest)
            if distance[dest]==length:
                ways[dest].update({str(i):1} if (x,y)==source else ways[x,y])
    result={}
    for symbol in "FR":
        sites=[(x,y) for y,row in enumerate(rows) for x,ch in enumerate(row) if ch==symbol and (x,y) in distance]
        best=min((distance[p] for p in sites),default=None)
        first=Counter()
        for p in sites:
            if distance[p]==best:
                first.update(ways[p])
        result[symbol]=dict(distance=best,first=dict(first))
    return result


def completions(rows,source):
    unknown=[(x,y) for y,row in enumerate(rows) for x,ch in enumerate(row) if ch=="?"]
    result=[]
    for fill in product("#.", repeat=len(unknown)):
        board=[list(row) for row in rows]
        for (x,y),ch in zip(unknown,fill):
            board[y][x]=ch
        result.append(shortest(board,source))
    return result


def main():
    cases={}
    gate=["A.?F.R",".##...","...B.."]
    options=completions(gate,(0,0))
    lengths=[(r["F"]["distance"],r["R"]["distance"]) for r in options]
    cross=(lengths[1][0],lengths[0][1])
    assert cross not in lengths and all(d is not None for pair in lengths for d in pair)
    cases["common_completion"]=dict(rows=gate,start=[0,0],possible_reading_pairs=lengths,individually_possible_but_jointly_impossible=cross)
    tied=["F.A.F","#####","R...B"]
    out=shortest(tied,(2,0))
    assert out["F"]=={"distance":2,"first":{"1":1,"3":1}} and out["R"]["distance"] is None
    cases["nearest_tie_and_unreachable"]=dict(rows=tied,start=[2,0],expected=out)
    at=["F.A.R"]
    out=shortest(at,(0,0))
    assert out["F"]==dict(distance=0,first={"start":1})
    cases["at_service"]=dict(rows=at,start=[0,0],expected=out)
    diag=["A#","?F"]
    options=completions(diag,(0,0))
    assert [r["F"]["distance"] for r in options]==[None,2]
    cases["diagonal_support"]=dict(rows=diag,start=[0,0],expected=options)
    path=Path(__file__).with_name("review-examples.json")
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(cases,f,indent=2)
        f.write("\n")
    print(lengths,cross)


if __name__=="__main__":
    main()
