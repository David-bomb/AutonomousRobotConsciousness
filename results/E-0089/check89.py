from collections import Counter, deque
from itertools import permutations
import argparse
from common89 import output, save
from collect89 import Labels, build
from roads89 import Actor, exact_bounds, proposal, public_moves
from policy import MOVES, BlindView
import numpy as np
import torch


def independent(grid,start,blocked):
    seen = {start:0}
    todo = deque([start])
    h,w = len(grid),len(grid[0])
    def road(x,y):
        return 0<=x<w and 0<=y<h and grid[y][x]!="#"
    while todo:
        x,y = q = todo.popleft()
        for move in MOVES:
            dx,dy = move.value
            a,b = nxt = (x+dx,y+dy)
            if nxt in seen or nxt==blocked or not (road(a,b) and road(a,y) and road(x,b)):
                continue
            seen[nxt]=seen[q]+1
            todo.append(nxt)
    return seen


def main(out):
    counts = Counter()
    present = Counter()
    for pos,goal,target in permutations([(x,y) for y in range(2) for x in range(3)],3):
        rest = sorted({(x,y) for y in range(2) for x in range(3)}-{pos,goal,target})
        for mask in range(8):
            walls = {p for j,p in enumerate(rest) if mask&(1<<j)}
            grid = tuple("".join("#" if (x,y) in walls else "B" if (x,y)==goal else
                                 "F" if (x,y)==target else "." for x in range(3)) for y in range(2))
            oracle = Labels(grid,goal)
            partial = tuple("".join("?" if (x,y) in rest[:2] else ch for x,ch in enumerate(row))
                            for y,row in enumerate(grid))
            indices,low,high = exact_bounds(partial,goal[1]*3+goal[0])
            price,reasons = oracle.prices(pos,indices)
            for j,t in enumerate((goal,target)):
                blocked = None if j==0 else goal
                field = independent(grid,t,blocked)
                distance = field.get(pos,np.inf)
                assert low[j,pos[1]*3+pos[0]]<=distance<=high[j,pos[1]*3+pos[0]]
                if pos not in field:
                    assert (price[j]<0).all() and reasons[j]=="unreachable-before-goal"
                    counts["unreachable"]+=1
                    continue
                x,y = pos
                reference = []
                for m in MOVES:
                    dx,dy = m.value
                    q=(x+dx,y+dy)
                    if q not in field or q==blocked or (x+dx,y) in walls or (x,y+dy) in walls:
                        reference.append(-1)
                    else:
                        reference.append(1+field[q]-distance)
                assert np.array_equal(price[j],reference)
                present.update(reference)
                counts["ties"]+=reference.count(0)>1
                counts["rows"]+=1
            _,same_reason = oracle.prices(pos,[pos[1]*3+pos[0]])
            assert same_reason==["at-address"]
    model = build()
    actor = Actor(model)
    # A surrounding wall also covers the no-service, no-legal-command case.
    cases = [(("..B",), (".",), (0,0),2,0), ((".#B",),(".",),(0,0),2,0),
             ((".#B",".F."),(".",),(0,0),2,0), ((".","R","B"),(".",),(0,0),0,2)]
    for memory,_,pos,dx,dy in cases:
        x,y=pos
        h,w=len(memory),len(memory[0])
        win=tuple("".join(memory[b][a] if 0<=b<h and 0<=a<w else "#"
                          for a in range(x-1,x+2)) for b in range(y-1,y+2))
        view=BlindView(memory,win,pos,dx,dy,1 if "F" in "".join(memory) else None,
                       1 if "R" in "".join(memory) else None,None,None)
        enc=actor.encoder.encode(view)
        features,p,b,_,wt,legal,finish=enc
        warm=model.costs(torch.from_numpy(features)).detach().numpy()
        assert np.array_equal(warm.argmin(axis=1),p)
        _,reference=proposal(p,b,wt,legal,finish,p)
        assert np.allclose(actor.inputs(view)[1],reference)
        _,rank,p0,b0,_=actor.encoder.service.encode(view)
        p0,legal0,finish0=public_moves(view,p0)
        _,cheap=proposal(p0,b0,torch.from_numpy(rank).softmax(-1).numpy(),legal0,finish0,p0)
        assert np.array_equal(reference,cheap)
        first=actor(view)
        assert first==Actor(model)(view)==actor(view)
        counts["public_cases"]+=1
    assert all(present[i]>0 for i in (-1,0,1,2)) and counts["ties"] and counts["unreachable"]
    save(out/"result.json",dict(cases=dict(counts),prices=dict(present)))


if __name__=="__main__":
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("tag",choices=("LR-MATH2",))
    out=output(parser.parse_args().tag)
    try:
        main(out)
    except Exception as exc:
        save(out/"failure.json",dict(error=repr(exc)))
        raise
