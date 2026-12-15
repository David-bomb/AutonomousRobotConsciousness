"""V87-GRAPH: independent simple paths, neighbor-distance fields and coordinate symmetries."""
from collections import Counter, deque
from itertools import product
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent
DIR=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))


def by_paths(grid,s,finish):
    h,w=len(grid),len(grid[0])
    best,masks={},{}
    def visit(path,first):
        (x,y)=path[-1]
        length=len(path)-1
        if length and length<=best.get((x,y),float("inf")):
            if best.get((x,y))!=length:
                best[x,y]=length
                masks[x,y]=0
            masks[x,y]|=1<<first
        if (x,y)==finish:
            return
        for a,(dx,dy) in enumerate(DIR):
            nx,ny=x+dx,y+dy
            if (nx,ny) in path or not (0<=nx<w and 0<=ny<h):
                continue
            if any(grid[py][px]=="#" for px,py in [(nx,ny),(nx,y),(x,ny)]):
                continue
            visit(path+[(nx,ny)],a if first is None else first)
    visit([s],None)
    return masks


def by_waves(grid,s,finish):
    h,w=len(grid),len(grid[0])
    free={(x,y) for y in range(h) for x in range(w) if grid[y][x]!="#"}
    adj={p:[] for p in free}
    for x,y in free:
        if (x,y)==finish:
            continue
        for xx,yy in free:
            step=(xx-x,yy-y)
            if step not in DIR:
                continue
            if step[0] and step[1] and ({(x,yy),(xx,y)}-free):
                continue
            adj[x,y].append((DIR.index(step),(xx,yy)))
    lengths={}
    for first,n in adj[s]:
        d={n:1}
        q=deque([n])
        while q:
            p=q.popleft()
            for _,j in adj[p]:
                if j not in d:
                    d[j]=d[p]+1
                    q.append(j)
        lengths[first]=d
    masks={}
    for p in free-{s}:
        options=[(d[p],first) for first,d in lengths.items() if p in d]
        if options:
            best=min(options)[0]
            masks[p]=sum(1<<a for v,a in options if v==best)
    return masks


def transform(p,w,h,mirror,k):
    x,y=p
    if mirror:
        x=w-1-x
    for _ in range(k):
        x,y,h,w=h-1-y,x,w,h
    return x,y


def case(grid,s,finish,counter):
    h,w=len(grid),len(grid[0])
    known=by_paths(grid,s,finish)
    assert known==by_waves(grid,s,finish)
    for mirror,k in product((False,True),range(4)):
        hw=(w,h) if k%2 else (h,w)
        moved=[["."]*hw[1] for _ in range(hw[0])]
        def T(p):
            return transform(p,w,h,mirror,k)
        for y in range(h):
            for x in range(w):
                xx,yy=T((x,y))
                moved[yy][xx]=grid[y][x]
        g=["".join(row) for row in moved]
        observed=by_waves(g,T(s),T(finish))
        tx,ty=T(s)
        mapped={}
        for p,mask in known.items():
            val=0
            for a,(dx,dy) in enumerate(DIR):
                if mask&(1<<a):
                    xx,yy=T((s[0]+dx,s[1]+dy))
                    val|=1<<DIR.index((xx-tx,yy-ty))
            mapped[T(p)]=val
        assert mapped==observed
        counter["d4_transforms"]+=1
    mask=[known.get((x,y),0) for y in range(h) for x in range(w)]
    counter.update(graphs=1,destinations=len(mask),positive_pairs=sum(v>0 for v in mask),
                   tied_pairs=sum(v.bit_count()>1 for v in mask),true_channels=sum(v.bit_count() for v in mask))
    return dict(grid=grid,position=s,B=finish,action_bits=mask)


def main():
    counter=Counter()
    shapes=[]
    for bitmap in range(64):
        grid=["".join("#" if bitmap & (1<<(y*3+x)) else "." for x in range(3)) for y in range(2)]
        free=[(x,y) for y,r in enumerate(grid) for x,c in enumerate(r) if c=="."]
        for s in free:
            for goal in free:
                if s!=goal:
                    shapes.append(case(grid,s,goal,counter))
    abf=case(["..."],(0,0),(1,0),counter)
    corner=case(["..",".."],(0,0),(1,0),counter)
    assert abf["action_bits"]==[0,2,0]
    assert corner["action_bits"][-1]==1<<5
    with (OUT/"V87-GRAPH.json").open("x",encoding="utf-8") as f:
        json.dump(dict(totals=counter,ABF=abf,AB_dotF=corner,cases=shapes),f,separators=(",",":"))


if __name__=="__main__":
    main()
