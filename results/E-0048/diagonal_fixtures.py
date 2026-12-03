"""FL00b. Hand-constructed observations only."""
from experiment import RUNS,save
from policy_impl import BlindView,MOVES,certificate


def observe(grid, path):
    premarked={(x,y):v for y,row in enumerate(grid) for x,v in enumerate(row) if v in "FR"}
    visits={"F":0,"R":0}
    for i,(x,y) in enumerate(path):
        if i and grid[y][x] in visits:
            visits[grid[y][x]]+=1
        win=tuple("".join(grid[j][k] if 0<=j<len(grid) and 0<=k<len(grid[0]) else "#"
                   for k in range(x-1,x+2)) for j in range(y-1,y+2))
        for j in range(max(0,y-1),min(len(grid),y+2)):
            for k in range(max(0,x-1),min(len(grid[0]),x+2)):
                premarked[k,j]=grid[j][k]
    mem=tuple("".join(premarked.get((k,j),"?") for k in range(len(grid[0]))) for j in range(len(grid)))
    gx,gy=next((k,j) for j,row in enumerate(grid) for k,v in enumerate(row) if v=="B")
    px,py=path[-2]
    last=next(m for m in MOVES if m.value==(x-px,y-py))
    return BlindView(mem,win,(x,y),gx-x,gy-y,None,None,last,True),visits


def main():
    out=RUNS/"FL00b"
    out.mkdir(exist_ok=False)
    findings={}
    v,a=observe((".F","RB"),[(0,0),(1,1)])
    w,b=observe((".F","RB"),[(0,0),(1,0),(0,0),(1,1)])
    # In this array each station is one native move from B.
    from dataclasses import replace
    v,w=[replace(q,fuel_distance=1,repair_distance=1) for q in (v,w)]
    assert v==w and a["F"]==0 and b["F"]==1
    assert all(not c[2] and not c[3] for c in certificate(v))
    findings["identical_observation"]=dict(visits=[a,b],certificate=certificate(v))
    for k,g in enumerate("FR"):
        grid=("...","."+g+".","..B")
        for path in ([(0,0),(1,1)],[(0,0),(1,1),(2,2)]):
            view,truth=observe(grid,path)
            distance=len(path)-2
            view=replace(view,**{("fuel_distance","repair_distance")[k]:distance})
            flags=certificate(view)[k]
            assert truth[g]==1 and flags[2] and flags[4] and not flags[3]
            findings[g+str(len(path))]=dict(path=path,flags=flags)
    save(out/"summary.json",findings)


if __name__=="__main__":
    main()
