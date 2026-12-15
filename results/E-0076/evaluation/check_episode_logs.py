"""Check recorded PPO traces against public T01 geometry, prefix and physical accounting."""
from collections import Counter
import json
from check_labels import HERE,BR,fetch,explicit_names,OFF,read

def verify(case, record):
    grid=tuple(row.replace("A",".") for row in case["grid"])
    h,w=len(grid),len(grid[0])
    x,y=next((x,y) for y,row in enumerate(case["grid"]) for x,c in enumerate(row) if c=="A")
    discovered=set()
    fuel,health=case["fuel"],case["health"]
    refuels=repairs=post=0
    status="RUNNING"
    for tick,action in enumerate(map(int,record["moves"]),1):
        assert status=="RUNNING"
        discovered.update((i,j) for i in range(max(0,x-1),min(w,x+2)) for j in range(max(0,y-1),min(h,y+2))
                          if grid[j][i] in ".#B")
        post+=len(discovered)>=18
        dx,dy=OFF[action]
        nx,ny=x+dx,y+dy
        moved=0<=nx<w and 0<=ny<h and "#" not in (grid[y][nx],grid[ny][x],grid[ny][nx])
        fuel-=1
        health-=int(tick%2==0)
        if moved:
            x,y=nx,ny
            if grid[y][x]=="R":
                health=100
                repairs+=1
            if grid[y][x]=="F":
                fuel=100
                refuels+=1
        if grid[y][x]=="B":
            status="SUCCESS"
        elif not fuel:
            status="EMPTY"
        elif not health:
            status="BROKEN"
        elif tick>=8*w*h:
            status="LIMIT"
    assert (status,len(record["moves"]),post,repairs,refuels)==tuple(record[k] for k in ("status","steps","accepted","repairs","refuels"))
    return post

def main():
    names=explicit_names()["rl"]
    bank=fetch(names)
    counts=Counter()
    for i in range(1,21):
        phase="P-RP" if i==1 else "P-RT"
        records=read(BR/"runs"/phase/f"episodes-{i:02}.json")
        for r in records:
            counts["trainable"]+=verify(bank[r["name"]],r)
            counts["steps"]+=r["steps"]
            counts[r["status"]]+=1
    assert sum(counts.get(k,0) for k in ("SUCCESS","EMPTY","BROKEN","LIMIT"))==200
    result=dict(maps=200,**counts)
    with (HERE/"PPO-physics-audit.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
