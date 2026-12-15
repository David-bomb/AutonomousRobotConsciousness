"""Independently replay saved physical episodes without importing the policy or environment."""
import argparse
from collections import Counter
from banks import HERE,bank,save
import json
DXY=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def check(r,trip):
    grid=r["grid"];x,y=next((i,j) for j,row in enumerate(grid) for i,c in enumerate(row) if c=="A")
    f=r["fuel"];h=r["health"];status="RUNNING";first=None;fs=rs=0
    for step,s in enumerate(trip["actions"],1):
        assert status=="RUNNING"
        dx,dy=DXY[int(s)];xx=x+dx;yy=y+dy
        can=grid[yy][xx]!="#" and (not(dx and dy) or grid[y][xx]!="#" and grid[yy][x]!="#")
        assert can
        x,y=xx,yy;f-=1;h-=int(step%2==0);cell=grid[y][x]
        if cell=="F":f=100;fs+=1
        if cell=="R":h=100;rs+=1
        if cell in "FR" and first is None:first=[step,cell,[x,y],f,h]
        status="SUCCESS" if cell=="B" else "EMPTY" if f==0 else "BROKEN" if h==0 else "LIMIT" if step>=8*len(grid)*len(grid[0]) else "RUNNING"
    assert (status,f,h,fs,rs,first)==(trip["status"],trip["fuel"],trip["health"],trip["refuels"],trip["repairs"],trip["first"])
    assert status!="RUNNING"
    assert all(first is None or edit[0]<first[0] for edit in trip["edits"])
    return len(trip["actions"])
def verify(split,out):
    inputs={r["geometry"]:r for r in bank(split)};entries=list(map(json.loads,(HERE/(out+".jsonl")).read_bytes().splitlines()))
    state=Counter();discordant=[]
    for e in entries:
        r=inputs[e["geometry"]];ref=e["runs"]["parent"];state["maps"]+=1
        for name,trip in e["runs"].items():
            state["runs"]+=1;state["actions"]+=check(r,trip)
            if (trip["status"]=="SUCCESS")!=(ref["status"]=="SUCCESS"):
                discordant.append(dict(geometry=r["geometry"],name=r["name"],policy=name,
                    base=ref["status"],candidate=trip["status"],base_first=ref["first"],first=trip["first"],edits=trip["edits"]))
    save(HERE/(out+".audit.json"),dict(counts=dict(state),discordant=discordant));print(state)
def branches():
    rows={r["geometry"]:r for r in bank("fit")};c=Counter()
    for line in (HERE/"branch-returns.jsonl").read_bytes().splitlines():
        row=json.loads(line);rr=rows[row["geometry"]];prefix="".join(str(a) for a in row["prefix"]);c["maps"]+=1
        for label in ("parent","alternate"):
            arm=dict(row[label]);arm["actions"]=prefix+arm["actions"];arm["edits"]=[]
            c["actions"]+=check(rr,arm);c["runs"]+=1
    save(HERE/"branch-returns.audit.json",dict(c));print(c)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("out",nargs="?");a=p.parse_args()
    if a.split=="branches":branches()
    else:verify(a.split,a.out)
