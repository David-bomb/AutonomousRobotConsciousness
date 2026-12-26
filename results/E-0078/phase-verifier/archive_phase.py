"""AM-PHASE-v0 / AM-PHASE-v. Reconstruct the physics and degree from already saved T01 tapes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
ROOT=EXP.parents[1]
RUN=EXP/"runs"
BANK=ROOT/"results/E-0020/train-t01/train.jsonl"
DIR=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
MODES=("none","junction-only","corridor-only","all")
PINS={"p":"28c1f32e249f468196b37c552aa9973e19e13937c701b5b1213428445c423109",
      "t":"e763c4e08cfee98e932fb337f32e8449ba24aa0ea7acbb45f6f0ce6c8c095ea6"}


def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inspect(row,r):
    g=row["grid"]
    h,w=len(g),len(g[0])
    x,y=next((x,y) for y,s in enumerate(g) for x,c in enumerate(s) if c=="A")
    left,health=row["fuel"],row["health"]
    f=r_count=0
    status="RUNNING"
    prev=None
    degs,dis,rev,actual_reversals=Counter(),Counter(),Counter(),Counter()
    for t,(move,p,o,stored) in enumerate(zip(r["moves"],r["public"],r["oracle"],r["degree"],strict=True),1):
        assert status=="RUNNING"
        def free(dx,dy):
            xx,yy=x+dx,y+dy
            return 0<=xx<w and 0<=yy<h and g[yy][xx]!="#"
        axis=[free(dx,dy) for dx,dy in DIR[:4]]
        corners=[axis[a] and axis[b] and free(*DIR[k]) for k,(a,b) in enumerate(((0,1),(1,2),(2,3),(3,0)),4)]
        leg=axis+corners
        k=sum(leg)
        assert k==int(stored) and leg[int(move)] and leg[int(p)] and leg[int(o)]
        choose=r["mode"]=="all" or (r["mode"]=="corridor-only" and k<3) or (r["mode"]=="junction-only" and k>=3)
        assert move==(o if choose else p)
        degs[str(k)]+=1
        if prev is not None:
            reverse=tuple(-v for v in DIR[prev])
            if DIR[int(move)]==reverse:
                actual_reversals[str(k)]+=1
        if p!=o:
            dis[str(k)]+=1
            if prev is not None:
                for kind,idx in (("public",p),("oracle",o)):
                    if DIR[int(idx)]==reverse:
                        rev[f"{k}/{kind}"]+=1
        dx,dy=DIR[int(move)]
        x,y=x+dx,y+dy
        prev=int(move)
        left-=1
        health-=t%2==0
        c=g[y][x]
        if c=="F":
            left=100
            f+=1
        if c=="R":
            health=100
            r_count+=1
        status=("SUCCESS" if c=="B" else "EMPTY" if left==0 else "BROKEN" if health==0
                else "LIMIT" if t==8*w*h else "RUNNING")
    assert (len(r["moves"]),status,int(status=="SUCCESS"),f,r_count)==(r["steps"],r["status"],r["success"],r["refuels"],r["repairs"])
    assert dis==Counter(r["disagreements"]) and rev==Counter(r["reverse_disagreements"])
    return degs,dis,rev,actual_reversals


def main(pilot):
    parts=("p",) if pilot else ("p","t")
    assert sha(BANK)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    bank=rows(BANK)
    b=read(RUN/"AM-LOCK/split.json")["held"]
    selected={bank[i]["name"]:bank[i] for block in b for i in (block[:1] if pilot else block)}
    anchor={}
    rowset=[]
    pins={}
    for s in parts:
        parent=RUN/f"AM-FACT-{s}/episodes.jsonl"
        assert sha(parent)==PINS[s]
        for r in rows(parent):
            anchor[r["name"],r["mode"]]=r
        p=RUN/f"AM-PHASE-{s}/episodes.jsonl"
        pins[s]=sha(p)
        rowset+=rows(p)
    table={}
    groups={m:[Counter() for _ in range(4)] for m in MODES}
    for r in rowset:
        n,m=r["name"],r["mode"]
        assert n in selected and r["family"]==selected[n]["family"] and m not in table.setdefault(n,{})
        counters=inspect(selected[n],r)
        for group,counts in zip(groups[m],counters):
            group.update(counts)
        if m in ("none","all"):
            prev=anchor[n,("PP" if m=="none" else "PO")]
            assert all(prev[k]==r[k] for k in ("name","family","moves","status","success","steps","refuels","repairs"))
        table[n][m]=r["success"]
    assert set(table)==set(selected) and all(set(g)==set(MODES) for g in table.values())
    sums={m:sum(r[m] for r in table.values()) for m in MODES}
    author=read(RUN/f"AM-PHASE-{parts[-1]}/result.json")
    assert sums==author["scores"]
    for m in MODES:
        reference=author["by_degree"][m]
        assert all(groups[m][i]==Counter(reference[k]) for i,k in enumerate(("visits","disagreements","reverse_disagreements")))
    families={f:{m:sum(g[m] for n,g in table.items() if selected[n]["family"]==f) for m in MODES}
              for f in sorted({r["family"] for r in selected.values()})}
    assert families==author["families"]
    pairs={m:dict(gained=[n for n,r in table.items() if r[m]>r["none"]],
                  lost=[n for n,r in table.items() if r[m]<r["none"]]) for m in MODES[1:]}
    for m in pairs:
        assert all(set(v)==set(author["pairs"][m][k]) for k,v in pairs[m].items())
    result=dict(maps=len(table),rides=len(rowset),steps=sum(r["steps"] for r in rowset),scores=sums,families=families,
                interaction=sums["all"]+sums["none"]-sums["junction-only"]-sums["corridor-only"],
                both_anchors_exact=True,tapes_sha=pins,by_map=table,relative_to_none=pairs,
                degrees={m:dict(zip(("visits","discord","reverse_disagreements","executed_reversals"),v)) for m,v in groups.items()})
    assert result["steps"]==author["commands"] and result["interaction"]==author["interaction"]
    dest=HERE/("AM-PHASE-v0.json" if pilot else "AM-PHASE-aggregate.json")
    with dest.open("x",encoding="utf-8") as file:
        json.dump(result,file,ensure_ascii=False,indent=2)


if __name__=="__main__":
    if sys.argv[1:] not in (["pilot"],["full"]):
        raise SystemExit("use pilot or full")
    main(sys.argv[1:]==["pilot"])
