"""Audit FL05 independently from the producer's evaluator using the frozen strings."""
import hashlib
import json
from pathlib import Path
from collections import Counter

ROOT=Path("C:/Users/David/University/Diplom")
EX=ROOT/"results/E-0048"
OUT=EX/"evaluation/FL05"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    raw=[json.loads(line) for line in p.read_bytes().splitlines()]
    names={r["name"]:r for r in raw}
    assert len(raw)==len(names)==100
    return names
def save(p,obj):
    with p.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2)
def physics(case,moves):
    g=case["grid"];h,w=len(g),len(g[0]);f,hp=case["fuel"],case["health"]
    x,y=next((x,y) for y,row in enumerate(g) for x,t in enumerate(row) if t=="A")
    offsets=[(0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)]
    refuels=repairs=0
    for tick,cmd in enumerate(moves,1):
        dx,dy=offsets[int(cmd)];nx,ny=x+dx,y+dy
        f-=1;hp-=tick%2==0
        if 0<=nx<w and 0<=ny<h and "#" not in (g[ny][nx],g[ny][x],g[y][nx]):
            x,y=nx,ny
            if g[y][x]=="F":
                refuels+=1;f=100
            elif g[y][x]=="R":
                repairs+=1;hp=100
        term="SUCCESS" if g[y][x]=="B" else "EMPTY" if f==0 else "BROKEN" if hp==0 else "LIMIT" if tick==8*h*w else None
        if term:
            assert tick==len(moves)
            return term,tick,refuels,repairs
    raise AssertionError("trajectory stopped before native terminal")
frozen=json.loads((EX/"freeze.json").read_bytes())
assert sha(DEV)==frozen["dev"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
for path,digest in frozen["files"].items():
    assert sha(EX/path)==digest,path
dev=rows(DEV)
author=rows(EX/"runs/FL04G/episodes.jsonl"); replay=rows(EX/"runs/FL05/episodes.jsonl")
assert dev.keys()==author.keys()==replay.keys()
reasons=Counter();families=Counter();steps=0
with (OUT/"episodes-audited.jsonl").open("x",encoding="utf-8") as file:
    for name,r in replay.items():
        case=dev[name];ref=author[name]
        status,n,nf,nr=physics(case,r["moves"])
        w=int(status=="SUCCESS");reward=w-.0005*min(n,150)
        assert r["exact"] and r["moves"]==ref["moves"]
        assert status==r["status"]==ref["status"] and n==r["steps"]==ref["steps"]
        assert w==int(ref["success"]) and reward==ref["reward"] and case["family"]==ref["family"] and ref["seed"] is None
        reasons[status]+=1;families[case["family"]]+=w;steps+=n
        file.write(json.dumps(dict(name=name,family=case["family"],status=status,steps=n,moves=r["moves"],
                                   reward=reward,refuels=nf,repairs=nr))+"\n")
summary=dict(score=reasons["SUCCESS"],n=len(dev),commands=steps,reasons=reasons,families=families,exact=100,
             dev=sha(DEV),freeze=sha(EX/"freeze.json"),weights=sha(EX/frozen["weights"]),
             reference=sha(EX/"runs/FL04G/episodes.jsonl"),replay=sha(EX/"runs/FL05/episodes.jsonl"),
             audited=sha(OUT/"episodes-audited.jsonl"),verifier=sha(Path(__file__)))
save(OUT/"audit.json",summary)
print(json.dumps(summary))
