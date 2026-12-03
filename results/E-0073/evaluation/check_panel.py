"""Reconcile CG01 from the pinned T01-fit panel, witness prefixes and a fresh distance calculation."""
from collections import Counter,deque
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean

HERE=Path(__file__).resolve().parent
BR=HERE.parent
R=BR.parent
MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def subset(path,names):
    with path.open("rb") as f:
        for line in f:
            k=re.search(rb'"name"\s*:\s*"([^"]+)"',line).group(1).decode("ascii")
            if k in names:
                yield json.loads(line)

def fit_by_family():
    train=R/"E-0020/train-t01/train.jsonl"
    split=R/"E-0047/runs/J01/split.json"
    assert sha(train)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    assert sha(split)=="3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a"
    fit={s for s,g in read(split).items() if g=="fit"}
    groups={}
    for row in subset(train,fit):
        groups.setdefault(row["family"],[]).append(row["name"])
    assert len(groups)==10 and all(len(g)==720 for g in groups.values())
    return groups

def order(seed,names):
    return sorted(names,key=lambda n:sha256(f"{seed}/{n}".encode()).digest())

def expected_names():
    groups=fit_by_family()
    panel=order(7301,groups["trees"])[:24]+order(7301,groups["mazes"])[:24]
    split=[set(groups["trees"]),set(groups["mazes"]),set(n for g,ss in groups.items() if g not in ("trees","mazes") for n in ss)]
    bins=[order(7302,ss.difference(panel)) for ss in split]
    training=[val for j in range(66) for rr,k in zip(bins,(3,3,2)) for val in rr[j*k:(j+1)*k]]
    return panel,training

def geometry(grid):
    road={(x,y) for y,row in enumerate(grid) for x,s in enumerate(row) if s!="#"}
    adj={}
    for x,y in road:
        adj[x,y]=[(i,(x+dx,y+dy)) for i,(dx,dy) in enumerate(MOVES) if (x+dx,y+dy) in road and
                  (not dx or not dy or ((x+dx,y) in road and (x,y+dy) in road))]
    return adj

def distances(adj,sources):
    d=dict.fromkeys(sources,0)
    todo=deque(d)
    while todo:
        v=todo.popleft()
        for _,w in adj[v]:
            if w not in d:
                d[w]=1+d[v]
                todo.append(w)
    return d

def main():
    panel,_=expected_names()
    wit=R/"E-0020/train-t01/custodian/routes.jsonl"
    assert sha(wit)=="c82cbdbb2b87bb74a72fc130afb4b23abab852e05fc03187c890417542dd34c9"
    bank={r["name"]:r for r in subset(R/"E-0020/train-t01/train.jsonl",set(panel))}
    paths={r["name"]:r["path"] for r in subset(wit,set(panel))}
    out=BR/"runs/CG01"
    records=[json.loads(line) for line in (out/"maps.jsonl").read_bytes().splitlines()]
    assert [r["name"] for r in records]==panel
    all_views=[]
    cyclic=Counter()
    for r in records:
        raw=bank[r["name"]]
        grid=raw["grid"]
        path=paths[r["name"]]
        w=len(grid[0])
        adj=geometry(grid)
        assert bool(sum(len(es) for es in adj.values())//2>=len(adj))==r["truth_cyclic"]
        cyclic[r["family"]]+=int(r["truth_cyclic"])
        sensors=[distances(adj,[(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c==kind]) for kind in "FR"]
        depths=[min(len(path)-2,int(f*(len(path)-1))) for f in (.15,.55)]
        assert [v["step"] for v in r["views"]]==depths
        commands=[str(MOVES.index((b[0]-a[0],b[1]-a[1]))) for a,b in zip(path,path[1:depths[-1]+1])]
        assert "".join(commands)==r["witness_commands"]
        for v in r["views"]:
            pos=tuple(v["pos"])
            assert pos==tuple(path[v["step"]]) and v["readings"]==[ss.get(pos) for ss in sensors]
            target=(v["target"]%w,v["target"]//w)
            dist=distances(adj,[target])
            correct={i for i,next_pos in adj[pos] if dist[next_pos]+1==dist[pos]}
            assert correct==set(v["correct"])
            assert v["U"]["eligible"]==v["G"]["eligible"]
            for arm in "UG":
                a=v[arm]
                assert a["eligible"]==(a["reason"] in ("extinct","sample"))
                p=a["proposal"]
                assert all(0<=q<=1+1e-6 for q in p) and abs(sum(p)-1)<1e-6
                assert abs(a["mass"]-sum(p[i] for i in correct))<1e-6
                assert a["top"]==max(range(8),key=p.__getitem__) and a["accuracy"]==int(a["top"] in correct)
            all_views.append(v)
    eligible=[v for v in all_views if v["U"]["eligible"]]
    result=read(out/"result.json")
    grouped={"all":all_views,"eligible":eligible,"both_alive":[v for v in all_views if all(v[a]["reason"]=="sample" for a in "UG")],
             "fixed":[v for v in all_views if v["U"]["reason"]=="fixed"]}
    for key,vs in grouped.items():
        assert len(vs)==result[key]["n"]
        if vs:
            delta=mean(v["G"]["mass"]-v["U"]["mass"] for v in vs)
            assert abs(result[key]["G_minus_U"]-delta)<1e-8
    audit=dict(maps=len(panel),views=len(all_views),eligible=len(eligible),threshold=.02,physical_cyclic_maps=cyclic,
               eligible_U=mean(v["U"]["mass"] for v in eligible),eligible_G=mean(v["G"]["mass"] for v in eligible),
               G_minus_U=result["eligible"]["G_minus_U"],eligible_top1_disagree=result["eligible"]["top_disagree"],
               counts=result["counts"],wrong_or_missing_labels=0,maps_sha256=sha(out/"maps.jsonl"))
    with (HERE/"CG01-audit.json").open("x",encoding="utf-8") as file:
        json.dump(audit,file,indent=2)
        file.write("\n")
    print(json.dumps(audit))

if __name__=="__main__":
    main()
