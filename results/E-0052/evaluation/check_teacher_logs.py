"""Verify D-MATH, D-REPLAY and witness prefixes in their saved primary logs."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
BRANCH=HERE.parent
RESULTS=BRANCH.parent
sys.path.insert(0,str(RESULTS.parent))
from maze.grid import destination
from maze.interface import Move


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def object_at(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def select(path,names):
    result={}
    with path.open("rb") as f:
        for line in f:
            name=re.search(rb'"name"\s*:\s*"([^"]+)"',line)[1].decode("ascii")
            if name in names:
                result[name]=json.loads(line)
    assert set(result)==set(names)
    return result


def main():
    m=BRANCH/"runs/D-MATH"
    x=BRANCH/"runs/D-REPLAY"
    math=object_at(m/"result.json")
    assert digest(m/"cases.jsonl")==math["rows_sha"]
    small=[v for v in lines(m/"cases.jsonl") if isinstance(v["id"],int)]
    assert len(small)==247 and all(len(v["oracle"])==8 and v["oracle"]==v["bfs"] for v in small)
    report=object_at(x/"result.json")
    for key,file in (("trace_sha","episodes.jsonl"),("witness_sha","witness.jsonl"),("split","maps.json")):
        assert report[key]==digest(x/file)
    maps=object_at(x/"maps.json")
    pins=maps["files"]
    bank=RESULTS/"E-0020/train-t01/train.jsonl"
    split=RESULTS/"E-0047/runs/J01/split.json"
    refs=RESULTS/"E-0041/runs/Y01L/labels.jsonl"
    assert all(digest(p)==pins[p.name] for p in (bank,split,refs))
    groups={}
    for name,value in object_at(split).items():
        if value=="fit":
            groups.setdefault(name.rsplit("-",2)[-2],[]).append(name)
    assert len(groups)==10 and all(len(g)==720 for g in groups.values())
    names=[n for f in sorted(groups) for n in sorted(groups[f],key=lambda s:sha256(("52001/"+s).encode()).digest())[:10]]
    assert names==maps["names"]
    data=select(bank,names)
    witnesses=select(refs,names)
    eps=lines(x/"episodes.jsonl")
    wits=lines(x/"witness.jsonl")
    assert [r["name"] for r in eps]==[r["name"] for r in wits]==names
    moves=tuple(Move)
    waits=steps=wsteps=0
    for ep,w in zip(eps,wits,strict=True):
        case=data[ep["name"]]
        grid=tuple(case["grid"])
        start=next((x,y) for y,row in enumerate(grid) for x,ch in enumerate(row) if ch=="A")
        route=[tuple(p) for p in witnesses[ep["name"]]["path"]]
        assert route[0]==start and grid[route[-1][1]][route[-1][0]]=="B"
        assert len(w["checks"])==len(route)-1==w["steps"] and w["status"]=="SUCCESS"
        for i,k in enumerate(w["checks"]):
            assert tuple(k["p"])==route[i] and k["i"]==i and k["remaining"]==w["steps"]-i
            assert destination(grid,route[i],moves[k["action"]])==route[i+1]
            assert 0<k["q"][k["action"]] <= k["remaining"]
        n=ep["steps"]
        assert n==ep["start_optimal"]==len(ep["moves"])==len(ep["teacher"]) and ep["witness"]==w["steps"]>=n
        f,h=case["fuel"],case["health"]
        p=start
        fixes=fills=0
        for i,(r,a) in enumerate(zip(ep["teacher"],map(int,ep["moves"]),strict=True)):
            assert (tuple(r["p"]),r["f"],r["h"],r["t"])==(p,f,h,i)
            assert len(r["q"])==8 and r["q"][a]==min(v for v in r["q"] if v>0)==n-i
            q=destination(grid,p,moves[a])
            f-=1
            h-=i%2
            if q is None:
                waits+=1
            else:
                p=q
                if grid[p[1]][p[0]]=="F":
                    f=100
                    fills+=1
                if grid[p[1]][p[0]]=="R":
                    h=100
                    fixes+=1
            if i+1<n:
                assert min(f,h)>0 and grid[p[1]][p[0]]!="B"
        assert ep["status"]=="SUCCESS" and grid[p[1]][p[0]]=="B" and ep["refuels"]==fills and ep["repairs"]==fixes
        steps+=n
        wsteps+=w["steps"]
    assert (steps,wsteps,waits)==(report["physical_steps"],report["witness_steps"],report["forced_waits"])
    result=dict(math_options=len(small)*8,train_maps=len(names),teacher_steps=steps,witness_prefixes=wsteps,
                forced_waits=waits,matched_native_states=steps,trace_sha256=report["trace_sha"],
                witness_sha256=report["witness_sha"],script_sha256=digest(Path(__file__)))
    with (HERE/"teacher-log-audit.json").open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result)


if __name__=="__main__":
    main()
