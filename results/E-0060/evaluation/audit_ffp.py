"""Audit E60's approved, already recorded FF-P transitions without calling any actor."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
from repeat_causal import ROOT, sha, save, load, lines

OFF=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def advance(g,state,a):
    x,y,f,h,t=state; dx,dy=OFF[a];nx,ny=x+dx,y+dy; t+=1;f-=1;h-=int(t%2==0)
    access=0<=nx<len(g[0]) and 0<=ny<len(g) and "#" not in (g[ny][nx],g[ny][x],g[y][nx])
    rf=rp=0
    if access:
        x,y=nx,ny
        if g[y][x]=="F":rf=1;f=100
        if g[y][x]=="R":rp=1;h=100
    term="SUCCESS" if g[y][x]=="B" else "EMPTY" if f==0 else "BROKEN" if h==0 else "LIMIT" if t>=8*len(g)*len(g[0]) else None
    return (x,y,f,h,t),term,rf,rp,access
def physical(case,row):
    g=case["grid"]
    x,y=next((x,y) for y,s in enumerate(g) for x,t in enumerate(s) if t=="A")
    state=(x,y,case["fuel"],case["health"],0)
    states=[];term=None;refuels=repairs=0
    for ch in row["moves"]:
        assert term is None
        states.append(state)
        state,term,rf,rp,_=advance(g,state,int(ch))
        refuels+=rf;repairs+=rp
    assert row["name"]==case["name"] and row["status"]==term and bool(row["success"])==(term=="SUCCESS")
    assert len(states)==row["steps"] and row["refuels"]==refuels and row["repairs"]==repairs
    return states
def options(g,state,n):
    results=[]
    for a in range(8):
        s,t,*_=advance(g,state,a)
        if t:
            results.append(1 if t=="SUCCESS" else -1);continue
        frontier={s};hit=-1
        for distance in range(2,n+1):
            nxt=set();found=False
            for q in frontier:
                for command in range(8):
                    future,term,*_=advance(g,q,command)
                    if term=="SUCCESS":found=True;break
                    if term is None:nxt.add(future)
                if found:break
            if found:
                hit=distance;break
            frontier=nxt
        results.append(hit)
    return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-list",required=True,type=Path,help="attested E60 public proposal or positive roster")
    args=parser.parse_args()
    src=ROOT/"results/E-0060/runs/FF-P"
    ref=load(src/"result.json")
    roster=load(args.approved_list)
    names=load(src/"panel.json"); assert len(names)==100 and set(names)<=set(roster["train"])
    path=ROOT/"results/E-0020/train-t01/train.jsonl"
    assert sha(path)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    allow=set(names);cases={}
    with path.open("rb") as f:
        for line in f:
            name=re.search(rb'"name"\s*:\s*"([^"]+)"',line).group(1).decode()
            if name in allow:cases[name]=json.loads(line)
    assert cases.keys()==allow
    stats=Counter();fam=Counter()
    for r in lines(src/"maps.jsonl"):
        name=r["name"];case=cases[name];raw=src/name/"branches.json.gz"
        assert sha(raw)==r["raw_sha"]
        with gzip.open(raw,"rt",encoding="utf-8") as f:d=json.load(f)
        root=d["root"];states=physical(case,root);stats["root_episodes"]+=1
        assert list(map(list,states))==d["states"]
        jobs=[]
        if d["fatal"]:
            assert not r["success"]
            fatal=d["fatal"];k=fatal["t"]
            assert list(states[k])==fatal["state"] and int(root["moves"][k])==fatal["chosen"] and fatal["options"][fatal["chosen"]]==-1
            g=case["grid"]
            legal=[i for i,v in enumerate(fatal["options"]) if v>0 and advance(g,states[k],i)[4]]
            assert set(legal)==set(fatal["legal_live"])=={v["first"] for v in d["branches"]}
            assert fatal["next_options"] is None or max(fatal["next_options"])<=0
            singles=[];doubles={}
            for b in d["branches"]:
                branch=b["trip"];a=b["first"]
                assert branch["moves"][:k+1]==root["moves"][:k]+str(a)
                ss=physical(case,branch);stats["first_branches"]+=1
                if branch["success"]:singles.append(a)
                second=b["boundary"]
                if second:
                    j=second["t"];assert j>k and list(ss[j])==second["state"] and not branch["success"]
                    assert int(branch["moves"][j])==second["chosen"] and second["options"][second["chosen"]]==-1
                    assert set(second["legal_live"])=={c["second"] for c in b["children"]}
                    for c in b["children"]:
                        physical(case,c["trip"]);stats["second_branches"]+=1
                        assert c["trip"]["moves"][:j+1]==branch["moves"][:j]+str(c["second"])
                        if c["trip"]["success"]:doubles.setdefault(str(a),[]).append(c["second"])
            assert sorted(singles)==sorted(d["singles"]) and doubles==d["doubles"] and not (singles and doubles)
            stats["singles"]+=bool(singles);stats["doubles"]+=bool(doubles);stats["root_failures"]+=1
            if fam[r["family"]]<2:
                fam[r["family"]]+=1
                truth=options(g,states[k],5)
                assert [v if 1<=v<=5 else -1 for v in fatal["options"]]==truth
                stats["bounded_action_checks"]+=8
        ex=d["examples"]
        f,u=ex["focus"],ex["uniform"]
        assert len(f["positions"])==len(u["positions"])==5 and f["positions"][:3]==u["positions"][:3]
        if root["success"]:assert f["positions"]==u["positions"]
        stats["examples_per_arm"]+=5
    assert stats["root_episodes"]==ref["n"] and stats["singles"]==ref["single"] and stats["doubles"]==ref["double"]
    report=dict(counts=stats,roster=sha(args.approved_list),phase_result=sha(src/"result.json"),primary=sha(src/"maps.jsonl"),script=sha(Path(__file__)))
    save(ROOT/"results/E-0060/evaluation/ff-p-independent-audit.json",report)
    print(report)
if __name__=="__main__":main()
