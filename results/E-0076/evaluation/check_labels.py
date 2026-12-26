"""Independently verify names, public prefixes, physical service labels and the conservative inverse at all sampled ticks."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
from check_inverse import HERE,BR,ROOT,BlindView,MOVES,OFF,prefix
sys.path.insert(0,str(BR))
from inverse76 import infer
R=BR.parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]
def explicit_names():
    path=R/"E-0060/evaluation/proposed-public-names.json"
    split=R/"E-0047/runs/J01/split.json"
    assert sha(path)=="5ad65decad0da3effb59fd580efec5f1b1279103b04cb9f430b0633ef9092e2a" and sha(split)=="3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a"
    allowed=set(sum(read(path).values(),[]))
    groups={}
    for n,g in read(split).items():
        if n in allowed and g=="fit":
            groups.setdefault(n.rsplit("-",2)[-2],[]).append(n)
    assert len(groups)==10 and all(len(g)==275 for g in groups.values())
    bins=[sorted(groups[f],key=lambda n:hashlib.sha256(("76001/"+n).encode()).digest()) for f in sorted(groups)]
    return {k:[n for group in zip(*(s[a:b] for s in bins)) for n in group] for k,a,b in (("train",0,80),("diag",80,100),("rl",100,120))}
def fetch(names):
    bank=R/"E-0020/train-t01/train.jsonl"
    assert sha(bank)=="ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3"
    wanted=set(names)
    found={}
    with bank.open("rb") as f:
        for line in f:
            n=re.search(rb'"name"\s*:\s*"([^"]+)"',line)[1].decode("ascii")
            if n in wanted:
                found[n]=json.loads(line)
    assert set(found)==wanted
    return found
def audit(tag):
    out=BR/"runs"/tag
    names=read(out/"panel.json")
    plan=explicit_names()
    assert names==(plan["diag"] if tag=="P-X" else plan["train"][:100] if tag=="P-P" else plan["train"][100:] if names else [])
    bank=fetch(names)
    log=rows(out/"maps.jsonl")
    assert [r["name"] for r in log]==names
    totals=Counter()
    for r in log:
        case=bank[r["name"]]
        grid=tuple(z.replace("A",".") for z in case["grid"])
        w,h=len(grid[0]),len(grid)
        origin=next((x,y) for y,line in enumerate(case["grid"]) for x,c in enumerate(line) if c=="A")
        gx,gy=next((x,y) for y,line in enumerate(grid) for x,c in enumerate(line) if c=="B")
        mem=[[c if c in "FR" else "?" for c in line] for line in grid]
        pos=origin
        last=moved=None
        k=visited=0
        events=[]
        labels=dict(zip(r["ticks"],r["labels"]))
        n=len(r["moves"])
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(("76002/"+r["name"]).encode()).digest()[:8],"big"))
        assert r["ticks"]==[int(rng.integers(i*n//8,max(i*n//8+1,(i+1)*n//8))) for i in range(8)]
        file=out/(r["name"]+".npz")
        assert sha(file)==r["sha"]
        with np.load(file,allow_pickle=False) as data:
            options,targets,legals=data["options"],data["target"],data["legal"]
            for i,(t,lbl) in enumerate(zip(r["ticks"],r["labels"])):
                feasible=legals[i]&(options[i]>0)
                correct=feasible&(options[i]==options[i][feasible].min()) if feasible.any() else np.eye(8,dtype=bool)[int(r["moves"][t])]
                assert np.array_equal(targets[i],correct)
            assert np.array_equal(data["graph"][:,:,:58],data["replay"][:,:,:58])
            assert np.array_equal(data["graph"][:,0,58],data["replay"][:,0,58])
        for t,act in enumerate(map(int,r["moves"])):
            x,y=pos
            window=[]
            for j in range(y-1,y+2):
                line=""
                for i in range(x-1,x+2):
                    c=grid[j][i] if 0<=i<w and 0<=j<h else "#"
                    if 0<=i<w and 0<=j<h:mem[j][i]=c
                    line+=c
                window.append(line)
            view=BlindView(tuple("".join(z) for z in mem),tuple(window),pos,gx-x,gy-y,None,None,last,moved)
            phase=sum(c in ".#B" for line in view.memory for c in line)>=18
            if not phase:
                assert prefix(view)==act
            if t in labels:
                lbl=labels[t]
                assert (lbl["true_start"],lbl["current"],lbl["true_last"],lbl["true_ever"],lbl["phase2"])==(origin[1]*w+origin[0],y*w+x,k,visited,phase)
                table,diag=infer(view)
                start=lbl["true_start"]
                for arm in ("graph","replay"):
                    candidates=np.flatnonzero(table[:,0] if arm=="graph" else (table[:,2]|table[:,3]))
                    stat=lbl[arm]
                    assert stat["contains"] and start in candidates and len(candidates)==stat["count"]
                    assert stat["unresolved"]==(int(table[candidates,3].sum()) if arm=="replay" else 0)
                    assert not (stat["mandatory"]&~visited)
                    if stat["proved_single"]:
                        assert arm=="replay" and stat["unresolved"]==0 and len(candidates)==1 and table[start,2]
                if not phase and table[start,2] and not table[start,3]:
                    assert table[start,4]&(1<<k)
            dx,dy=OFF[act]
            moved="#" not in (window[1+dy][1+dx],window[1][1+dx],window[1+dy][1])
            last=MOVES[act]
            if moved:
                pos=x+dx,y+dy
                c=grid[pos[1]][pos[0]]
                if c in "FR":
                    k="FR".index(c)+1
                    visited|=1<<(k-1)
                    events.append((t+1,k))
        for t,lbl in zip(r["ticks"],r["labels"]):
            assert lbl["next_event"]==next((s for time,s in events if time>t),3 if r["success"] else 0)
            totals["rows"]+=1
            g,s=lbl["graph"],lbl["replay"]
            totals["strict"]+=s["count"]<g["count"]
            totals["complete"]+=s["complete"]
            totals["proved_single"]+=s["proved_single"]
            totals["after"]+=lbl["phase2"]
            if s["complete"]:
                for arm in ("graph","replay"):
                    totals["complete_correct_"+arm]+=np.argmax(lbl[arm]["last"])==lbl["true_last"]
        totals["distinct_ticks"]+=len(labels)
    result=dict(tag=tag,maps=len(names),counts={k:int(v) for k,v in totals.items()},log_sha256=sha(out/"maps.jsonl"))
    with (HERE/(tag+"-audit.json")).open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    audit(sys.argv[1])
