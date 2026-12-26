"""Compare joint wall assignments with exhaustive small maps and independent physical BFS."""
import argparse
from collections import Counter,deque
from itertools import product
import json
import sys
import numpy as np
from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from joint_constraints import query,solver_library
from first_refuel import no_prior_fuel

def flood(layout,w,h,kind):
    sites=[p for p,c in enumerate(layout) if c==ord(kind)]
    d=[99999]*len(layout);todo=deque(sites)
    for s in sites:d[s]=0
    while todo:
        p=todo.popleft();x,y=p%w,p//w
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                xx,yy=x+dx,y+dy
                if not(0<=xx<w and 0<=yy<h):continue
                q=w*yy+xx
                if d[q]<=d[p]+1:continue
                if any(layout[j]==ord("#") for j in (q,yy*w+x,y*w+xx)):continue
                d[q]=d[p]+1;todo.append(q)
    return d

def check_witness(layout,raw,w,h,p,prev,goal,fd,rd,pf,pr,q,k,joint):
    assert all(c==ord("?") or ((c==ord("#"))==(layout[i]==ord("#"))) for i,c in enumerate(raw))
    f=flood(layout,w,h,"F");r=flood(layout,w,h,"R")
    assert f[p]==fd and f[q]<=k
    if joint:assert r[p]==rd and (pf<0 or f[prev]==pf) and (pr<0 or r[prev]==pr)

def toy():
    rng=np.random.default_rng(29113691);counts=Counter()
    for index in range(18):
        w,h=7,7;grid=np.full((h,w),"#","U1");grid[1:-1,1:-1]="."
        pts=list(np.flatnonzero(grid.ravel()=="."))
        pick=rng.choice(pts,12,replace=False)
        grid.ravel()[pick[:6]]=list("ABFFRR");grid.ravel()[pick[6:9]]="#"
        truth="".join(grid.ravel()).encode()
        p,goal,prev,q=map(int,[pick[0],pick[1],pick[9],pick[10]])
        f=flood(truth,w,h,"F");r=flood(truth,w,h,"R")
        if max(f[p],f[q],r[p],r[prev],f[prev])>40:continue
        reveal=bytearray(truth);hide=rng.choice([u for u in pts if u not in pick[:6] and u not in (prev,q)],8,replace=False)
        for u in hide:reveal[u]=ord("?")
        alternatives=[]
        for bits in product((ord("#"),ord(".")),repeat=len(hide)):
            sim=reveal.copy()
            for i,b in zip(hide,bits):sim[i]=b
            ff=flood(sim,w,h,"F");rr=flood(sim,w,h,"R")
            alternatives.append((ff[p],rr[p],ff[prev],rr[prev],ff[q]))
        for joint in (False,True):
            for k in range(max(0,f[q]-2),f[q]+2):
                for shift in (0,1):
                    measures=(f[p],r[p],f[prev],r[prev]+shift)
                    expected=any(x[0]==measures[0] and (not joint or x[:4]==measures) and x[4]<=k for x in alternatives)
                    result,witness,_=query(bytes(reveal),w,h,p,prev,goal,*measures,q,k,joint,200000,False)
                    assert result==("sat" if expected else "unsat"),(index,result,expected,k,measures)
                    if witness:check_witness(witness,reveal,w,h,p,prev,goal,*measures,q,k,joint)
                    counts[result]+=1
        counts.update(boards=1,completions=len(alternatives))
    return counts

def real(start,end):
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    points=json.loads((SURVEY/"capacity-worlds-audit.json").read_bytes())["records"]
    folder=SURVEY/"joint-constraint-cases";folder.mkdir(exist_ok=True)
    for n in range(start,min(end,len(points))):
        of=folder/f"{n:04}.json"
        if of.exists():continue
        rec=points[n];idx,t=rec["index"],rec["step"]
        row=json.loads(raw[idx]);b=Board(row);trip=Trip(b);w=b.width;prev=trip.p;pf=pr=-1
        log=bytes.fromhex(json.loads((SURVEY/"late-opportunity-data"/f"{idx:05}.json").read_bytes())["base"]["actions"])
        for a in log[:t]:
            _,_,_,_,_,pf,pr,_,_=trip.snapshot();prev=trip.p;trip.step(a)
        _,_,_,fuel,hp,fd,rd,_,_=trip.snapshot();memory=bytes(trip.memory);own=log[t]
        board=tuple(memory[j:j+w].decode() for j in range(0,len(memory),w))
        first=no_prior_fuel(board,(trip.p%w,trip.p//w),fuel)
        tests={};witnesses={}
        if first and 0<=fuel-fd<=1:
            assert not trip.services["F"];legal=b.table[trip.p]
            for a,q in enumerate(legal):
                if q==trip.p:continue
                actual=b.lengths["F"][q]<=fuel-1
                answers=[]
                for joint in (False,True):
                    result,witness,variables=query(memory,w,b.height,trip.p,prev,b.goal,fd,rd,pf,pr,q,fuel-1,joint,50000)
                    if actual:assert result!="unsat",(n,a,joint)
                    if witness:
                        check_witness(witness,memory,w,b.height,trip.p,prev,b.goal,fd,rd,pf,pr,q,fuel-1,joint)
                        witnesses[f"{a}-{int(joint)}"]=witness.decode()
                    answers.append([result,variables])
                assert not(answers[0][0]=="unsat" and answers[1][0]=="sat")
                tests[a]=dict(actual=actual,answers=answers)
        put(of,encode(dict(n=n,index=idx,step=t,tag=rec["tag"],first=first,slack=fuel-fd,own=own,
                           tests=tests,w=w,h=b.height,witnesses=witnesses)))
        if (n+1)%50==0:print(n+1,flush=True)

def summary():
    folder=SURVEY/"joint-constraint-cases";files=sorted(folder.glob("*.json"));assert len(files)==368
    groups={}
    for path in files:
        r=json.loads(path.read_bytes())
        for a,v in r["tests"].items():
            scope="own" if int(a)==r["own"] else "alternative"
            g=groups.setdefault(r["tag"]+"/"+scope,Counter())
            single,joint=(z[0] for z in v["answers"])
            g.update(actions=1,actual_allowed=int(v["actual"]),single_unsat=int(single=="unsat"),
                     joint_unsat=int(joint=="unsat"),joint_unknown=int(joint=="unknown"),
                     additional=int(single!="unsat" and joint=="unsat"),joint_sat=int(joint=="sat"))
    from pack_selection_runs import archive
    archive("joint-constraint-witnesses",files)
    put(SURVEY/"joint-constraint-audit.json",encode(dict(groups=groups,small=json.loads((SURVEY/"joint-small.json").read_bytes()),
                plan=digest(HERE/"joint-constraints-plan.json"),source=digest(SURVEY/"joint_constraints.py"),
                archive=digest(HERE/"joint-constraint-witnesses.zip"),solver=solver_library().get_version_string())))
    print(groups,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("toy","real","summary"));p.add_argument("bounds",nargs="*",type=int)
    a=p.parse_args()
    if a.mode=="toy":
        r=toy();put(SURVEY/"joint-small.json",encode(r));print(r,flush=True)
    elif a.mode=="real":real(*a.bounds)
    else:summary()
