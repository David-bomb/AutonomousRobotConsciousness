"""F-FACT-AUDIT. Inspect existing commands with an independent grid/physics observer, no new rides."""
from collections import Counter
import hashlib
from itertools import combinations
from pathlib import Path
import sys

from audit_archive import EXP, HERE, ROOT, RUN, read, rows, sha, write
from audit_teacher import distances, legal
sys.path[:0] = [str(EXP), str(ROOT / "results/E-0018"), str(ROOT)]
import numpy as np
import torch
from mass_policy import Encoder, Model
from policy import BlindView, MOVES

MODES = ("PP", "OP", "PO", "OO")


def positions(grid, symbol):
    return [(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c==symbol]


def seen_window(grid, mem, pos):
    X,Y=pos
    window=[]
    for y in range(Y-1,Y+2):
        line=[]
        for x in range(X-1,X+2):
            c="#"
            if 0<=y<len(grid) and 0<=x<len(grid[0]):
                c=grid[y][x]
                mem[y][x]=c
            line.append(c)
        window.append("".join(line))
    return tuple("".join(row) for row in mem),tuple(window)


def distribution(rank, choices, temp):
    p=torch.from_numpy(rank).div(temp).softmax(-1).tolist()
    # Sequential float32 sums match CPU reduction order, membership comes from independent paths.
    mass=np.zeros(8,dtype=np.float32)
    for k,w in zip(choices,p):
        mass[k]+=w
    return int(np.argmax(mass))


def main():
    np.seterr(all="raise")
    torch.set_num_threads(1)
    final=RUN/"AM-FACT-t"
    pins=read(final/"inputs.json")
    assert all(sha(ROOT/name)==ref for name,ref in pins["pins"].items())
    assert all(sha(EXP/name)==pins["code"][name] for name in
               ["mass_policy.py","factorial.py","service_expert.py","guard_base.py","direction_base.py","route_base.py"])
    net=Model().eval()
    net.source.load_state_dict(torch.load(ROOT/"results/E-0041/runs/Y05/frozen.pt",map_location="cpu",weights_only=True))
    assert float(net.base_mass)==0 and not torch.any(net.delta[-1].weight) and not torch.any(net.delta[-1].bias)
    temp=float(read(RUN/"AM01t/result.json")["temperature"])
    data=rows(ROOT/"results/E-0020/train-t01/train.jsonl")
    held={data[i]["name"]:data[i] for block in read(RUN/"AM-LOCK/split.json")["held"] for i in block}
    labels={r["name"]:r for r in rows(ROOT/"results/E-0041/runs/Y01L/labels.jsonl") if r["name"] in held}
    logs=rows(RUN/"AM-FACT-p/episodes.jsonl")+rows(final/"episodes.jsonl")
    archived={(r["name"],r["mode"]):r for r in logs}
    assert len(archived)==len(logs)==800
    checks=Counter()
    scores=Counter()
    comparisons={}
    errors=[]
    for name,row in held.items():
        raw=row["grid"]
        start,goal=positions(raw,"A")[0],positions(raw,"B")[0]
        grid=tuple(line.replace("A",".") for line in raw)
        width,height=len(raw[0]),len(raw)
        fuel_sites,repair_sites=positions(grid,"F"),positions(grid,"R")
        field={p:distances(grid,p) for p in (fuel_sites+repair_sites+[goal])}
        def sensor(sites,pos):
            return min((field[p][pos] for p in sites if pos in field[p]),default=None)
        teachers=list(zip(labels[name]["kinds"],map(tuple,labels[name]["sites"])))
        enc=Encoder(net.source)
        shared={}
        prefix_views={}
        result={}
        for mode in MODES:
            r=archived[name,mode]
            tape=r["moves"]
            mem=[[c if c in "FR" else "?" for c in line] for line in grid]
            pos=start
            fuel,health=row["fuel"],row["health"]
            refuels=repairs=disagreements=0
            status="RUNNING"
            visits=set()
            for t,raw_action in enumerate(tape):
                assert status=="RUNNING"
                memory,window=seen_window(grid,mem,pos)
                v=BlindView(memory,window,pos,goal[0]-pos[0],goal[1]-pos[1],sensor(fuel_sites,pos),sensor(repair_sites,pos),
                            MOVES[int(tape[t-1])] if t else None, True if t else None)
                target=next((p for symbol,p in teachers if symbol not in visits),goal)
                key=(v,target)
                if key not in shared:
                    _,rank,public,_,sites=enc.encode(v)
                    neighbors=list(legal(grid,pos))
                    exact=[]
                    for site in sites:
                        p=(int(site)%width,int(site)//width)
                        d=field[p]
                        valid=[a for a,n in neighbors if d.get(n)==d[pos]-1]
                        assert valid
                        exact.append(min(valid))
                        checks["exact_addresses"]+=1
                        checks["multiple_shortest_first"]+=len(valid)>1
                    slot=list(sites).index(target[1]*width+target[0])
                    commands=dict(PP=distribution(rank,public,temp),OP=int(public[slot]),
                                  PO=distribution(rank,exact,temp),OO=exact[slot])
                    shared[key]=(commands,int(rank.argmax()!=slot))
                commands,disagreement=shared[key]
                prefix=tape[:t]
                signature=(v,target,tuple(commands.values()))
                if prefix in prefix_views:
                    assert prefix_views[prefix]==signature
                    checks["cross_tape_prefix_states"]+=1
                else:
                    prefix_views[prefix]=signature
                action=int(raw_action)
                if commands[mode]!=action:
                    errors.append(dict(name=name,mode=mode,step=t+1,proposed=commands[mode],archived=action))
                disagreements+=disagreement
                checks[mode+"_moves"]+=1
                pos=dict(legal(grid,pos))[action]
                symbol=grid[pos[1]][pos[0]]
                fuel-=1
                health-=(t+1)%2==0
                if symbol=="F":
                    fuel=100
                    refuels+=1
                    visits.add("F")
                elif symbol=="R":
                    health=100
                    repairs+=1
                    visits.add("R")
                status=("SUCCESS" if pos==goal else "EMPTY" if fuel==0 else "BROKEN" if health==0
                        else "LIMIT" if t+1==8*height*width else "RUNNING")
            assert (status,len(tape),refuels,repairs,disagreements)==(
                r["status"],r["steps"],r["refuels"],r["repairs"],r["address_disagreements"])
            scores[mode]+=status=="SUCCESS"
            result[mode]=dict(success=int(status=="SUCCESS"),tape=tape)
        for a,b in combinations(MODES,2):
            contrast=comparisons.setdefault(a+"->"+b,dict(gained=[],lost=[],different_commands=0,identical_tapes=0,witnesses=[]))
            l,r=result[a],result[b]
            dl=r["success"]-l["success"]
            if dl:
                contrast["gained" if dl>0 else "lost"].append(name)
            n=next((i for i,(x,y) in enumerate(zip(l["tape"],r["tape"])) if x!=y),None)
            if n is None:
                assert l==r
                contrast["identical_tapes"]+=1
            else:
                contrast["different_commands"]+=1
                v,target,votes=prefix_views[l["tape"][:n]]
                assert votes[MODES.index(a)]==int(l["tape"][n]) and votes[MODES.index(b)]==int(r["tape"][n])
                contrast["witnesses"].append(dict(name=name,step=n+1,position=v.position,teacher=target,
                                                  public_view_sha=hashlib.sha256(repr(v).encode()).hexdigest(),
                                                  commands=dict(zip(MODES,votes)),outcomes=[l["success"],r["success"]]))
    write("F-FACT-AUDIT.json",dict(maps=len(held),tapes=len(logs),checks=checks,scores=scores,
          interaction=scores["OO"]-scores["OP"]-scores["PO"]+scores["PP"],comparisons=comparisons,
          command_mismatches=errors,version_sources=pins["code"],
          tape_hashes={p:sha(RUN/p/"episodes.jsonl") for p in ("AM-FACT-p","AM-FACT-t")}))
    assert not errors


if __name__=="__main__":
    main()
