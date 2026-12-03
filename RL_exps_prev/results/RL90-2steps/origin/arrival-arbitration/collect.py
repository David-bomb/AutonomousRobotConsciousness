from argparse import ArgumentParser
from copy import copy
from pathlib import Path
import json
from banks import HERE,rows,write
from sources import np,MOVES,Status,active,choices,env_for,q9,q6,safe_q
from features import describe

def advance(e,a):
    v=e.view
    e.step(MOVES[a])
    assert e.moved
    return v.fuel_distance,v.repair_distance

def terminal(e,actions,first):
    return dict(outcome=e.status.name,steps=e.steps,end=[e.position,e.fuel,e.health],
                both=bool(e.refuels and e.repairs),first=first,actions="".join(map(str,actions)))

def service(e,first):
    return first or ([e.steps,"F" if e.refuels else "R"] if e.refuels or e.repairs else None)

def branch(snapshot,pair,a,continuations):
    e=copy(snapshot)
    e._memory=copy(snapshot._memory)
    actions=[a];prev=advance(e,a);first=service(e,None);visited=[];result=None
    while e.status is Status.RUNNING:
        key=(e.view,prev,e.steps,bool(e.refuels),bool(e.repairs),tuple(first or ()))
        if key in continuations:
            tail,index=continuations[key]
            result={**tail,"actions":"".join(map(str,actions))+tail["actions"][index:]}
            break
        visited.append((key,len(actions)))
        action=int(q9(e.view,prev).argmax());actions.append(action)
        prev=advance(e,action);first=service(e,first)
    if result is None:
        result=terminal(e,actions,first)
    for key,index in visited:
        continuations[key]=(result,index)
    return result

def one(r,driver):
    e=env_for(r);pair=(None,None);actions=[];examples=[];first=None;patterns={};observed=0;continuations={}
    while e.status is Status.RUNNING and first is None:
        v=e.view
        if first is None and active(v):
            qs=choices(v,pair);votes=[int(q.argmax()) for q in qs]
            a=votes[driver]
            if len(set(votes))>1:
                observed+=1
                pat=tuple(v==votes[0] for v in votes[1:])+(np.sign(2*v.health-v.fuel).item(),)
                last=patterns.get(pat,-100)
                if len(examples)<5 and e.steps-last>=4:
                    patterns[pat]=e.steps
                    alternative={}
                    outs={}
                    for proposal in sorted(set(votes)):
                        outs[str(proposal)]=branch(e,pair,proposal,continuations)
                        if proposal!=votes[0]:
                            names,feat=describe(v,pair,qs,proposal)
                            alternative[str(proposal)]=feat
                    examples.append(dict(step=e.steps,position=v.position,window=v.window,previous=pair,
                        stock=[v.fuel,v.health],distance=[v.fuel_distance,v.repair_distance],
                        votes=votes,alternatives=alternative,branches=outs))
        else:
            a=int((q9,q6,safe_q)[driver](v,pair).argmax())
        actions.append(a)
        pair=advance(e,a);first=service(e,first)
    if examples and not (HERE/"feature-schema.json").exists():
        write(HERE/"feature-schema.json",names)
    return dict(name=r["name"],geometry=r["geometry"],tier=r["tier"],family=r["family"],
                driver=driver,observed=observed,examples=examples,natural=terminal(e,actions,first))

def main():
    par=ArgumentParser();par.add_argument("start",type=int);par.add_argument("count",type=int)
    args=par.parse_args();folder=HERE/"fit";folder.mkdir(exist_ok=True)
    # Hash ranking mixes families/tiers early so a bounded run is still representative.
    import hashlib
    fit=sorted(rows("fit"),key=lambda r:hashlib.sha256(("arbitration-fit-v1:"+r["geometry"]).encode()).digest())
    for i in range(args.start,min(len(fit),args.start+args.count)):
        control=HERE/"collection-limit.json"
        if control.exists() and i>=json.loads(control.read_bytes())["stop_before_index"]:
            break
        r=fit[i];out=folder/(r["name"]+".json")
        if not out.exists():
            write(out,one(r,i%3))
        if (i+1)%20==0 or i==args.start:
            print("map",i+1,flush=True)

if __name__=="__main__":
    main()
