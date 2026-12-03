"""Evaluate full real starts. Identical policy prefixes share a single deterministic environment."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from copy import copy
from functools import lru_cache
import json
from banks import HERE,rows,write,sha
from collect import advance,service,terminal
from controller import HOW,action,deviations
from sources import active,choices,env_for,q9,q6,safe_q,same_inactive_opening,Status

REF=("nine","six","safe")

def run(r,model,modes):
    out={}; grade=Counter();examples=[]
    @lru_cache(4096)
    def three(v,pair):
        qs=choices(v,pair)
        votes=[int(q.argmax()) for q in qs]
        preds=deviations(model,v,pair,qs) if len(set(votes))>1 else {}
        return votes,preds
    def drive(e,pair,arms,prefix,first,changes):
        while e.status is Status.RUNNING:
            v=e.view
            if active(v) and any(m not in REF for m in arms):
                votes,preds=three(v,pair);own=votes[0];plans={}
                for m in arms:
                    if m in REF:
                        plans[m]=votes[REF.index(m)]
                    elif m.startswith(("only-six:","only-safe:")):
                        src,rule=m.split(":")
                        allowed=votes[1 if src=="only-six" else 2]
                        plans[m]=action(rule,own,{a:z for a,z in preds.items() if a==allowed})
                    else:
                        plans[m]=action(m,own,preds)
                if len(set(votes))>1:
                    grade["disagreement_views"]+=1
                    if len(examples)<20:
                        examples.append(dict(step=e.steps,stock=[v.fuel,v.health],dist=[v.fuel_distance,v.repair_distance],
                            previous=pair,position=v.position,votes=votes,plans=plans))
            else:
                own=int(q9(v,pair).argmax())
                plans={m:own for m in arms}
                if "six" in arms and not same_inactive_opening(v):plans["six"]=int(q6(v,pair).argmax())
                if "safe" in arms and active(v):plans["safe"]=int(safe_q(v,pair).argmax())
            by=defaultdict(list)
            for m in arms:
                by[plans[m]].append(m);changes[m]+=int(plans[m]!=own)
            if len(by)>1:
                for a,sub in by.items():
                    branch=copy(e);branch._memory=copy(e._memory)
                    nxt=advance(branch,a)
                    drive(branch,nxt,sub,prefix+[a],service(branch,first),{k:changes[k] for k in sub})
                return
            a=next(iter(by));prefix.append(a);pair=advance(e,a);first=service(e,first)
        t=terminal(e,prefix,first)
        for m in arms:
            out[m]={**t,"overrides":changes[m]}
    drive(env_for(r),(None,None),list(modes),[],None,{m:0 for m in modes})
    assert set(out)==set(modes)
    return dict(name=r["name"],geometry=r["geometry"],tier=r["tier"],family=r["family"],out=out,
                diagnostics=dict(grade),examples=examples)

def summarize(folder,modes,bank):
    logs=[json.loads((folder/(r["name"]+".json")).read_bytes()) for r in bank]
    result={}
    for m in modes:
        triples=[];wins=[];losses=[];different=[];outcomes=Counter()
        for r in logs:
            ref=r["out"]["nine"];arm=r["out"][m]
            outcomes[arm["outcome"]]+=1
            if ref["actions"]!=arm["actions"]:different.append(r["name"])
            if (ref["outcome"]=="SUCCESS")!=(arm["outcome"]=="SUCCESS"):
                (wins if arm["outcome"]=="SUCCESS" else losses).append(r["name"])
            triples.append((int(bool(arm["first"])),int(arm["both"]),arm["overrides"]))
        result[m]=dict(outcomes=outcomes,wins=wins,losses=losses,different=different,
            reached_first=sum(x[0] for x in triples),reached_both=sum(x[1] for x in triples),
            overrides=sum(x[2] for x in triples))
    oracle=sum(any(r["out"][m]["outcome"]=="SUCCESS" for m in REF) for r in logs)
    write(folder/"summary.json",dict(count=len(bank),results=result,oracle_individuals=oracle))
    print({k:v["outcomes"].get("SUCCESS",0) for k,v in result.items()},flush=True)

def main():
    p=ArgumentParser();p.add_argument("stage",choices=("pick","hold-1","hold-2"));args=p.parse_args()
    stage=args.stage;folder=HERE/stage;folder.mkdir(exist_ok=True)
    if stage=="pick":
        model=json.loads((HERE/"model.json").read_bytes())
        modes=[*REF,*HOW]
    else:
        seal=json.loads((HERE/"freeze.json").read_bytes())
        assert all(sha(HERE/f)==h for f,h in seal["files"].items())
        model=json.loads((HERE/"weights.json").read_bytes())["model"]
        modes=list(dict.fromkeys([*REF,seal["simple"],seal["learned"],seal["winner"],
                                  "only-six:"+seal["winner"],"only-safe:"+seal["winner"]]))
    bank=rows(stage);registered=json.loads((HERE/"banks.json").read_bytes())["stages"][stage]["ids"]
    assert [[r["name"],r["geometry"]] for r in bank]==registered
    for i,r in enumerate(bank):
        dst=folder/(r["name"]+".json")
        if not dst.exists():
            write(dst,run(r,model,modes))
        if (i+1)%10==0 or i==0:print(stage,i+1,flush=True)
    summarize(folder,modes,bank)

if __name__=="__main__":
    main()
