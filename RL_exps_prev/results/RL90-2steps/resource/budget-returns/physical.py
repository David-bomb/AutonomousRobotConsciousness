from argparse import ArgumentParser
from collections import Counter,defaultdict
from functools import lru_cache
import json
from banks import HERE,RUN,rows,write,sha
from collect import drive
from controller import CONFIG,proposals,decide
from core import env_for,legal,q9,np

def evaluate(r,model,modes):
    env=env_for(r);v=env.view;pair=(None,None)
    q=q9(v,pair);selected={"wave9":int(q.argmax())};values={}
    if len(legal(v))>1:
        own,votes,est=proposals(v,model);assert own==selected["wave9"]
        for m in modes:
            if m!="wave9":selected[m]=decide(m,own,votes,est)
        values={str(a):{f:list(map(list,m)) for f,m in models.items()} for a,models in est.items()}
    else:
        votes=[selected["wave9"]]*3
        selected.update({m:selected["wave9"] for m in modes})
    @lru_cache(8192)
    def continuation(view,previous):return int(q9(view,previous).argmax())
    tails={};trips={}
    # The environment executes only the first actions emitted by these named policies.
    for action in sorted(set(selected.values())):
        env.reset();trips[str(action)]=drive(env,action,tails,continuation)
    return dict(name=r["name"],geometry=r["geometry"],tier=r["tier"],family=r["family"],
        native=[r["fuel"],r["health"]],wave9_scores=q.tolist(),source_votes=votes,
        predicted=values,selected=selected,trips=trips)

def summarize(folder,modes,bank):
    records=[json.loads((folder/(r["name"]+".json")).read_bytes()) for r in bank]
    result={};pairwise={}
    for mode in modes:
        counts=Counter();first=both=0;changed=[]
        for rec in records:
            a=rec["selected"][mode];b=rec["selected"]["wave9"];t=rec["trips"][str(a)]
            counts[t["outcome"]]+=1;first+=bool(t["first"]);both+=t["both"]
            if a!=b:changed.append(dict(name=rec["name"],geometry=rec["geometry"],stock=rec["native"],
                                        wave9=b,selected=a,source_votes=rec["source_votes"],
                                        wave9_outcome=rec["trips"][str(b)]["outcome"],outcome=t["outcome"]))
        result[mode]=dict(outcomes=counts,first=first,both=both,changes=changed)
    for m in modes:
        for k in modes:
            if m==k:continue
            wins=[];losses=[]
            for r in records:
                t=[r["trips"][str(r["selected"][j])]["outcome"]=="SUCCESS" for j in (m,k)]
                if t[0]!=t[1]:(wins if t[1] else losses).append(r["name"])
            pairwise[m+"/"+k]=dict(wins=wins,losses=losses)
    write(folder/"summary.json",dict(count=len(bank),modes=result,pairs=pairwise,
                                     actual_distinct_trips=sum(len(r["trips"]) for r in records)))
    print({m:z["outcomes"].get("SUCCESS",0) for m,z in result.items()},flush=True)

def main():
    p=ArgumentParser();p.add_argument("stage",choices=("pick","hold-1","hold-2"));arg=p.parse_args()
    stage=arg.stage;folder=HERE/stage;folder.mkdir(exist_ok=True)
    if stage=="pick":
        model=json.loads((HERE/"model.json").read_bytes());modes=["wave9",*CONFIG]
    else:
        frozen=json.loads((HERE/"freeze.json").read_bytes())
        assert all(sha(HERE/f)==v for f,v in frozen["files"].items())
        assert all(sha(RUN/f)==v for f,v in frozen["parents"].items())
        model=json.loads((HERE/"weights.json").read_bytes())["model"]
        modes=list(dict.fromkeys(["wave9",*frozen["families"].values(),frozen["winner"]]))
    bank=rows(stage)
    if stage!="pick":
        reg=json.loads((HERE/"banks.json").read_bytes())["hold"][stage]
        assert [[r["name"],r["geometry"]] for r in bank]==reg["rows"] and sha(HERE/(stage+".jsonl"))==reg["sha"]
    for i,r in enumerate(bank):
        dest=folder/(r["name"]+".json")
        if not dest.exists():write(dest,evaluate(r,model,modes))
        if (i+1)%20==0 or not i:print(stage,i+1,flush=True)
    summarize(folder,modes,bank)
if __name__=="__main__":main()
