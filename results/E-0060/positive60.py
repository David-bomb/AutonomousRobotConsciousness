"""FF-Q, bounded BFS on saved successful prefixes; no actuator is called."""
from common60 import HERE,RUN,fit,rows,save,sha
from search60 import Case,raw_record
from check_oracle import reference


if __name__=="__main__":
    out=RUN/"FF-Q";out.mkdir(exist_ok=False);source=RUN/"FF-P";chosen={}
    for r in rows(source/"maps.jsonl"):
        if r["success"]:chosen.setdefault(r["family"],r["name"])
    checks=[]
    for c in fit(chosen.values()):
        case=Case(c);data=raw_record(source,c["name"]);states=data["states"];line=data["root"]["moves"]
        for x,y,f,h,t in states[-2:]:
            limit=min(case.origin.limit,t+5);lv=case.origin.level
            got=case.oracle.options((x,y),f,h,t,limit);ref=reference(lv.grid,lv.goal,(x,y),f,h,t,limit)
            assert tuple(got)==tuple(ref) and 1<=got[int(line[t])]<=len(line)-t
            checks.append(dict(name=c["name"],t=t,parity=t%2,limit=limit,action=int(line[t]),opts=list(got)))
    save(out/"checks.json",checks);allq=[q for r in checks for q in r["opts"]]
    result=dict(maps=len(chosen),states=len(checks),options=len(allq),finite=sum(v>0 for v in allq),
                exact=True,parity=sorted({r["parity"] for r in checks}),sha=sha(out/"checks.json"))
    save(out/"result.json",result);print(result)
