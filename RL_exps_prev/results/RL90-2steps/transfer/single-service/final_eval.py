"""Standard-start comparison via the frozen ordinary policy entry point."""
import argparse
import json
from hashlib import sha256
from shared import HERE,MOVES,Status,clone,encode,make_env,pair,rows,truth_kind,wave
from roll import summary
from single_service_policy import load

def compare(row,policy):
    env=make_env(row);hist=(None,None);acts=[];fst=None;snd=None
    def observe(e,f,s):
        if f is None and (k:=truth_kind(e)) is not None:
            v=e.view
            f=dict(kind=k,step=e.steps,position=v.position,fuel=v.fuel,health=v.health,df=v.fuel_distance,dr=v.repair_distance)
        if s is None and e.refuels and e.repairs:s=e.steps
        return f,s
    def suffix(e,h,acts,kind,f,s,edits):
        while e.status is Status.RUNNING:
            f,s=observe(e,f,s);v=e.view
            base=wave().scores(v,h);own=int(base.argmax())
            a=own if kind=="wave4" else int(policy.adjust(v,h,base).argmax())
            if a!=own:edits.append([e.steps,own,a])
            e.step(MOVES[a]);acts.append(a);h=pair(v)
        t=encode(e,acts);t.update(first=f,second=s,changes=edits,before=sum(f is None or x[0]<f["step"] for x in edits))
        return t
    while env.status is Status.RUNNING:
        fst,snd=observe(env,fst,snd);v=env.view
        base=wave().scores(v,hist);own=int(base.argmax());a=int(policy.adjust(v,hist,base).argmax())
        if a!=own:
            # Once per diverging map check the full scores entry as well as the composition entry.
            assert int(policy.scores(v,hist).argmax())==a
            e=clone(env);e.step(MOVES[own]);r=suffix(e,pair(v),acts+[own],"wave4",fst,snd,[])
            step=env.steps;env.step(MOVES[a]);s=suffix(env,pair(v),acts+[a],"sealed",fst,snd,[[step,own,a]])
            break
        env.step(MOVES[a]);acts.append(a);hist=pair(v)
    else:
        r=encode(env,acts);r.update(first=fst,second=snd,changes=[],before=0);s=r
    return dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],reference=r,results=dict(sealed=s))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank",choices=["seq2","dev"]);a=p.parse_args()
    manifest=json.loads((HERE/"freeze.json").read_bytes())
    assert all(sha256((HERE/path).read_bytes()).hexdigest()==digest for path,digest in manifest["code"].items())
    policy=load();bank,_=rows(a.bank)
    path=HERE/("sealed-"+a.bank+".jsonl");history=[json.loads(l) for l in path.read_bytes().splitlines()] if path.exists() else []
    done={r["geometry"] for r in history}
    with path.open("a",encoding="utf8") as out:
        for row in bank:
            if row["geometry"] in done:continue
            rec=compare(row,policy);out.write(json.dumps(rec,separators=(",",":"))+"\n");out.flush();history.append(rec)
            if len(history)%20==0:print(a.bank,len(history),{k:v["success"] for k,v in summary(history).items()},flush=True)
    report=summary(history)
    assert len(history)==100 and len({r["geometry"] for r in history})==100
    if a.bank=="dev":assert report["wave4"]["success"]==89,report["wave4"]
    path.with_suffix(".summary.json").write_text(json.dumps(dict(maps=len(history),configs=report),indent=2))
