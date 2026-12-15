"""Independent physical replay of branch labels or paired integrated trip logs."""
import argparse
from collections import Counter
import json
from hashlib import sha256
from shared import HERE,MOVES,Status,clone,make_env,rows,truth_kind

def test(e,tail,stats):
    assert len(tail["actions"])+e.steps==tail["steps"]
    for a in tail["actions"]:e.step(MOVES[int(a)])
    assert e.status.name==tail["status"] and e.status is not Status.RUNNING
    assert (e.fuel,e.health,e.refuels,e.repairs)==tuple(tail[k] for k in ("fuel","health","refuels","repairs"))
    stats["replayed_branch_actions"]+=len(tail["actions"])
    stats["outcome_"+e.status.name]+=1
    stats["tails"]+=1

def run(bank,filename,mode):
    path=HERE/filename;data=[json.loads(l) for l in path.read_bytes().splitlines()]
    lookup={r["geometry"]:r for r in rows(bank)[0]};stats=Counter()
    for rec in data:
        env=make_env(lookup[rec["geometry"]]);stats["maps"]+=1
        if mode=="trips":
            unique={t["actions"]:t for t in [rec["reference"],*rec["results"].values()]}
            for trip in unique.values():test(clone(env),trip,stats)
        elif mode=="goal":
            for b in rec["branches"]:
                env=make_env(lookup[rec["geometry"]])
                for a in b["prefix"]:env.step(MOVES[int(a)]);stats["prefix_actions"]+=1
                assert truth_kind(env)=="F";stats["states"]+=1
                for a,t in b["outcomes"].items():
                    assert t["actions"].startswith(a) and t["only_f_success"]==(t["status"]=="SUCCESS" and t["repairs"]==0)
                    test(clone(env),t,stats)
        else:
            steps={b["step"]:b for b in rec["branches"]}
            prefix=rec["prefix"] if mode=="teacher" else rec["baseline"]["actions"]
            for i in range(len(prefix)+1):
                if i in steps:
                    assert truth_kind(env) is not None
                    stats["states"]+=1
                    group=steps[i]["outcomes"]
                    mixed=len({x["status"]=="SUCCESS" for x in group.values()})>1
                    stats["mixed_terminal"]+=mixed
                    for a,t in group.items():
                        assert t["actions"].startswith(str(a))
                        test(clone(env),t,stats)
                if i<len(prefix):
                    env.step(MOVES[int(prefix[i])]);stats["prefix_actions"]+=1
            if mode=="wave4":assert env.status.name==rec["baseline"]["status"]
    result=dict(file=filename,sha256=sha256(path.read_bytes()).hexdigest(),**stats)
    path.with_suffix(".audit.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("bank");p.add_argument("file");p.add_argument("mode",choices=["wave4","teacher","trips","goal"])
    a=p.parse_args();run(a.bank,a.file,a.mode)
