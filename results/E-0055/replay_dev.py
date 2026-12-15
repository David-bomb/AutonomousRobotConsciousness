"""Registered independent RV04 for the selected final checkpoint only."""
from engine import HERE,RUNS,base,c,log,read,save,sha


def main():
    sel=read(HERE/"selection.json")
    lock=read(HERE/"code-lock.json")
    assert sha(HERE/"code-lock.json")==sel["code_lock"] and all(sha(HERE/k)==v for k,v in lock.items())
    source=HERE/sel["weight"]
    assert sha(source)==sel["weights_sha256"] and sha(HERE/sel["reference"])==sel["reference_sha256"]
    ref={r["name"]:r for r in c.lines(HERE/sel["reference"])}
    data=c.bank("dev")
    assert len(ref)==100 and set(ref)==set(data)
    out=RUNS/"RV04"
    out.mkdir(exist_ok=False)
    save(out/"inputs.json",sel)
    exact=win=steps=0
    for name,row in data.items():
        env=c.env_for(row)
        actor=base.load_policy(source)
        moves=[]
        while env.status is c.Status.RUNNING:
            command=actor(base.BlindView.observe(env.view))
            moves.append(str(base.MOVES.index(command)))
            env.step(command)
        result=dict(name=name,moves="".join(moves),steps=env.steps,status=env.status.name,
                    refuels=env.refuels,repairs=env.repairs,success=int(env.status is c.Status.SUCCESS))
        result["match"]=all(result[k]==ref[name][k] for k in ("moves","steps","status","refuels","repairs","success"))
        exact+=result["match"];win+=result["success"];steps+=env.steps
        log(out/"episodes.jsonl",result)
    save(out/"summary.json",dict(n=100,exact=exact,success=win,commands=steps))
    assert exact==100


if __name__=="__main__":
    main()
