"""MT06. A fresh public actor, fixed E18-dev and eight physical commands."""
from data import HERE,RUNS,bank,env_for,lines,log,read,save,sha
from policy_impl import BlindView,MOVES,load_policy
from maze.environment import Status


def main():
    pin=read(HERE/"freeze.json"); lock=read(HERE/"actor-lock.json")
    assert sha(HERE/"actor-lock.json")==pin["code_lock"] and all(sha(HERE/k)==v for k,v in lock.items())
    weights=HERE/pin["weights"];reference=HERE/pin["reference"]
    assert sha(weights)==pin["weights_sha256"] and sha(reference)==pin["reference_sha256"]
    rows=bank("dev");old={r["name"]:r for r in lines(reference)}
    assert {r["name"] for r in rows}==set(old) and len(old)==100
    out=RUNS/"MT06";out.mkdir(exist_ok=False);save(out/"inputs.json",pin)
    wins=exact=commands=0
    for row in rows:
        env,actor=env_for(row),load_policy(weights)
        seq=[]
        while env.status is Status.RUNNING:
            a=actor(BlindView.observe(env.view));seq.append(str(MOVES.index(a)));env.step(a)
        r=dict(name=row["name"],status=env.status.name,moves="".join(seq),steps=env.steps,
               refuels=env.refuels,repairs=env.repairs,success=int(env.status is Status.SUCCESS))
        r["exact"]=all(r[k]==old[r["name"]][k] for k in ("moves","steps","status","refuels","repairs","success"))
        exact+=r["exact"];wins+=r["success"];commands+=r["steps"];log(out/"episodes.jsonl",r)
    save(out/"summary.json",dict(n=len(rows),success=wins,exact=exact,commands=commands))
    assert exact==100


if __name__=="__main__":main()
