"""P06. One independent episode per fixed E-0018 dev map."""
from common import BANKS, HERE, RUNS, BlindView, MOVES, Status, bank, env_for, lines, log, read, save, sha
from policy_impl import load_policy
from choose_snapshot import verified_selection


def main():
    chosen=verified_selection()
    source=HERE/chosen["weights"]
    origin=RUNS/chosen["phase"]
    ref=origin/"episodes.jsonl"
    if sha(source)!=chosen["sha256"] or sha(ref)!=read(origin/"summary.json")["episodes_sha256"]:
        raise ValueError("Frozen weights or original episodes differ")
    data=bank("dev")
    records={r["name"]:r for r in lines(ref)}
    if set(records)!=set(data) or len(records)!=100:
        raise ValueError("Incomplete reference")
    out=RUNS/"P06"
    out.mkdir(exist_ok=False)
    save(out/"inputs.json",dict(dev=BANKS["dev"][1],candidate=chosen,reference=sha(ref)))
    exact=success=0
    for name,row in data.items():
        env,actor=env_for(row),load_policy(source)
        seq=[]
        while env.status is Status.RUNNING:
            a=actor(BlindView.observe(env.view))
            seq.append(str(MOVES.index(a)))
            env.step(a)
        r=dict(name=name,moves="".join(seq),status=env.status.name,steps=env.steps)
        r["exact"]=all(r[k]==records[name][k] for k in ("moves","status","steps"))
        exact+=r["exact"]
        success+=env.status is Status.SUCCESS
        log(out/"episodes.jsonl",r)
    save(out/"summary.json",dict(n=len(data),exact=exact,success=success))
    if exact!=100:
        raise RuntimeError("Independent replay differs")


if __name__=="__main__":
    main()
