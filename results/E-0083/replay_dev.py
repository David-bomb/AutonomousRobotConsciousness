"""Replay the canonical dev set through the frozen public callable, after RB05J."""
from pathlib import Path
from native import HERE,bank,environment,lines,read,sha
from policy_impl import BlindView,MOVES,load_policy
from maze.environment import Status

def main():
    frozen=read(HERE/"freeze.json")
    lock=HERE/"source-lock.json";weights=Path(frozen["weights"]);trace=Path(frozen["episodes"])
    assert sha(lock)==frozen["source_lock"] and sha(weights)==frozen["weights_sha256"] and sha(trace)==frozen["episodes_sha256"]
    assert all(sha(Path(p))==h for p,h in read(lock).items())
    reference={r["name"]:r for r in lines(trace)};wins=steps=refuels=repairs=0
    for row in bank("dev"):
        actor=load_policy(weights);env=environment(row);moves=[]
        while env.status==Status.RUNNING:
            a=actor(BlindView.observe(env.view));moves.append(str(MOVES.index(a)));env.step(a)
        r=reference[row["name"]]
        assert ("".join(moves),env.status.name,env.steps,env.refuels,env.repairs)==tuple(r[k] for k in ("moves","status","steps","refuels","repairs")),row["name"]
        wins+=int(env.status==Status.SUCCESS);steps+=env.steps;refuels+=env.refuels;repairs+=env.repairs
    print(dict(exact=len(reference),success=wins,steps=steps,refuels=refuels,repairs=repairs))
if __name__=="__main__":main()

