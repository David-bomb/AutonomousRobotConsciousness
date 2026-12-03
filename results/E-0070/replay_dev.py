"""Reference invocation of the frozen public actor on the registered development bank."""
from pathlib import Path
from native import BANKS, HERE, bank, environment, lines, read, sha
from policy_impl import BlindView, MOVES, load_policy
from maze.environment import Status

def main():
    frozen=read(HERE/"freeze.json")
    lock=HERE/"actor-lock.json"
    assert sha(lock)==frozen["lock"]
    for path,digest in read(lock).items():
        assert sha(Path(path))==digest
    weights=Path(frozen["weights"]);reference=Path(frozen["trace"])
    assert sha(weights)==frozen["weights_sha256"] and sha(reference)==frozen["trace_sha256"]
    assert BANKS["dev"][1]==frozen["dev"]
    source={r["name"]:r for r in lines(reference)}
    score=steps=refuels=repairs=0
    for row in bank("dev"):
        actor=load_policy(weights)
        env=environment(row)
        moves=[]
        while env.status==Status.RUNNING:
            move=actor(BlindView.observe(env.view));moves.append(str(MOVES.index(move)));env.step(move)
        result=("".join(moves),env.status.name,env.steps,env.refuels,env.repairs)
        expected=source[row["name"]]
        assert result==tuple(expected[k] for k in ("moves","status","steps","refuels","repairs")),row["name"]
        score+=int(env.status==Status.SUCCESS);steps+=env.steps;refuels+=env.refuels;repairs+=env.repairs
    print(dict(maps=len(source),exact=100,score=score,steps=steps,refuels=refuels,repairs=repairs))
if __name__=="__main__":main()
