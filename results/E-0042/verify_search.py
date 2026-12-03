"""Independently drive the real four actors on T01 cases with a claimed new success."""
import argparse
import json
from pathlib import Path
from core42 import BlindView, MOVES, RUN, Status, lines, make, panel
from experts42 import Experts


def replay(case, expected):
    env=make(case)
    machines=Experts()
    changes=dict(expected["schedule"])
    active=changes[0]
    moves=[]
    while env.status is Status.RUNNING:
        active=changes.get(env.steps,active)
        action=machines.action(active,BlindView.observe(env.view))
        moves.append(str(action))
        env.step(MOVES[action])
    got=dict(moves="".join(moves),steps=env.steps,status=env.status.name,
             success=int(env.status is Status.SUCCESS),refuels=env.refuels,repairs=env.repairs)
    return dict(schedule=expected["schedule"],different_fields=[k for k in got if expected[k]!=got[k]],**got)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    cases={c["name"]:c for c,s in panel()}
    single={r["name"]:r for r in lines(RUN/"S01/singles.jsonl")}
    mismatch=[]
    compared=0
    with (args.out/"replay.jsonl").open("x",encoding="utf-8") as file:
        for record in lines(RUN/"S02/search.jsonl"):
            if not record["new"]:continue
            n=record["name"]
            routes=[replay(cases[n],r) for r in single[n]["routes"]+[record["winner"]]]
            if [r["success"] for r in routes]!=[0,0,0,0,1] or any(r["different_fields"] for r in routes):
                mismatch.append(n)
            file.write(json.dumps(dict(name=n,subset=record["subset"],routes=routes))+"\n")
            compared+=1
    verdict=dict(cases=compared,replays=5*compared,mismatches=mismatch)
    (args.out/"verification.json").write_text(json.dumps(verdict,indent=2),encoding="utf-8")
    print(verdict)
    return int(bool(mismatch))


if __name__=="__main__":
    raise SystemExit(main())
