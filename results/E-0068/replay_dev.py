"""Independently load a fresh public actor for every fixed E18-dev case."""
import argparse,hashlib,json
from pathlib import Path
import torch
from policy_impl import BlindView,HERE,ROOT,MOVES,load_policy
from maze.environment import Environment,Status
from maze.levels import Level


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True)
    out=parser.parse_args().out;manifest=json.loads((HERE/"handoff-manifest.json").read_bytes())
    for item,want in manifest["code_and_data"].items():
        if hashlib.sha256((ROOT/item).read_bytes()).hexdigest()!=want:raise ValueError(item)
    cases=[json.loads(line) for line in (ROOT/"results/E-0018/data/dev.jsonl").read_bytes().splitlines()]
    targets=[json.loads(line) for line in (HERE/manifest["dev_reference"]).read_bytes().splitlines()]
    assert len(cases)==len(targets)==100 and len({c["name"] for c in cases})==100
    out.mkdir(parents=True,exist_ok=False);score=steps=0;bad=[];torch.set_num_threads(1)
    with (out/"episodes.jsonl").open("x",encoding="utf-8") as file:
        for c,r in zip(cases,targets,strict=True):
            world=Environment(Level.parse("\n".join([c["name"],f'{c["fuel"]} {c["health"]}',*c["grid"]])))
            agent=load_policy(HERE/manifest["weights"]);actions=[]
            while world.status is Status.RUNNING:
                move=agent(BlindView.observe(world.view));actions.append(str(MOVES.index(move)));world.step(move)
            found=dict(name=c["name"],family=c["family"],moves="".join(actions),status=world.status.name,
                steps=world.steps,success=int(world.status is Status.SUCCESS),refuels=world.refuels,repairs=world.repairs)
            if any(r[k]!=v for k,v in found.items()):bad.append(found["name"])
            score+=found["success"];steps+=world.steps;file.write(json.dumps(found)+"\n")
    report=dict(maps=100,score=score,steps=steps,mismatch=bad,all_equal=not bad,
                weights_sha=manifest["code_and_data"][(HERE/manifest["weights"]).relative_to(ROOT).as_posix()])
    (out/"result.json").write_text(json.dumps(report,indent=2),encoding="utf-8");print(report)
    return int(bool(bad))


if __name__=="__main__":raise SystemExit(main())
