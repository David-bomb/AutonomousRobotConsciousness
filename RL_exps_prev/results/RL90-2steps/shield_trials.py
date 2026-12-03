"""Run the fixed proof correction to a physical terminal on the registered training and development starts."""
import argparse
import json
import sys
from prepare_wave3 import HERE, SURVEY, ROOT, digest, encode, put

sys.path.insert(0,str(SURVEY))
sys.path.insert(0,str(HERE/"fuelreturn"))
from fuel_policy import load
from runtime import env_for, MOVES, Status
from range_shield import filter_scores


def baseline(split):
    if split=="train":
        bank={r["geometry"]:r for r in map(json.loads,(ROOT/"results/E-0016/data/train.jsonl").read_bytes().splitlines())}
        receipts=[json.loads(p.read_bytes()) for s in ("fit","pick") for p in sorted((SURVEY/"action-search/composed"/s).glob("*.7.json"))]
        assert len(receipts)==180
        return [(bank[r["geometry"]],r["outcome"]) for r in receipts]
    if split=="dev":
        bank=[json.loads(s) for s in (ROOT/"results/E-0016/data/dev.jsonl").read_bytes().splitlines()]
        logs={r["geometry"]:r for r in json.loads((HERE/"wave4-control/episodes.json").read_bytes()) if r["split"]=="dev"}
        return [(r,logs[r["geometry"]]["final"]["outcome"]) for r in bank]
    source=HERE/"development-new"/f"block-{split}.jsonl"
    manifest=json.loads((HERE/"development-new/manifest.json").read_bytes())
    assert digest(source)==manifest["banks"][source.name]["sha256"]
    bank=[json.loads(s) for s in source.read_bytes().splitlines()]
    logs={r["geometry"]:r for r in map(json.loads,(HERE/"fresh-runs/wave4-0"/source.name).read_bytes().splitlines())}
    return [(r,logs[r["geometry"]]["outcome"]) for r in bank]


def freeze():
    paths=[HERE/"shield-plan.json",HERE/"shield_trials.py",SURVEY/"range_shield.py",SURVEY/"range_proof.cpp",
           SURVEY/"range_proof.dll",HERE/"fuelreturn/survival.cpp",HERE/"wave4/seal.json"]
    return {p.relative_to(HERE).as_posix():digest(p) for p in paths}


def run(split):
    directory=HERE/"shield-results"
    directory.mkdir(exist_ok=True)
    put(directory/"registration.json",encode(freeze()))
    rows=baseline(split)
    target=directory/(split+".jsonl")
    old=list(map(json.loads,target.read_bytes().splitlines())) if target.exists() else []
    assert [r["geometry"] for r in old]==[r["geometry"] for r,_ in rows[:len(old)]]
    policy=load()
    with target.open("a",encoding="utf8") as f:
        for r,prior in rows[len(old):]:
            env=env_for(r)
            pair=(None,None)
            actions=bytearray()
            changed=[]
            while env.status==Status.RUNNING:
                view=env.view
                q=policy.scores(view,pair)
                a=int(filter_scores(view,pair,q).argmax())
                orig=int(q.argmax())
                if a!=orig:
                    changed.append([env.steps,orig,a,view.fuel,view.health,view.fuel_distance,view.repair_distance])
                actions.append(a)
                pair=view.fuel_distance,view.repair_distance
                env.step(MOVES[a])
            item=dict(id=r["name"],geometry=r["geometry"],prior=prior,outcome=env.status.name,
                      steps=env.steps,actions=actions.hex(),changes=changed)
            f.write(json.dumps(item,separators=(",",":"))+"\n")
            f.flush()
            old.append(item)
    win=lambda r:r["outcome"]=="SUCCESS"
    score=dict(split=split,maps=len(old),baseline=sum(r["prior"]=="SUCCESS" for r in old),
               winner=sum(win(r) for r in old),rescued=sum(win(r) and r["prior"]!="SUCCESS" for r in old),
               lost=sum(not win(r) and r["prior"]=="SUCCESS" for r in old),changed=sum(bool(r["changes"]) for r in old))
    put(directory/(split+"-summary.json"),encode(score))
    print(score,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("blocks")
    for split in parser.parse_args().blocks.split(","):
        assert split in ("train","dev","1","2","3","4")
        run(split)
