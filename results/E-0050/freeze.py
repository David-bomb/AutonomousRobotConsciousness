"""Freeze the pre-registered post-RL choice. Uses saved records only."""
import json
from common import RUNS,HERE,DIP,sha,write


def decode(p):
    rows=[json.loads(line) for line in p.read_bytes().splitlines()]
    result={r["name"]:r for r in rows}
    assert len(result)==len(rows)==100
    return result


def compare(left,right):
    assert left.keys()==right.keys()
    maps=[]
    for n,a in left.items():
        b=right[n]
        diff=next((i+1 for i,(x,y) in enumerate(zip(a["moves"],b["moves"])) if x!=y),None)
        if diff is None and len(a["moves"])!=len(b["moves"]):
            diff=min(a["steps"],b["steps"])+1
        maps.append(dict(name=n,family=a["family"],before=a["status"],after=b["status"],
                         change=b["success"]-a["success"],first_changed_command=diff,steps_before=a["steps"],
                         steps_after=b["steps"],proposals=b["proposals"],switches=b["switches"]))
    return dict(gained=sum(r["change"]>0 for r in maps),lost=sum(r["change"]<0 for r in maps),
                different=sum(r["first_changed_command"] is not None for r in maps),maps=maps)


def freeze():
    arms=["FR00","FR02U","FR02M","FR02R","FR04a","FR04b","FR04c"]
    summary={a:json.loads((RUNS/a/"result.json").read_bytes()) for a in arms}
    winner=min(arms[-3:],key=lambda a:(-summary[a]["success"],summary[a]["success_steps"],arms.index(a)))
    step=dict(FR04a=4,FR04b=8,FR04c=12)[winner]
    weights=RUNS/"FR03PT"/f"step-{step}.pt"
    assert sha(weights)==summary[winner]["weights"]
    traces={a:decode(RUNS/a/"outcomes.jsonl") for a in arms}
    comparison={f"{a}-{b}":compare(traces[a],traces[b]) for a,b in
                (("FR00","FR02U"),("FR00","FR02M"),("FR00","FR02R"),("FR02M","FR02R"),("FR02R",winner),("FR00",winner))}
    target=HERE/"evaluation"
    target.mkdir(exist_ok=True)
    write(target/"paired.json",comparison)
    files=[HERE/n for n in ("policy_impl.py","frontier.py","guard_base.py","direction_base.py","route_base.py")]
    files += [DIP/"results/E-0018/policy.py",weights,RUNS/winner/"outcomes.jsonl"]
    intake=dict(arm="E-0050",run="FR05",actor="E-0050/policy_impl.py",
                weights=weights.relative_to(DIP/"results").as_posix(),reference=(RUNS/winner/"outcomes.jsonl").relative_to(DIP/"results").as_posix(),
                inputs={p.relative_to(DIP/"results").as_posix():sha(p) for p in files})
    write(target/"intake.json",intake)
    write(target/"selection.json",dict(winner=winner,step=step,weights=sha(weights),scores=summary))
    print(winner,sha(weights),flush=True)


if __name__=="__main__":
    freeze()
