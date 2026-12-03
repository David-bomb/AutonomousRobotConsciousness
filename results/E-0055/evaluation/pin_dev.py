"""Recompute the registered ranking for E55 and E57 from the complete, named dev logs."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT=Path("C:/Users/David/University/Diplom")
RESULTS=ROOT/"results"
VIEW_SHA="7ba3f58990515b438311ffe8f4e29a269bb67523e71633712cd5ffa7adedaa2e"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    rr=[json.loads(line) for line in path.read_bytes().splitlines()]
    assert len(rr)==len({r["name"] for r in rr})==100
    assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in rr)
    return {r["name"]:r for r in rr}


def pair(left,right):
    assert set(left)==set(right)
    return dict(gained=sum(left[k]["success"]>r["success"] for k,r in right.items()),
                lost=sum(left[k]["success"]<r["success"] for k,r in right.items()),
                identical_commands=sum(left[k]["moves"]==r["moves"] for k,r in right.items()))


def rv(br):
    log=br/"runs"
    n=read(br/"budget.json")["N"]
    initial=rows(log/"RV00/episodes.jsonl")
    models={}
    panel={}
    for arm in "AR":
        dev=log/("RV03"+arm)
        fit=log/("RV02R1" if arm=="R" else "RV02A")
        p=fit/f"u-{n:04d}"/"actor.pt"
        rr=rows(dev/"episodes.jsonl")
        success=sum(r["success"] for r in rr.values())
        summary=read(dev/"summary.json")
        assert summary["success"]==success and summary["weights"]==sha(p)
        assert sha(dev/"episodes.jsonl")==summary["episodes"] and read(fit/"summary.json")["last"]==n
        models[arm]=(p,dev/"episodes.jsonl")
        panel[arm]=rr
    scores={k:sum(r["success"] for r in rr.values()) for k,rr in panel.items()}
    winner=min(scores,key=lambda a:(-scores[a],a))
    weight,ref=models[winner]
    selection=read(br/"selection.json")
    assert selection["phase"]=="RV03"+winner and selection["score"]==scores[winner]
    assert (br/selection["weight"]).resolve()==weight.resolve() and (br/selection["reference"]).resolve()==ref.resolve()
    assert selection["weights_sha256"]==sha(weight) and selection["reference_sha256"]==sha(ref)
    assert selection["code_lock"]==sha(br/"code-lock.json") and selection["dev"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    lock={ (br/k).resolve():v for k,v in read(br/"code-lock.json").items()}
    assert all(sha(k)==v for k,v in lock.items())
    code=[br/"policy_impl.py",RESULTS/"E-0039/policy_impl.py",RESULTS/"E-0018/policy.py",
          *[RESULTS/"E-0021/conditional/guarded"/p for p in ("direction_base.py","route_base.py")]]
    config=dict(winner=winner,scores=scores,R_vs_A=pair(panel["R"],panel["A"]),R_vs_initial=pair(panel["R"],initial),
                author_selection_sha256=sha(br/"selection.json"))
    return weight,ref,code,config


def gr(br):
    run=br/"runs"
    picks=[]
    panel={}
    refs=rows(run/"GR01/structured.jsonl")
    for u in (8,16,24):
        ref=run/"GR03"/f"rl-{u:02}.jsonl"
        data=rows(ref)
        assert set(data)==set(refs)
        wins=[r for r in data.values() if r["success"]]
        weight=run/"GR02t"/f"step-{u:02}.pt"
        summary=read(run/"GR03"/f"rl-{u:02}-summary.json")
        assert (len(wins),sum(r["steps"] for r in wins))==(summary["score"],summary["successful_steps"])
        picks.append((-len(wins),summary["successful_steps"],u,sha(weight)))
        panel[u]=(weight,ref,data)
    neg,ss,u,w=min(picks)
    s=read(run/"GR03/selection.json")
    assert (s["score"],s["successful_steps"],s["batch"],s["weight_sha256"])==(-neg,ss,u,w)
    weight,ref,data=panel[u]
    start=read(run/"GR00/start.json")["source"]
    stop=read(run/"GR03/start.json")["source"]
    code=[br/f for f in ("policy_impl.py","grammar.py","guard_base.py","direction_base.py","route_base.py")]
    assert all(sha(p)==start[p.name]==stop[p.name] for p in code)
    return weight,ref,[*code,RESULTS/"E-0018/policy.py"],dict(winner=u,ranking=sorted(picks),vs_initial=pair(data,refs))


def main(name,engine):
    br=RESULTS/{"RV04":"E-0055","GR04":"E-0057"}[name]
    assert sha(RESULTS/"E-0018/policy.py")==VIEW_SHA
    weight,ref,code,config=(rv if name=="RV04" else gr)(br)
    pin=dict(experiment=br.name,run=name,module="policy_impl.py",weights=weight.relative_to(br).as_posix(),
             reference=ref.relative_to(br).as_posix(),reference_sha256=sha(ref),
             runtime={p.relative_to(ROOT).as_posix():sha(p) for p in [*code,weight]},selection=config,runner_sha256=sha(engine))
    with (br/"evaluation"/(name+"-pins.json")).open("x",encoding="utf-8") as file:
        json.dump(pin,file,indent=2)
        file.write("\n")
    print(name,config,sha(weight),flush=True)


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]))
