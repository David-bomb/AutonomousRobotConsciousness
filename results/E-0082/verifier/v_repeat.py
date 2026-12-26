"""V82-REPEAT-1. Verify the OP05 handoff and drive its public actor on E18-dev."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=HERE.parents[2]
RUN=STUDY/"runs"
OUT=HERE/"V82-REPEAT-1"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
DEV_SHA="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
HANDOFF=RUN/"OP05-handoff.json"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def put(path,value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value,file,ensure_ascii=False,indent=2)


def freeze():
    handoff=json.loads(HANDOFF.read_bytes())
    assert handoff["device"]=="cpu" and handoff["threads"]==1 and handoff["phase"]=="OP05"
    assert Path(handoff["input"]["path"])==DEV and sha(DEV)==DEV_SHA==handoff["input"]["sha256"]
    names={r["name"] for r in rows(DEV)}
    assert len(names)==100
    candidates=[]
    for update,tag in ((2,"OP03p-u02"),(8,"OP03-u08"),(16,"OP03-u16")):
        rr=rows(RUN/(tag+"-dev.jsonl"))
        assert {r["name"] for r in rr}==names and len(rr)==100
        assert all(r["steps"]==len(r["moves"]) and (r["status"]=="SUCCESS")==r["success"] for r in rr)
        candidates.append((sum(r["success"] for r in rr),update,tag))
    wins,update,tag=min(candidates,key=lambda v:(-v[0],v[1]))
    selected=handoff["selected"]
    assert (wins,update,tag)==(selected["score"],selected["batch"],selected["tag"])
    assert sha(RUN/"frozen.pt")==selected["sha256"]==sha(RUN/(tag+".pt"))
    assert Path(handoff["weights"]["path"])==RUN/"frozen.pt"
    trace=RUN/(tag+"-dev.jsonl")
    assert Path(handoff["reference"]["path"])==trace
    assert Path(handoff["score"]["path"])==RUN/(tag+"-score.json")
    assert Path(handoff["module"]["path"])==STUDY/"policy_impl.py"
    pins={}
    for record in [handoff[k] for k in ("input","weights","module","reference","score")]+handoff["dependencies"]:
        p=Path(record["path"])
        if record in handoff["dependencies"]:
            assert p.is_relative_to(ROOT) and p.suffix in (".py",".hpp",".cpp",".dll")
        digest=sha(p)
        assert digest==record["sha256"]
        pins[p.relative_to(ROOT).as_posix()]=digest
    for p in (HANDOFF,Path(__file__),RUN/"OP03-selected.json"):
        pins[p.relative_to(ROOT).as_posix()]=sha(p)
    return dict(tag=tag,score=wins,weights=sha(RUN/"frozen.pt"),reference=sha(trace),dev=DEV_SHA,
                seed=handoff["seed"],candidates=candidates,hashes=pins)


def replay():
    frozen=json.loads((OUT/"freeze.json").read_bytes())
    assert json.dumps(freeze(),sort_keys=True)==json.dumps(frozen,sort_keys=True)
    os.environ["OMP_NUM_THREADS"]="1"
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    sys.path[:0]=[str(STUDY),str(ROOT/"results/E-0018"),str(ROOT)]
    import torch
    import numpy as np
    import scipy
    from dataclasses import fields
    from maze.levels import Level
    from maze.environment import Environment, Status
    from policy_impl import load_policy, BlindView, MOVES
    assert {f.name for f in fields(BlindView)}=={"position","dx","dy","memory","window","last_move","moved","fuel_distance","repair_distance"}
    torch.manual_seed(frozen["seed"])
    torch.set_num_threads(1)
    output=OUT/"episodes.jsonl"
    with torch.inference_mode(), output.open("x",encoding="utf-8") as file:
        for r in rows(DEV):
            env=Environment(Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])))
            actor=load_policy(RUN/"frozen.pt")
            instance=actor.__wrapped__
            original=instance.features
            observed={}
            def observe_features(view):
                result=original(view)
                base,options,info=result
                observed[view]=(base,options[instance.mode][0],info is not None)
                return result
            # Observe the feature call made by this fresh actor, including its decision-cache hits.
            instance.features=observe_features
            moves=[]
            covered=disagreements=switched=0
            while env.status is Status.RUNNING:
                v=BlindView.observe(env.view)
                move=actor(v)
                b,a,ok=observed[v]
                code=MOVES.index(move)
                assert code in (a,b)
                covered+=int(ok)
                disagreements+=int(a!=b)
                switched+=int(a!=b and code==a)
                moves.append(str(code))
                env.step(move)
            del instance.features
            data=dict(name=r["name"],family=r["family"],status=env.status.name,
                      success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(moves),
                      repairs=env.repairs,refuels=env.refuels,covered=covered,disagreements=disagreements,
                      switched=switched,cache_misses=actor.cache_info().misses)
            file.write(json.dumps(data,ensure_ascii=False)+"\n")
            file.flush()
    ours=rows(output)
    refs=rows(RUN/(frozen["tag"]+"-dev.jsonl"))
    by_name={r["name"]:r for r in refs}
    complete=len(ours)==len(refs)==len(by_name)==100 and set(by_name)=={r["name"] for r in ours}
    diff=[(r["name"],k,v,by_name.get(r["name"],{}).get(k)) for r in ours for k,v in r.items()
          if v!=by_name.get(r["name"],{}).get(k)]
    fam=Counter()
    for r in ours:fam[r["family"]]+=r["success"]
    unchanged=json.dumps(freeze(),sort_keys=True)==json.dumps(frozen,sort_keys=True)
    report=dict(exact=complete and not diff,unchanged=unchanged,differences=diff,
                finishes=sum(fam.values()),families=fam,stops=Counter(r["status"] for r in ours),
                commands=sum(r["steps"] for r in ours),episodes_sha=sha(output),
                covered=sum(r["covered"] for r in ours),switched=sum(r["switched"] for r in ours),
                disagreements=sum(r["disagreements"] for r in ours),
                python=sys.version,torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__)
    put(OUT/"verification.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="differences"}))
    return not (report["exact"] and unchanged)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("freeze","run"))
    if cli.parse_args().stage=="freeze":
        frozen=freeze()
        OUT.mkdir(exist_ok=True)
        put(OUT/"freeze.json",frozen)
        print(json.dumps({k:v for k,v in frozen.items() if k!="hashes"}))
    else:
        sys.exit(replay())
