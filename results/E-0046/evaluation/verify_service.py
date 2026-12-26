"""Verify the frozen 10/25/40 selection and repeat its 100 E-0018 dev episodes."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time


ROOT=Path("C:/Users/David/University/Diplom")
RESULTS=ROOT/"results"
DEV=RESULTS/"E-0018/data/dev.jsonl"
DEV_HASH="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
ENGINE=RESULTS/"E-0022/evaluation/repeat.py"
ENGINE_HASH="817b72fed5bc1e6415cec4aaa28828556f9bb8069d29e7becbb1024b4cf6b862"
PHYSICS={"environment":"1c735a6ea91ef7bbcf68f17487974c42a35dc06f2fd53b2a7899bf344712372b","grid":"e0e0e0a3bc7912a2d08f68210d980cafe78aa810bd7a68bc9d57461d9661d867",
         "levels":"6b100178a475715d90399ca3aa9cf32530981d94af2ceaa0b6467bb6a247a842","interface":"71009a026fe9825b31c66f416bd0ae7e8fa21f780d08e42ac5b1ab3d7aab662f",
         "memory":"026f40914da9f29b687b181884c11dcd1ba521a8b8aa06b4292e90f1bdb67b57"}
CONFIG={"U06":("E-0043","U05","U04t"),"Q05":("E-0046","Q04","Q03t")}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path,value):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(value,f,indent=2,ensure_ascii=False)
        f.write("\n")


def rows(path):
    return [json.loads(v) for v in path.read_bytes().splitlines()]


def pin(name,ev):
    branch,phase,training=CONFIG[name]
    d=RESULTS/branch
    src=d/"runs"/phase
    meta=json.loads((src/"inputs.json").read_bytes())
    assert digest(DEV)==meta["dev"]==DEV_HASH and digest(ENGINE)==ENGINE_HASH
    names={r["name"] for r in rows(DEV)}
    assert len(names)==100
    summary=rows(src/"scores.jsonl")
    assert [r["tag"] for r in summary]==["rl-10","rl-25","rl-40"]
    table=[]
    for r in summary:
        t=r["tag"]
        path=src/(t+".jsonl")
        trace=rows(path)
        assert len(trace)==100 and {ep["name"] for ep in trace}==names
        assert all(len(ep["moves"])==ep["steps"] and ep["success"]==(ep["status"]=="SUCCESS") for ep in trace)
        wins=[ep for ep in trace if ep["success"]]
        assert r["score"]==len(wins) and sum(ep["steps"] for ep in wins)==r["steps"]
        table.append(dict(tag=t,success=len(wins),success_steps=r["steps"],update=int(t.split("-")[1]),
                          weights_hash=digest(d/"runs"/training/(t+".pt")),reference_hash=digest(path)))
    win=min(table,key=lambda r:(-r["success"],r["success_steps"],r["update"]))
    weights=src/"frozen.pt"
    reference=src/(win["tag"]+".jsonl")
    assert digest(weights)==win["weights_hash"]
    if name=="Q05":
        chosen=json.loads((src/"selection.json").read_bytes())
        assert (chosen["update"],chosen["weights"],chosen["score"])==(win["update"],win["weights_hash"],win["success"])
    assets={RESULTS/"E-0018/policy.py":"7ba3f58990515b438311ffe8f4e29a269bb67523e71633712cd5ffa7adedaa2e"}
    for module in ("policy_impl.py","guard_base.py","direction_base.py","route_base.py")+(("site_base.py",) if name=="U06" else ()):
        assets[d/module]=meta["code"][module]
    if name=="Q05":
        hand=RESULTS/"E-0035/handoff-manifest.json"
        assert digest(hand)=="ac57264abdefd98a81837d8de12c20537028376cfa6037ac7ce071ce8947d872"
        old=json.loads(hand.read_bytes())["code_and_data"]
        for path in ("E-0035/policy_impl.py","E-0032/policy_impl.py","E-0032/route_base.py","E-0032/runs/Z01T/update-3000.pt",
                     "E-0020/itinerary/runs/I02/frozen.pt","E-0021/learned-frontier/learned.dll","E-0021/learned-frontier/learned.cpp"):
            assets[RESULTS/path]=old["results/"+path]
    assets.update({weights:win["weights_hash"],reference:win["reference_hash"]})
    assert all(digest(p)==v for p,v in assets.items())
    assert all(digest(ROOT/"maze"/(p+".py"))==v for p,v in PHYSICS.items())
    report=dict(run=name,selected=win,candidates=table,weights=weights.relative_to(d).as_posix(),reference=reference.relative_to(d).as_posix(),
                sha256={p.relative_to(RESULTS).as_posix():v for p,v in assets.items()},dev_sha256=DEV_HASH,
                runner_sha256=digest(Path(__file__)),engine_sha256=ENGINE_HASH,physics=PHYSICS,scores_sha256=digest(src/"scores.jsonl"))
    save(ev/(name+"-pins.json"),report)
    print(win,flush=True)


def replay(name,ev):
    pins=ev/(name+"-pins.json")
    p=json.loads(pins.read_bytes())
    assert digest(Path(__file__))==p["runner_sha256"] and digest(ENGINE)==p["engine_sha256"]==ENGINE_HASH
    assert all(digest(ROOT/"maze"/(n+".py"))==v for n,v in PHYSICS.items())
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.path.insert(0,str(ENGINE.parent))
    import repeat
    repeat.BRANCH[name]=CONFIG[name][0]
    out=ev/name
    out.mkdir(exist_ok=False)
    save(out/"started.json",dict(epoch=time.time(),pins_sha256=digest(pins)))
    try:
        repeat.replay(name,out)
        original={r["name"]:r for r in rows(ev.parent/p["reference"])}
        actual=rows(out/"outcomes.jsonl")
        fields=("name","family","moves","status","success","steps")
        matches={k:sum(r[k]==original[r["name"]][k] for r in actual) for k in fields}
        assert len(actual)==100 and min(matches.values())==100
        save(out/"check.json",dict(commands=sum(r["steps"] for r in actual),matches=matches,
                                   trace_sha256=digest(out/"outcomes.jsonl"),result_sha256=digest(out/"result.json")))
    except BaseException as exc:
        save(out/"failed.json",dict(error=repr(exc)))
        raise


if __name__=="__main__":
    name,action=sys.argv[1:]
    ev=RESULTS/CONFIG[name][0]/"evaluation"
    ev.mkdir(exist_ok=True)
    {"pin":pin,"replay":replay}[action](name,ev)
