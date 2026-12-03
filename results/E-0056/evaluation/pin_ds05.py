"""Verify the DS05 handoff and recompute selection from four complete dev records."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BR=HERE.parent
RUN=BR/"runs"
ROOT=BR.parents[1]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    handoff=read(RUN/"DS05-handoff.json")
    assert handoff["phase"]=="DS05"
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    expected_names={json.loads(line)["name"] for line in dev.read_bytes().splitlines()}
    assert sha(dev)=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    ranks=[]
    for u in (2,8,16,24):
        tag=("DS03p" if u==2 else "DS03")+f"-u{u:02}"
        rows=[json.loads(line) for line in (RUN/(tag+"-dev.jsonl")).read_bytes().splitlines()]
        assert len(rows)==len(expected_names)==100 and {r["name"] for r in rows}==expected_names
        assert all(r["steps"]==len(r["moves"]) and r["success"]==(r["status"]=="SUCCESS") for r in rows)
        total=sum(r["success"] for r in rows)
        assert total==read(RUN/(tag+"-score.json"))["success"]
        ranks.append((-total,u,tag))
    neg,u,tag=min(ranks)
    winner=read(RUN/"DS03-selected.json")
    assert winner==handoff["selected"] and (winner["success"],winner["update"],winner["tag"])==(-neg,u,tag)
    weights=RUN/"frozen.pt"
    ref=RUN/(tag+"-dev.jsonl")
    module=BR/"policy_impl.py"
    assert sha(weights)==winner["sha256"]==sha(RUN/(tag+".pt"))
    permitted=[BR/s for s in ("proposals.py","guard_base.py","direction_base.py","route_base.py","solver.cpp","solver.dll")]
    permitted += [ROOT/"results/E-0018/policy.py",*[ROOT/"maze"/(s+".py") for s in ("environment","grid","interface","levels","memory")]]
    dep=handoff["dependencies"]
    assert len(dep)==len(permitted) and {Path(k["path"]).resolve() for k in dep}==set(permitted)
    for rec in dep:
        assert sha(Path(rec["path"]))==rec["sha256"]
    for key,path in (("module",module),("input",dev),("weights",weights),("reference",ref),("score",RUN/(tag+"-score.json"))):
        assert Path(handoff[key]["path"]).resolve()==path and handoff[key]["sha256"]==sha(path)
    runtime=[p for p in permitted if p.is_relative_to(ROOT/"results") and p.suffix in (".py",".dll")]
    pin=dict(experiment=BR.name,run="DS05",module=module.name,weights=weights.relative_to(BR).as_posix(),
             reference=ref.relative_to(BR).as_posix(),reference_sha256=sha(ref),
             runtime={p.relative_to(ROOT).as_posix():sha(p) for p in [module,weights,*runtime]},
             selection=dict(winner=winner,scores=[[-n,index] for n,index,_ in ranks],
                            handoff_sha256=sha(RUN/"DS05-handoff.json"),solver_cpp_sha256=sha(BR/"solver.cpp")),
             runner_sha256=sha(HERE/"replay_pinned.py"))
    with (HERE/"DS05-pins.json").open("x",encoding="utf-8") as file:
        json.dump(pin,file,indent=2)
        file.write("\n")
    print(pin["selection"])


if __name__=="__main__":
    main()
