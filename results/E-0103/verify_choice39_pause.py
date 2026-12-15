"""Подтвердить границу ручной паузы без обучения и оценочных заездов."""
from pathlib import Path
import json
import msvcrt
import zipfile
import torch
from protocol import HERE,course,digest,read
from early_family39 import LEADER

OUT=HERE/"pause-20261212-0215"


def main():
    torch.set_num_threads(1)
    for path in [HERE/"resume-program.lock",HERE/"dispatch-queue.lock",*(HERE/"runs").glob("*/branch.lock")]:
        with path.open("rb") as f:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBRLCK,1)
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
    root=HERE/"leader39-choice-student"
    choices=read(root/"nominations.json")["choices"]
    names=["retention39-g1-direct",*dict.fromkeys("own-choice39-"+p["arm"]+"-"+str(p["step"]) for p in choices.values())]
    branches={}
    for name in names:
        b=HERE/"runs"/f"grpo-g4-{name}-s95002-elite-transfer"
        points={}
        for path in b.glob("*/summary.json"):
            s=read(path)
            assert s["weights"]==digest(path.parent/"weights.pt")
            dev=read(path.parent/"dev/rides.json")
            stage=read(path.parent/"stage/rides.json")
            assert len(dev)==len(stage)==100
            assert sum(r["success"] for r in dev)==s["dev"] and sum(r["qualified"] for r in stage)==s["stage"]
            points[int(path.parent.name)]={k:s[k] for k in ("dev","stage","commands","updates","groups","weights")}
        budget=max(points)
        p=points[budget]
        ck=torch.load(b/"state.pt",weights_only=False,map_location="cpu")
        for k in ("commands","updates","groups"): assert ck[k]==p[k]
        assert all(k in ck for k in ("net","adam","cpu","cuda","rng","history","schedule","tape"))
        assert ck["adam"]["state"] and len(ck["cpu"]) and len(ck["cuda"]) and ck["tape"]==(b/"groups.jsonl").stat().st_size
        frozen=torch.load(b/str(budget)/"weights.pt",weights_only=True,map_location="cpu")["state"]
        assert ck["net"].keys()==frozen.keys() and all(torch.equal(v,frozen[k]) for k,v in ck["net"].items())
        branches[name]=dict(points=points,state=digest(b/"state.pt"),complete_tape=digest(b/"groups.jsonl"))
    src=HERE/"cohort39"
    for p in src.rglob("*.json"): read(p)
    for p in src.glob("packed/*.npz"):
        with zipfile.ZipFile(p) as z: assert z.testzip() is None
    packs=list(src.glob("packed/*.json"))
    assert all(read(p)["sha"]==digest(p.with_suffix(".npz")) for p in packs)
    attr=HERE/"choice39-attribution"
    for p in attr.rglob("*.json"): read(p)
    cpu={p.name:dict(free_shards=len(list(p.glob("free/*.json"))),cases=len(list(p.glob("cases/*.json"))),
                     complete=(p/"report.json").is_file()) for p in attr.iterdir() if p.is_dir()}
    snapshots=list((HERE/"runs").glob("*/*/summary.json"))
    best=max(read(p)["dev"] for p in snapshots)
    leader=read(LEADER/"dev-native-cpu-replay.json")
    assert best==leader["dev"] and leader["all_records_equal"] and leader["weights"]==digest(LEADER/"weights.pt")
    last=None
    for line in (HERE/"events.jsonl").open(encoding="utf-8"):
        e=json.loads(line)
        if e["event"]=="measured": last=e
    assert last and last["config"]["origin"] in names
    todo=next((b,n) for b in (1024,4096,16384) for n in names if b not in branches[n]["points"])
    report=dict(reason="explicit user pause after current frozen CUDA evaluation; exclusive lock gated next branch before training",
                code=digest(Path(__file__)),roster=digest(HERE/"phase-roster.json"),checkpoints=branches,
                next_budget=todo[0],next_origin=todo[1],stable=last,last_closed=digest(HERE/"through-leader39-refreshed-course/receipt.json"),
                online_snapshots=len(snapshots),online_branches=len({p.parent.parent for p in snapshots}),best_dev=best,
                best_weights=leader["weights"],best_commands=leader["commands"],prep_complete=len(read(root/"nominations.json")["points"]),
                full_cpu_route_check=digest(HERE/"choice39-route-support/result.json"),attribution=cpu,
                sampled_parents=len(list(src.glob("rides/*.json"))),packed_receipts=len(packs),
                temporary_files=[p.relative_to(HERE).as_posix() for r in (src,attr) for p in r.rglob("*.tmp")],
                diagnostics_resume=["cohort39_data.py","choice39_attribution.py"],online_resume="resume_program.py --resume",
                dispatcher_released=True,all_branch_locks_released=True)
    course.register(OUT/"receipt.json",report)
    print({k:report[k] for k in ("online_snapshots","online_branches","best_dev","next_budget","next_origin","sampled_parents","packed_receipts","temporary_files","attribution")})


if __name__=="__main__": main()
