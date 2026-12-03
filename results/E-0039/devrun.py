import argparse
from collections import Counter
import multiprocessing
import time
import traceback
from common import BANKS, HERE, ROOT, RUNS, bank, initial, log, read, reference, save, sha, torch
from rollout import rollout,setup

STAGES=("P00","P02s","P04a","P04b","P04c","P05")


def frozen_source(phase):
    if phase=="P00":
        return None
    if phase=="P02s":
        return RUNS/"P01s/u-0008/actor.pt"
    if phase=="P05":
        selection=read(HERE/"selection.json")
        path=HERE/selection["weights"]
        if sha(path)!=selection["sha256"]:
            raise ValueError("Selected weights differ")
        return path
    n=read(HERE/"budget.json")["N"]
    u={"P04a":n//4,"P04b":n//2,"P04c":n}[phase]
    return RUNS/"P03"/f"u-{u:04}"/"actor.pt"


def main(phase,workers):
    out=RUNS/phase
    out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    try:
        lock=read(HERE/"actor-lock.json")
        assert all(sha(ROOT/k)==v for k,v in lock.items())
        path=frozen_source(phase)
        if path is None:
            path=out/"initial.pt"
            torch.save(initial().state_dict(),path)
        data=bank("dev")
        historical=reference()
        save(out/"manifest.json",dict(phase=phase,weights=sha(path),source=str(path.relative_to(HERE)),lock=lock,
             dev=BANKS["dev"][1],workers=workers,hard=phase=="P05",started=time.time()))
        rows=[]
        with multiprocessing.get_context("spawn").Pool(workers,initializer=setup,initargs=("dev",)) as pool:
            for r,_ in pool.imap(rollout,[(n,path,phase=="P05",None) for n in data]):
                rows.append(r)
                log(out/"episodes.jsonl",r)
        exact=sum(all(r[k]==historical[r["name"]][k] for k in ("status","moves","steps")) for r in rows)
        sums=dict(n=len(rows),success=sum(r["success"] for r in rows),identical_g05=exact,
            common_success_steps=sum(r["steps"] for r in rows if r["success"] and historical[r["name"]]["success"]),
            terminal=dict(Counter(r["status"] for r in rows)),episodes_sha256=sha(out/"episodes.jsonl"),
            seconds=time.monotonic()-start)
        save(out/"summary.json",sums)
        print(phase,sums,flush=True)
        if phase=="P00" and exact!=100:
            raise RuntimeError("Warm start and historical G05 differ")
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=STAGES)
    p.add_argument("--workers",type=int,choices=(1,2,3,4),default=3)
    a=p.parse_args()
    main(a.phase,a.workers)
