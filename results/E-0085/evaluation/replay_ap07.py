"""Независимый процесс с разрешённым единственным банком E18-dev."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
from collections import Counter
import gc
import hashlib
from importlib.util import source_from_cache
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
DEV=ROOT/"results/E-0018/data/dev.jsonl"
PINS=HERE/"AP07-pins.json"
FIELDS=("name","family","status","success","steps","moves","refuels","repairs")
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):
    with p.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
def main():
    cfg=json.loads(PINS.read_bytes())
    allpins={ROOT/k:v for k,v in (cfg["runtime"]|cfg["physics"]).items()}
    assert sha(DEV)==cfg["dev_sha256"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    assert sha(Path(__file__))==cfg["runner_sha256"] and all(sha(p)==v for p,v in allpins.items())
    ref=ROOT/cfg["reference"];weight=ROOT/cfg["weight"]
    assert sha(ref)==cfg["reference_sha256"] and sha(weight)==cfg["weight_sha256"]
    bank=[json.loads(s) for s in DEV.read_bytes().splitlines()]
    refs={r["name"]:r for r in (json.loads(s) for s in ref.read_bytes().splitlines())}
    assert len(bank)==len(refs)==100 and {r["name"] for r in bank}==set(refs)
    import torch
    torch.manual_seed(0);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    sys.path[:0]=[str(BR),str(ROOT/"results/E-0018"),str(ROOT)]
    from maze.levels import Level
    from maze.environment import Environment, Status
    from policy import BlindView, MOVES
    active=False
    access=set()
    allowed={os.path.normcase(os.path.abspath(p)) for p in allpins}
    prefix=os.path.normcase(os.path.abspath(ROOT))+os.sep
    venv=os.path.normcase(os.path.abspath(ROOT/"venv"))+os.sep
    def guard(event,args):
        if not active:
            return
        if event in ("subprocess.Popen","os.system","os.spawn","os.startfile"):
            raise RuntimeError(f"actor process: {event}")
        if event not in ("open","ctypes.dlopen") or not args or not isinstance(args[0],(bytes,str)):
            return
        p=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if not p.startswith(prefix) or p.startswith(venv):
            return
        if p.endswith(".pyc"):
            p=os.path.normcase(os.path.abspath(source_from_cache(p)))
        if p not in allowed:
            raise RuntimeError(f"undeclared actor dependency: {p}")
        access.add(p)
    sys.addaudithook(guard)
    dest=HERE/"AP07"
    dest.mkdir(exist_ok=False)
    write(dest/"inputs.json",dict(pin_sha256=sha(PINS),torch=str(torch.__version__),python=sys.version,inputs=cfg))
    before=time.perf_counter()
    try:
        active=True
        from addressed85 import load_policy
        active=False
        matches=Counter()
        groups=Counter({r["family"]:0 for r in bank});stops=Counter();totals=Counter();errors=[]
        with torch.inference_mode(),(dest/"outcomes.jsonl").open("x",encoding="utf-8") as log:
            for case in bank:
                level=Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]]))
                env=Environment(level)
                active=True
                actor=load_policy(weight)
                seq=[]
                while env.status is Status.RUNNING:
                    act=actor(BlindView.observe(env.view))
                    seq.append(str(MOVES.index(act)))
                    env.step(act)
                active=False
                row=dict(name=case["name"],family=case["family"],status=env.status.name,
                         success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(seq),
                         refuels=env.refuels,repairs=env.repairs)
                truth=refs[row["name"]]
                bad=[f for f in FIELDS if row[f]!=truth[f]]
                matches.update(f for f in FIELDS if f not in bad)
                if bad:
                    errors.append(dict(name=row["name"],fields=bad))
                groups[row["family"]]+=row["success"];stops[row["status"]]+=1
                for f in ("steps","refuels","repairs"):
                    totals[f]+=row[f]
                log.write(json.dumps(row)+"\n");log.flush()
                del actor
                gc.collect()
        assert all(sha(p)==v for p,v in allpins.items())
        result=dict(score=sum(groups.values()),maps=100,exact=100-len(errors),differences=errors,matches=matches,
                    families=groups,stops=stops,totals=totals,seconds=time.perf_counter()-before,
                    access=sorted(access),outcomes_sha256=sha(dest/"outcomes.jsonl"),weight_sha256=sha(weight))
        write(dest/"result.json",result)
        print(result["score"],result["exact"],result["totals"],flush=True)
    except BaseException as exc:
        active=False
        write(dest/"failure.json",dict(error=repr(exc),seconds=time.perf_counter()-before))
        raise
if __name__=="__main__":
    main()

