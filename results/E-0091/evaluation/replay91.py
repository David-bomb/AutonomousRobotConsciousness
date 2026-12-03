"""Один автономный физический повтор замороженного u32 на открытой E18-dev."""
from collections import Counter
import gc
import hashlib
from importlib.util import source_from_cache
import json
import os
from pathlib import Path
import sys
import time

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
os.environ["CUDA_VISIBLE_DEVICES"]=""
HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]
FIELDS=("name","family","status","success","steps","moves","refuels","repairs")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines()]


def save(p,record):
    with p.open("x",encoding="utf-8") as f:
        json.dump(record,f,indent=2,ensure_ascii=False)


def main():
    before=time.perf_counter()
    cfg=read(HERE/"RV91-F-inputs.json")
    dev=ROOT/"results/E-0018/data/dev.jsonl"
    assert sha(dev)==cfg["dev_sha256"]=="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
    pinned={ROOT/k:v for k,v in cfg["files"].items()}
    assert all(sha(p)==s for p,s in pinned.items()) and sha(Path(__file__))==cfg["runner_sha256"]
    ref=ROOT/cfg["reference"]
    assert sha(ref)==cfg["reference_sha256"]
    cases=rows(dev)
    refs={r["name"]:r for r in rows(ref)}
    assert len(cases)==len(refs)==100 and set(refs)=={r["name"] for r in cases}
    weight=ROOT/cfg["weight"]
    assert weight in pinned
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(0)
    sys.path[:0]=[str(BR),str(ROOT/"results/E-0018"),str(ROOT)]
    from maze.levels import Level
    from maze.environment import Environment, Status
    from policy import BlindView,MOVES
    active=False
    access=set()
    allowed={os.path.normcase(os.path.abspath(p)) for p in pinned}
    project=os.path.normcase(os.path.abspath(ROOT))+os.sep
    venv=os.path.normcase(os.path.abspath(ROOT/"venv"))+os.sep
    def guard(event,args):
        if not active:
            return
        if event in ("subprocess.Popen","os.system","os.spawn","os.startfile"):
            raise RuntimeError(f"actor subprocess {event}")
        if event not in ("open","ctypes.dlopen") or not args or not isinstance(args[0],(bytes,str)):
            return
        path=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if not path.startswith(project) or path.startswith(venv):
            return
        if path.endswith(".pyc"):
            path=os.path.normcase(os.path.abspath(source_from_cache(path)))
        if path not in allowed:
            raise RuntimeError(f"unlisted project file: {path}")
        access.add(path)
    sys.addaudithook(guard)
    dest=HERE/"RV91-F"
    dest.mkdir(exist_ok=False)
    save(dest/"inputs.json",dict(pin_sha256=sha(HERE/"RV91-F-inputs.json"),config=cfg,
                                torch=str(torch.__version__),python=sys.version,threads=1))
    try:
        active=True
        from policy_impl import load_policy
        active=False
        hits=Counter();totals=Counter();stops=Counter();families={r["family"]:0 for r in cases};mismatch=[]
        with torch.inference_mode(),(dest/"outcomes.jsonl").open("x",encoding="utf-8") as f:
            for case in cases:
                initial=Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]]))
                env=Environment(initial)
                active=True
                act=load_policy(weight)
                seq=[]
                while env.status is Status.RUNNING:
                    cmd=act(BlindView.observe(env.view))
                    seq.append(str(MOVES.index(cmd)))
                    env.step(cmd)
                active=False
                row=dict(name=case["name"],family=case["family"],status=env.status.name,
                         success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(seq),
                         refuels=env.refuels,repairs=env.repairs)
                bad=[k for k in FIELDS if row[k]!=refs[case["name"]][k]]
                hits.update(k for k in FIELDS if k not in bad)
                if bad:mismatch.append(dict(name=case["name"],fields=bad))
                for k in ("refuels","repairs","steps"):
                    totals[k]+=row[k]
                families[case["family"]]+=row["success"];stops[row["status"]]+=1
                f.write(json.dumps(row)+"\n");f.flush()
                del act
                gc.collect()
        assert all(sha(p)==s for p,s in pinned.items())
        info=dict(maps=100,score=sum(families.values()),exact=100-len(mismatch),families=families,stops=stops,
                  totals=totals,field_matches=hits,mismatches=mismatch,project_files_opened=sorted(access),
                  weight_sha256=sha(weight),outcomes_sha256=sha(dest/"outcomes.jsonl"),seconds=time.perf_counter()-before)
        save(dest/"result.json",info)
        print(info["score"],info["exact"],info["totals"])
    except BaseException as e:
        active=False
        save(dest/"failure.json",dict(error=repr(e),seconds=time.perf_counter()-before))
        raise
if __name__=="__main__":
    main()

