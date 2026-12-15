"""Independent deterministic E18-dev run for one registered, frozen policy."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, source_from_cache, spec_from_file_location
import json
import os
from pathlib import Path
import sys

ROOT=Path("C:/Users/David/University/Diplom")
RESULTS=ROOT/"results"
DEV=RESULTS/"E-0018/data/dev.jsonl"
DEV_SHA="c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"
FIELDS=("name","family","status","success","steps","moves","refuels","repairs")
PHYSICS={"environment":"1c735a6ea91ef7bbcf68f17487974c42a35dc06f2fd53b2a7899bf344712372b",
         "levels":"6b100178a475715d90399ca3aa9cf32530981d94af2ceaa0b6467bb6a247a842",
         "interface":"71009a026fe9825b31c66f416bd0ae7e8fa21f780d08e42ac5b1ab3d7aab662f",
         "memory":"026f40914da9f29b687b181884c11dcd1ba521a8b8aa06b4292e90f1bdb67b57",
         "grid":"e0e0e0a3bc7912a2d08f68210d980cafe78aa810bd7a68bc9d57461d9661d867"}


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x",encoding="utf-8") as file:
        json.dump(data,file,ensure_ascii=False,indent=2)
        file.write("\n")


def run(pin_path):
    pins=json.loads(pin_path.read_bytes())
    base=RESULTS/pins["experiment"]
    out=base/"evaluation"/pins["run"]
    actor_file=base/pins["module"]
    weights=base/pins["weights"]
    reference=base/pins["reference"]
    runtime={ROOT/s:h for s,h in pins["runtime"].items()}
    assert weights in runtime and actor_file in runtime
    assert all(p.resolve().is_relative_to(RESULTS.resolve()) and p.suffix in (".py",".pt",".dll") for p in runtime)
    assert all(sha(p)==h for p,h in runtime.items())
    assert sha(Path(__file__))==pins["runner_sha256"] and sha(reference)==pins["reference_sha256"]
    assert sha(DEV)==DEV_SHA and all(sha(ROOT/"maze"/(p+".py"))==h for p,h in PHYSICS.items())
    cases=[json.loads(line) for line in DEV.read_bytes().splitlines()]
    ref=[json.loads(line) for line in reference.read_bytes().splitlines()]
    expected={r["name"]:r for r in ref}
    assert len(cases)==len(ref)==len(expected)==100 and set(expected)=={r["name"] for r in cases}
    assert sorted(Counter(r["family"] for r in cases).values())==[10]*10
    assert all(set(FIELDS)<=r.keys() and r["steps"]==len(r["moves"]) for r in ref)
    os.environ.update(CUDA_VISIBLE_DEVICES="",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    import torch
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sys.path[:0]=[str(base),str(RESULTS/"E-0018"),str(ROOT)]
    from maze.levels import Level
    from maze.environment import Environment, Status
    from policy import BlindView, MOVES
    assert Path(sys.modules["policy"].__file__).resolve()==(RESULTS/"E-0018/policy.py").resolve()
    reads=set()
    active=False
    allowed={os.path.normcase(os.path.abspath(p)) for p in runtime}
    prefix=os.path.normcase(os.path.abspath(RESULTS))+os.sep
    def boundary(event,args):
        if not active:
            return
        if event in ("subprocess.Popen","os.system","os.spawn","os.startfile"):
            raise RuntimeError(f"Unexpected actor execution: {event}")
        if event not in ("open","ctypes.dlopen") or not args or not isinstance(args[0],(bytes,str)):
            return
        loc=os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if not loc.startswith(prefix):
            return
        if loc.endswith(".pyc"):
            loc=os.path.normcase(source_from_cache(loc))
        if loc not in allowed:
            raise RuntimeError(f"Undeclared actor dependency: {loc}")
        reads.add(loc)
    sys.addaudithook(boundary)
    out.mkdir(exist_ok=False)
    write(out/"inputs.json",dict(pin_sha256=sha(pin_path),dev_sha256=DEV_SHA,physics=PHYSICS,pins=pins,
                                 torch=str(torch.__version__),python=sys.version,threads=1))
    try:
        active=True
        spec=spec_from_file_location("independent_registered_actor",actor_file)
        module=module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        active=False
        diffs=[]
        matches=Counter()
        counts=Counter({r["family"]:0 for r in cases})
        terminals=Counter()
        totals=Counter()
        reasons=Counter()
        changed_from_guard=Counter()
        with (out/"outcomes.jsonl").open("x",encoding="utf-8") as log, torch.inference_mode():
            for case in cases:
                lvl=Level.parse("\n".join([case["name"],f'{case["fuel"]} {case["health"]}',*case["grid"]]))
                scene=Environment(lvl)
                active=True
                actor=module.load_policy(weights)
                probe=module.load_policy(weights)
                @lru_cache(maxsize=256)
                def inspect_view(v):
                    _,base,_,detail=probe.encode(v)
                    return detail["reason"],probe.guard(v),base
                moves=[]
                while scene.status is Status.RUNNING:
                    v=BlindView.observe(scene.view)
                    action=actor(v)
                    reason,guard,base=inspect_view(v)
                    reasons[reason]+=1
                    changed_from_guard[reason]+=int(action!=guard)
                    assert base[MOVES.index(action)]>-9999
                    moves.append(str(MOVES.index(action)))
                    scene.step(action)
                active=False
                r=dict(name=case["name"],family=case["family"],status=scene.status.name,
                       success=int(scene.status is Status.SUCCESS),steps=scene.steps,
                       moves="".join(moves),refuels=scene.refuels,repairs=scene.repairs)
                errors=[k for k in FIELDS if r[k]!=expected[r["name"]][k]]
                if errors:
                    diffs.append(dict(name=r["name"],fields=errors))
                matches.update(k for k in FIELDS if k not in errors)
                counts[r["family"]]+=r["success"]
                terminals[r["status"]]+=1
                for k in ("steps","repairs","refuels"):
                    totals[k]+=r[k]
                log.write(json.dumps(r)+"\n")
                log.flush()
        assert all(sha(p)==h for p,h in runtime.items()) and sha(reference)==pins["reference_sha256"]
        result=dict(run=pins["run"],maps=100,score=sum(counts.values()),exact=100-len(diffs),differences=diffs,
                    matches=matches,by_family=counts,terminals=terminals,totals=totals,actor_files=sorted(reads),
                    outcomes_sha256=sha(out/"outcomes.jsonl"),weight_sha256=sha(weights),reference_sha256=sha(reference))
        write(out/"result.json",result)
        assert sum(reasons.values())==totals["steps"]
        write(out/"observed-commands.json",dict(reasons=reasons,changed_from_guard=changed_from_guard,
             fallback_steps=sum(v for k,v in reasons.items() if k not in ("sample","fixed")),
             fallback_changed=sum(v for k,v in changed_from_guard.items() if k not in ("sample","fixed"))))
        print(json.dumps(result),flush=True)
    except BaseException as exc:
        active=False
        write(out/"failed.json",dict(error=repr(exc)))
        raise


if __name__=="__main__":
    run(Path(sys.argv[1]))
