"""Run the central one-view entry for all preselected training starts and inventory runtime files."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from banks import HERE,ROOT,save
def main():
    frozen=(HERE/"freeze.json").read_bytes();cand=json.loads(frozen)["candidate"]
    config=dict(candidate=cand,freeze=sha256(frozen).hexdigest());save(HERE/"selection.json",config)
    expected={r["geometry"]:r["runs"][cand] for r in map(json.loads,(HERE/"held-first.jsonl").read_bytes().splitlines())}
    maps=list(map(json.loads,(HERE/"first-train.jsonl").read_bytes().splitlines()));assert len(maps)==len(expected)==100
    native=set();access=set();watch=True
    def observe(event,args):
        if not watch or not args or not isinstance(args[0],str):return
        if event=="ctypes.dlopen":native.add(args[0])
        elif event=="open":
            p=args[0]
            if p.lower().endswith((".json",".pt",".dll",".bin",".npz")):access.add(p)
    sys.addaudithook(observe)
    from inverse_entry import load
    ctrl=load((HERE/"selection.json").read_bytes())
    from maze.environment import Environment,Status
    from maze.interface import Move
    from maze.levels import Level
    moves=tuple(Move);output=[];count=0
    with (HERE/"smoke.jsonl").open("w",encoding="utf8") as dest:
        for r in maps:
            e=Environment(Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]])),health_period=2)
            seq=bytearray()
            while e.status is Status.RUNNING:
                q=ctrl.scores(e.view);assert q.shape==(8,)
                a=int(q.argmax());seq.append(a);e.step(moves[a])
            ref=expected[r["geometry"]];assert bytes(seq)==bytes(map(int,ref["actions"])) and e.status.name==ref["status"]
            out=dict(name=r["name"],id=r["name"],geometry=r["geometry"],tier=r["tier"],family=r["family"],outcome=e.status.name,
                    steps=e.steps,refuels=e.refuels,repairs=e.repairs,position=e.position,fuel=e.fuel,health=e.health,
                    actions=seq.hex(),actions_sha256=sha256(seq).hexdigest())
            dest.write(json.dumps(out,separators=(",",":"))+"\n");dest.flush();count+=len(seq);output.append(out)
            if len(output)%20==0:print("one-view smoke",len(output),count,flush=True)
    watch=False
    paths={Path(s).resolve() for s in native|access}
    paths.update(Path(m.__file__).resolve() for m in sys.modules.values() if getattr(m,"__file__",None) and str(m.__file__).endswith(".py"))
    filtered={}
    for p in paths:
        if (p.is_relative_to(ROOT) and not p.is_relative_to(ROOT/"venv") or p.is_relative_to(HERE)) and p.is_file() and p.name not in ("banks.py","smoke.py"):
            key="local/"+p.relative_to(HERE).as_posix() if p.is_relative_to(HERE) else "diplom/"+p.relative_to(ROOT).as_posix()
            filtered[key]=sha256(p.read_bytes()).hexdigest()
    import numpy,torch
    info=dict(n=len(output),actions=count,success=sum(r["outcome"]=="SUCCESS" for r in output),
              smoke=sha256((HERE/"smoke.jsonl").read_bytes()).hexdigest(),source=sha256((HERE/"first-train.jsonl").read_bytes()).hexdigest(),
              freeze=sha256(frozen).hexdigest(),algorithm_matches_reference=100,
              platform=dict(python=sys.version,numpy=numpy.__version__,torch=torch.__version__),
              runtime=dict(sorted(filtered.items())))
    save(HERE/"smoke-summary.json",info);print("all 100 action sequences agree",count,flush=True)
if __name__=="__main__":main()
