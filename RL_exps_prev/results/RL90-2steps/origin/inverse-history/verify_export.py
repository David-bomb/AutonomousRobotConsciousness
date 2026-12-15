"""Check the physical public entry from the mirror on ordinary-observation episodes."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
def load_entry(folder):
    sp=importlib.util.spec_from_file_location("verified_diplom_inverse",folder/"inverse_entry.py")
    mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
    return mod.load((folder/"selection.json").read_bytes())
def run(folder):
    manifest=json.loads((folder/"seal.json").read_bytes())
    for f,h in manifest["files"].items():
        assert sha256((folder/f).resolve().read_bytes()).hexdigest()==h,f
    solve=load_entry(folder)
    from maze.environment import Environment,Status
    from maze.levels import Level
    from maze.interface import Move
    cand=json.loads((folder/"freeze.json").read_bytes())["candidate"]
    maps={r["geometry"]:r for s in ("first","second") for r in map(json.loads,(folder/(s+"-train.jsonl")).read_bytes().splitlines())}
    runs=[z for s in ("first","second") for z in map(json.loads,(folder/("held-"+s+".jsonl")).read_bytes().splitlines())]
    ordered=sorted(runs,key=lambda z:(z["runs"][cand]["status"]==z["runs"]["parent"]["status"],
                                       not bool(z["runs"][cand]["edits"]),z["geometry"]))
    checks=[];moves=tuple(Move)
    for z in [*ordered[:2],ordered[-1]]:
        r=maps[z["geometry"]];level=Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))
        e=Environment(level,health_period=2);aa=[]
        while e.status is Status.RUNNING:
            v=e.view;q=solve.scores(v);assert q.shape==(8,)
            i=int(q.argmax());aa.append(str(i));e.step(moves[i])
        actual=z["runs"][cand]
        assert "".join(aa)==actual["actions"] and e.status.name==actual["status"]
        checks.append(dict(geometry=r["geometry"],n=len(aa),status=e.status.name,edited=bool(actual["edits"])))
    private=[str(Path(m.__file__).resolve()) for n,m in sys.modules.items() if n.startswith("_diplom_origin_") and getattr(m,"__file__",None)]
    assert private and all(Path(p).parent==folder.resolve() for p in private)
    return dict(research_freeze=sha256((folder/"freeze.json").read_bytes()).hexdigest(),
                central_seal=sha256((folder/"seal.json").read_bytes()).hexdigest(),checked_runtime_files=len(manifest["files"]),
                native_libraries=sum(n.endswith(".dll") for n in manifest["files"]),runs=checks,modules=private)
if __name__=="__main__":print(json.dumps(run(Path(sys.argv[1]).resolve())))
