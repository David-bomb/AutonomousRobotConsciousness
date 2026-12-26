from common import HERE,RUN,read,write,sha
from controller import CONFIG
import sys

def lock(stage):
    files=("common.py","features.py","graph.py","messages.cpp","messages.dll","controller.py","physical.py",
           "learn_edges.py","fit.py","data.py","edges.json","weights.npz","direction.json","plan.md","banks.json","examples.json")
    previous=RUN/"wave9/selection.json"
    parent_files=("wave9/seal.json","wave9/first_combined.py","wave9/selection.json",
                  "origin/arrival-arbitration/sources.py","geodesics/geodesic-fuel/common.py")
    obj=dict(files={k:sha(HERE/k) for k in files},w9_selection=sha(previous),
             parents={k:sha(RUN/k) for k in parent_files})
    if stage=="pick":
        obj.update(modes=["wave9"]+[f+"/"+m for f in ("connected","disconnected","uniform") for m in CONFIG],
            selection="Among connected modes, maximize completed trips, then minimize lost formerly successful trips, then minimize changed trajectories, then choose registered configuration order. Apply that same gate to disconnected and uniform controls. Report separately optimized controls as secondary.")
        target=HERE/"pick-lock.json"
    else:
        result=read(HERE/"pick-summary.json");modes=result["modes"];pairs=result["pairs"]
        def choose(family):
            return min((family+"/"+k for k in CONFIG),key=lambda m:(-modes[m]["outcomes"].get("SUCCESS",0),
                  len(pairs[m+"|wave9"]["losses"]),modes[m]["changed"],list(CONFIG).index(m.split("/")[1])))
        primary=choose("connected");gate=primary.split("/")[1]
        others=[family+"/"+gate for family in ("disconnected","uniform")]
        separate=[choose("disconnected"),choose("uniform")]
        diagnostic=[f+"/both2" for f in ("connected","disconnected","uniform")]
        obj.update(primary=primary,matched=others,independent=separate,fixed_gate_control=diagnostic,
              modes=list(dict.fromkeys(["wave9",primary,*others,*separate,*diagnostic])),
              pick_sha=sha(HERE/"pick-summary.json"),pick_lock=sha(HERE/"pick-lock.json"))
        target=HERE/"freeze.json"
    if target.exists():assert read(target)==obj
    else:write(target,obj)
    print(stage,sha(target),obj["modes"],flush=True)
if __name__=="__main__":lock(sys.argv[1])
