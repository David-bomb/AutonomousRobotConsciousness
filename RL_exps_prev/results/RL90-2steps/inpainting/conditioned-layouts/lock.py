from common import HERE,RUN,SURVEY,read,write,sha
from controller import CONFIG
from worlds import MODES
import sys

CORE=("common.py","conditioning.py","worlds.py","conditioned.cpp","conditioned.dll","layout-weights.bin","density.bin","family.npz")
BASE=("wave9/seal.json","wave9/first_combined.py","wave9/selection.json","transfer/first-choice/first_policy.py",
      "transfer/first-choice/frozen.pt","geodesics/geodesic-fuel/common.py","origin/arrival-arbitration/sources.py",
      "survey/paths.bin","survey/paths.cpp","survey/joint_paths.cpp","survey/posterior.cpp","survey/origin_witness.cpp",
      "survey/conditioned_trees.cpp","survey/mixed_worlds.cpp","survey/station_capacity.h")

def put(name,obj):
    p=HERE/name
    if p.exists():assert read(p)==obj
    else:write(p,obj)
    print(name,sha(p),obj.get("primary",obj.get("budget")),flush=True)

def main(stage):
    if stage=="layout":
        put("layout-seal.json",dict(budget=128,seed=6717781,files={k:sha(HERE/k) for k in CORE},parents={k:sha(RUN/k) for k in BASE},
             training=sha(HERE/"training.json"),collection=sha(HERE/"train-manifest.json"),surplus=sha(HERE/"density.json"),
             pilot=sha(HERE/"stratified-pilot.json"),small_oracle=sha(HERE/"fastest-audit.json")))
        return
    generator=read(HERE/"layout-seal.json");assert all(sha(HERE/k)==v for k,v in generator["files"].items())
    files={**generator["files"],**{k:sha(HERE/k) for k in ("readout.py","controller.py","physical.py","return-head.json","banks.json","layout-seal.json","plan.md","decision-plan.md","terminal-plan.md")}}
    shared=dict(budget=generator["budget"],files=files,parents=generator["parents"],program="paired completed episodes, native phase/start, true resources")
    if stage=="fit":
        put("fit-freeze.json",dict(**shared,selection="Best joint score on pick, then fewest formerly successful episodes lost, then fewest changed action strings, then declared CONFIG order.",
             comparison="Freeze same gate on two controls; also always run all families on early-time and early-returns.",
             options=list(CONFIG),calibration=sha(HERE/"terminal-manifest.json")))
        put("pick-lock.json",dict(**shared,modes=["wave9"]+[family+"/"+m for family in MODES for m in CONFIG]))
    elif stage=="freeze":
        z=read(HERE/"pick-summary.json");modes=z["modes"];pairs=z["pairs"]
        def best(family):
            return min((family+"/"+k for k in CONFIG),key=lambda m:(-modes[m]["outcomes"].get("SUCCESS",0),len(pairs[m+"|wave9"]["losses"]),
                     modes[m]["changed"],list(CONFIG).index(m.split("/")[1])))
        primary=best("joint");gate=primary.split("/")[1];others=[family+"/"+gate for family in MODES[1:]]
        diag=[family+"/"+k for family in MODES for k in ("early-time","early-returns")];own=[best(family) for family in MODES[1:]]
        put("freeze.json",dict(**shared,primary=primary,matched=others,specific=own,diagnostic=diag,
             modes=list(dict.fromkeys(["wave9",primary,*others,*own,*diag])),pick=sha(HERE/"pick-summary.json"),
             fit=sha(HERE/"fit-freeze.json"),pick_lock=sha(HERE/"pick-lock.json")))
    else:raise ValueError(stage)
if __name__=="__main__":main(sys.argv[1])
