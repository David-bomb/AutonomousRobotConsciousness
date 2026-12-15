from pathlib import Path
import sys
from pair_common import HERE,LAB,DIP,RUN,SURVEY,ANCESTOR,EXTERNAL,read,write,sha
from paired import MODES,THRESHOLD
CORE=("pair_common.py","paired.py","physical.py","causal.py","plan.md","seal.py","proposal-audit.json","banks.json")
CAP=("capacity_causal.py","capacity_worlds.py","capacity_worlds.dll","first_refuel.py","global_atlas.py","composed.py","policy.py","survey.dll","paths.bin")
def parents():
    prior=read(ANCESTOR/"freeze.json");files=[*(ANCESTOR/k for k in prior["files"]),ANCESTOR/"freeze.json",ANCESTOR/"complete.zip",
        *(SURVEY/k for k in CAP),RUN/"wave9/first_combined.py",RUN/"wave9/seal.json",RUN/"wave9/selection.json",
        RUN/"transfer/first-choice/frozen.pt",RUN/"transfer/first-choice/first_policy.py",RUN/"inpainting/conditioned-layouts/conditioned.dll",
        RUN/"inpainting/conditioned-layouts/worlds.py",DIP/"maze/environment.py"]
    return {p.relative_to(DIP).as_posix():sha(p) for p in dict.fromkeys(files)}
def verify():
    doc=read(HERE/"freeze.json")
    assert doc["primary"]=="policy" and doc["threshold"]==THRESHOLD and doc["minimum"]==1 and doc["methods"]==list(MODES)
    assert all(sha(HERE/k)==h for k,h in doc["files"].items()) and all(sha(DIP/k)==h for k,h in doc["parent_files"].items())
    return doc
def main():
    assert not any((HERE/x).exists() for x in ("trips-hold-1","trips-hold-2","causal-trips"))
    audit=read(HERE/"proposal-audit.json");a=audit["counts"]
    assert a["all"]==a["both_match"]==a["gate_domain_match"]==912 and a["applicable"]==129
    assert [(audit["methods"][m]["accepted"],audit["methods"][m]["rescues"],audit["methods"][m]["losses"]) for m in MODES[1:]]==[(84,13,13),(48,12,6),(42,12,3)]
    for k in CAP:assert sha(SURVEY/k)==sha(LAB/"projects/diplom-rl90/survey"/k)
    obj=dict(primary="policy",methods=list(MODES),threshold=THRESHOLD,minimum=1,coefficients=[.5,.3,.2],strict=True,
         files={k:sha(HERE/k) for k in CORE},parent_files=parents(),training=sha(EXTERNAL),published_source=sha(SURVEY/"capacity_causal.py"),
         original_sampling=sha(LAB/"projects/diplom-rl90/capacity_causal_data.py"),calibration="fixed before all three banks, no fit or selection",banks=read(HERE/"banks.json")["banks"])
    p=HERE/"freeze.json"
    if p.exists():assert read(p)==obj
    else:write(p,obj)
    verify();print("cold freeze",sha(p),flush=True)
if __name__=="__main__":main()
