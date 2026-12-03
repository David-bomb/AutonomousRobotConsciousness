"""Freeze a promoted ordinary-input policy and the exact development evidence used to select it."""
import argparse
import json
import os
from prepare_wave3 import HERE,ROOT,DIP,digest,encode,put
from selected_policy_entry import MODULES


def seal(family,plan_file="transfer-policy-plan.json"):
    plan=json.loads((HERE/plan_file).read_bytes())
    wave=plan["families"][family]["wave"]
    decision=HERE/f"wave{wave}-decision.json"
    result=json.loads(decision.read_bytes())
    if result["promoted"]!=family:raise ValueError("Family did not pass physical transfer")
    registration=HERE/f"wave{wave}-candidates.json";r=json.loads(registration.read_bytes())
    assert result["registration"]==digest(registration) and r["entry"]==digest(HERE/"selected_policy_entry.py")
    previous=DIP/"wave9/seal.json"
    assert digest(previous)==r["parent"]==plan["baseline"]
    spec=json.loads(previous.read_bytes())
    relative=lambda p:os.path.relpath(p,DIP/f"wave{wave}").replace(os.sep,"/")
    for n,h in spec["files"].items():assert digest((previous.parent/n).resolve())==h
    files={relative((previous.parent/n).resolve()):h for n,h in spec["files"].items()}
    files[relative(previous)]=r["parent"]
    banks={relative((previous.parent/n).resolve()):h for n,h in spec["extra_train"].items()}
    folder=HERE/f"wave{wave}";folder.mkdir(exist_ok=True)
    put(folder/"selected_policy_entry.py",(HERE/"selected_policy_entry.py").read_bytes())
    put(folder/"selection.json",encode(dict(family=family,id=r["id"],parameters=r["parameters"],decision=digest(decision))))
    for n in ("selected_policy_entry.py","selection.json"):files[n]=digest(folder/n)
    more={"global_atlas.py","composed.py","rescue_model.py",MODULES[family]+".py"}
    extras={"decision-tree":("rotor_policy.py",),"automaton-tutor":("goal_model.py","directional.py","goal_data.dll"),
            "early-physical":("goal_model.py","directional.py","goal_data.dll","opening_model.py","opening.pt"),
            "recovery":("goal_model.py","directional.py","goal_data.dll"),
            "twin-student":("goal_model.py","directional.py","goal_data.dll","recovery_student.py"),
            "second-leg":("goal_model.py","directional.py","goal_data.dll","recovery_student.py"),
            "landmark-router":("goal_model.py","directional.py","goal_data.dll","opening_model.py","opening.pt"),
            "fuel-gradient":("goal_model.py","directional.py","goal_data.dll","opening_model.py","opening.pt","fuel_gate.py"),
            "walk-grammar":("goal_model.py","directional.py","goal_data.dll","opening_model.py","opening.pt","fuel_gate.py")}
    more.update(extras.get(family,()))
    for name,h in r["source"].items():
        src=HERE/name
        assert digest(src)==h
        if src.parent==HERE/"survey":
            more.add(src.name)
    for name in more:files["../survey/"+name]=digest(HERE/"survey"/name)
    for bank in (family+"-hold",f"transfer-banks-{wave}"):
        for n,info in json.loads((HERE/bank/"manifest.json").read_bytes())["banks"].items():
            banks[f"../{bank}/"+n]=info["sha256"]
    put(folder/"seal.json",encode(dict(entry="selected_policy_entry",weights="selection.json",pythonpath=["."],
        files=files,extra_train=banks)))
    print(wave,family,digest(folder/"seal.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family",choices=MODULES);seal(p.parse_args().family)
