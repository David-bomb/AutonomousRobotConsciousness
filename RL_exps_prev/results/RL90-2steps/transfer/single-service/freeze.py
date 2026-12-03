"""Seal a single chosen policy before reading the common development bank."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from datetime import datetime,timezone
from shared import HERE,SUITE,rows

def digest(p):return sha256(p.read_bytes()).hexdigest()

def main(a):
    seal=HERE/"freeze.json"
    if seal.exists():raise FileExistsError(seal)
    source,_,threshold=a.candidate.partition("@");model=json.loads((HERE/source).read_bytes())
    if threshold:model["threshold"]=float(threshold)
    (HERE/"weights.json").write_text(json.dumps(model,indent=2,ensure_ascii=False),encoding="utf8")
    code=["weights.json","single_service_policy.py","trained.py","service_runtime.py","options.py","routes.cpp","routes.dll",
          "sign.py","sign_more.py","latent.py","route_sign.cpp","route_sign.dll","feasible.py","feasible.cpp","feasible.dll",
          "contact.py","service_goal.py","renewal.py","service_choice.py","proof_policy.py"]
    if model["type"]=="composed" and any("goal" in s["expert"] for s in model["rules"]):code.append("goal1.json")
    external=["wave4/seal.json","fuelreturn/weights.json","survey/spatial-hard.pt","survey/spatial.pt",
              "survey/paths.bin","survey/paths.dll","survey/path-head.pt","survey/joint_paths.dll",
              "fuelreturn/gate.pt","fuelreturn/gate.dll","departure/train-phase-weights.json","survey/goal.pt","survey/goal_data.dll"]
    files={f:digest(HERE/f) for f in code};deps={f:digest(SUITE/f) for f in external}
    groups={k:{r["geometry"] for r in rows(k)[0]} for k in ("fit","pick","large","seq","seq2")}
    intersect={f"{k}/{l}":len(v&w) for k,v in groups.items() for l,w in groups.items() if k<l}
    assert not any(intersect.values()),intersect
    result=dict(time_utc=datetime.now(timezone.utc).isoformat(),candidate=a.candidate,reason=a.reason,
                code=files,external=deps,selection_files={n:digest(HERE/n) for n in a.inputs},
                preregistration=digest(HERE/"registration.json"),transfer_rule=digest(HERE/"selection_rule.json"),
                bank_sizes={k:len(v) for k,v in groups.items()},
                geometry_overlaps=intersect)
    seal.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    print("seal",digest(seal),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("candidate");p.add_argument("--reason",required=True);p.add_argument("--inputs",nargs="+",required=True)
    main(p.parse_args())
