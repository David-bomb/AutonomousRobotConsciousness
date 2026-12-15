"""Package a winner only after its prospectively specified validation rule passes."""
import argparse
import json
from prepare_wave3 import HERE,encode,put,digest


def main(wave):
    prior=json.loads((HERE/"wave4/seal.json").read_bytes())
    decision=json.loads((HERE/f"wave{wave}-decision.json").read_bytes());winner=decision["promoted"]
    if winner is None:
        print("No promoted policy");return
    if wave==5:
        reg=json.loads((HERE/"wave5-candidates.json").read_bytes())
        name,idx="composed",winner;theta=reg["competitors"][str(idx)]["parameters"]
    else:
        reg=json.loads((HERE/f"wave{wave}-candidates.json").read_bytes())
        name,idx=winner;theta=reg["parameters"][name]
    folder=HERE/f"wave{wave}";folder.mkdir(exist_ok=True)
    put(folder/"final_entry.py",(HERE/"final_entry.py").read_bytes())
    put(folder/"selection.json",encode(dict(family=name,id=idx,parameters=theta,decision=digest(HERE/f"wave{wave}-decision.json"))))
    files={k:v for k,v in prior["files"].items() if k.startswith("../")}
    for key in ("final_entry.py","selection.json"):files[key]=digest(folder/key)
    files["../wave4/seal.json"]=digest(HERE/"wave4/seal.json")
    additions={"composed.py","rescue_model.py","path-pilot.pt"}
    chosen=theta[0] if name=="composed" else name
    if chosen=="risk":additions.update(["risk_model.py","fork-risk.pt"])
    if chosen=="rescued":additions.update(["rescue.pt","spatial-hard.pt","order_model.py","order.dll","order.pt",
        "mission.py","fusion.py","spatial_policy.py","terrain_model.py","neighborhood.dll","terrain.bin"])
    if chosen in ("identity","opening","switch") or chosen=="paired" or str(chosen).startswith(("vector","branches")):
        additions.update(["goal_model.py","directional.py","goal_data.dll"])
    if chosen in ("identity","switch"):additions.update(["identity_model.py","identity.pt","identity_policy.py"])
    if chosen=="opening":additions.update(["opening_model.py","opening.pt"])
    if chosen in ("switch","paired") or str(chosen).startswith(("vector","branches")):
        additions.add("vector_policy.py")
    if chosen=="paired":additions.update(["counterfactual_actor.py","paired-actor.pt","branch-actor.pt"])
    if chosen=="switch":additions.update(["physical_switch.py","physical-switch.pt","vector-actor.pt","branch-actor.pt"])
    if str(chosen).startswith("vector"):additions.add("vector-actor.pt")
    if str(chosen).startswith("branches"):additions.add("branch-actor.pt")
    if chosen=="grammar":additions.update(["grammar_policy.py","grammar.dll","grammar.bin","fit_spatial.py"])
    if chosen in ("advantage","field"):additions.update(["goal_model.py","directional.py","goal_data.dll"])
    if chosen=="advantage":additions.update(["advantage_update.py","advantage.pt","clone-wave4.pt","vector_policy.py"])
    if chosen=="field":additions.update(["field_policy.py","route-fields.pt"])
    for key in sorted(additions):files["../survey/"+key]=digest(HERE/"survey"/key)
    extra=dict(prior["extra_train"])
    if wave in (6,7):
        bank="development-new" if wave==6 else "development-seven"
        for n,r in json.loads((HERE/bank/"manifest.json").read_bytes())["banks"].items():
            extra[f"../{bank}/"+n]=r["sha256"]
    put(folder/"seal.json",encode(dict(entry="final_entry",weights="selection.json",pythonpath=["."],
                                    files=files,extra_train=extra)))
    print("Frozen",wave,name,idx,digest(folder/"seal.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("wave",type=int,choices=[5,6,7]);main(p.parse_args().wave)
