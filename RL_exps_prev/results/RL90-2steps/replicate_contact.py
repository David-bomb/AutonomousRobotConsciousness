"""Repeat the selected frozen contact controller on four new banks and the original dev."""
import argparse
import json
import os
import sys

from compare_probe import trial
from prepare_wave3 import DIP,HERE,digest,encode,put
from transfer_selected import decide

PLAN=HERE/"contact-transfer-plan.json"
SPEC=json.loads(PLAN.read_bytes())
SRC=DIP/"contact/contact-values"
LOCAL=HERE.parent/"diplom-rl90-contact/contact-values"
if not LOCAL.is_dir():LOCAL=SRC
REG=HERE/"wave53-candidates.json"
BANKS="transfer-banks-53"
RUNS="transfer-runs-53"


def check():
    assert digest(SRC/"seal.json")==SPEC["seal"] and digest(SRC/"frozen.pt")==SPEC["weights"]
    assert digest(LOCAL/"freeze.json")==SPEC["freeze"] and digest(DIP/"wave9/seal.json")==SPEC["parent"]
    manifest=json.loads((SRC/"seal.json").read_bytes())
    for n,h in manifest["files"].items():assert digest((SRC/n).resolve())==h,n
    return manifest


def register():
    check()
    scores=[]
    for block in (1,2):
        src=LOCAL/f"hold-{block}-physical.json"
        r=json.loads(src.read_bytes())
        assert r["n"]==100
        scores.append([r["arms"][k]["outcomes"]["SUCCESS"] for k in ("wave9","contact")])
    assert scores==[[83,84],[84,88]]
    from generate_development import main
    main(53)
    put(REG,encode(dict(family="contact",prior=scores,plan=digest(PLAN),parent=SPEC["parent"],
        seal=SPEC["seal"],weights=SPEC["weights"],routine=digest(HERE/"replicate_contact.py"),
        trial=digest(HERE/"compare_probe.py"),banks=digest(HERE/BANKS/"manifest.json"))))


class Actors:
    def __init__(self):
        sys.path.insert(0,str(SRC))
        import contact_policy
        self.policy=contact_policy
        self.contact=contact_policy.load((SRC/"frozen.pt").read_bytes())

    def scores(self,v,pair,mode):
        if mode=="first":return self.policy.reference(v,pair)
        # Each physical branch receives exactly the two gauges from its own previous move.
        self.contact.pair=pair
        return self.contact.scores(v)


def seal(manifest):
    decision=HERE/"wave53-decision.json"
    if json.loads(decision.read_bytes())["promoted"]!="contact":return
    folder=HERE/"wave53"
    folder.mkdir(exist_ok=True)
    def rebase(n):return os.path.relpath((SRC/n).resolve(),DIP/"wave53").replace(os.sep,"/")
    files={rebase(n):h for n,h in manifest["files"].items()}
    banks={rebase(n):h for n,h in manifest["extra_train"].items()}
    for n,row in json.loads((HERE/BANKS/"manifest.json").read_bytes())["banks"].items():
        banks["../"+BANKS+"/"+n]=row["sha256"]
    for name in ("pick-maps.jsonl","hold-1-maps.jsonl","hold-2-maps.jsonl"):
        put(folder/name,(LOCAL/name).read_bytes())
        banks[name]=digest(folder/name)
    put(folder/"selection.json",encode(dict(decision=digest(decision),original_seal=SPEC["seal"])))
    files["selection.json"]=digest(folder/"selection.json")
    put(folder/"seal.json",encode(dict(entry=manifest["entry"],weights=rebase(manifest["weights"]),
        pythonpath=[rebase(n) for n in manifest["pythonpath"]],files=files,extra_train=banks)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase")
    args=p.parse_args()
    if args.phase=="register":register()
    else:
        manifest=check()
        reg=json.loads(REG.read_bytes())
        assert reg["routine"]==digest(HERE/"replicate_contact.py") and reg["plan"]==digest(PLAN)
        assert reg["trial"]==digest(HERE/"compare_probe.py") and reg["banks"]==digest(HERE/BANKS/"manifest.json")
        if args.phase=="decide":
            decide(53,"contact")
            seal(manifest)
        else:
            actor=Actors()
            for block in args.phase.split(","):trial(block,actor,("first","contact"),BANKS,RUNS,REG.name)
