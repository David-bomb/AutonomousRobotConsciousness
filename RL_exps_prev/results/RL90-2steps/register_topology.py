"""Seal the unchanged jointPlan worker after its prospectively specified central transfer check."""
import json

from prepare_wave3 import DIP, HERE, digest, encode, put


def main():
    plan=json.loads((HERE/"topology-transfer-plan.json").read_bytes())
    report=json.loads((HERE/"topology-central/decision.json").read_bytes())
    if not report["promoted"]:
        print("Central qualification failed.")
        return
    folder=HERE/"wave8"
    folder.mkdir(exist_ok=True)
    parent=HERE/"wave4/seal.json"
    assert digest(parent)==plan["base_seal"]
    base=json.loads(parent.read_bytes())
    files={k:v for k,v in base["files"].items() if k.startswith("../")}
    files["../wave4/rl90_wave4.py"]=base["files"]["rl90_wave4.py"]
    files["../wave4/seal.json"]=digest(parent)
    primary=DIP/"transfer/topology/primary"
    assert digest(primary/"seal.json")==plan["lab_seal"]
    package=json.loads((primary/"seal.json").read_bytes())
    for filename,expected in package["files"].items():
        assert digest(primary/filename)==expected
        files["../transfer/topology/primary/"+filename]=expected
    files["../transfer/topology/primary/seal.json"]=plan["lab_seal"]
    put(folder/"topology_entry.py",(HERE/"topology_entry.py").read_bytes())
    files["topology_entry.py"]=digest(folder/"topology_entry.py")
    put(folder/"selection.json",encode(report))
    files["selection.json"]=digest(folder/"selection.json")
    extra=dict(base["extra_train"])
    for name,spec in json.loads((HERE/"development-new/manifest.json").read_bytes())["banks"].items():
        extra["../development-new/"+name]=spec["sha256"]
    manifest=dict(entry="topology_entry",weights="../transfer/topology/primary/weights.json",
                  pythonpath=["."],files=files,extra_train=extra)
    put(folder/"seal.json",encode(manifest))
    print("Frozen control registration",digest(folder/"seal.json"))


if __name__=="__main__":main()
