"""Use the preassigned total and loss constraints for the fixed proof filter."""
import json
from prepare_wave3 import HERE,digest,encode,put


def main():
    source=HERE/"shield-results"
    spec=json.loads((source/"registration.json").read_bytes())
    for n,h in spec.items():assert digest(HERE/n)==h
    results={label:json.loads((source/(label+"-summary.json")).read_bytes()) for label in ("train","dev","1","2","3","4")}
    for label,r in results.items():
        logs=list(map(json.loads,(source/(label+".jsonl")).read_bytes().splitlines()))
        assert len({x["geometry"] for x in logs})==len(logs)==r["maps"]==(180 if label=="train" else 100)
        assert sum(x["prior"]=="SUCCESS" for x in logs)==r["baseline"]
        assert sum(x["outcome"]=="SUCCESS" for x in logs)==r["winner"]
    gain=sum(results[str(i)]["rescued"] for i in range(1,5))
    promoted=all(r["lost"]==0 for r in results.values()) and gain>=3 and results["dev"]["winner"]>=89
    decision=dict(results=results,promoted=promoted,registration=digest(source/"registration.json"))
    put(source/"decision.json",encode(decision))
    print(decision,flush=True)
    if not promoted:return
    folder=HERE/"wave10";folder.mkdir(exist_ok=True)
    put(folder/"shield_entry.py",(HERE/"shield_entry.py").read_bytes())
    put(folder/"selection.json",encode(dict(name="range-proof",decision=digest(source/"decision.json"))))
    parent=json.loads((HERE/"wave4/seal.json").read_bytes())
    files={k:v for k,v in parent["files"].items() if k.startswith("../")}
    for n in ("shield_entry.py","selection.json"):files[n]=digest(folder/n)
    for n in ("survey/range_shield.py","survey/range_proof.dll","wave4/seal.json"):files["../"+n]=digest(HERE/n)
    extra=dict(parent["extra_train"])
    for n,r in json.loads((HERE/"development-new/manifest.json").read_bytes())["banks"].items():
        extra["../development-new/"+n]=r["sha256"]
    put(folder/"seal.json",encode(dict(entry="shield_entry",weights="selection.json",pythonpath=["."],files=files,extra_train=extra)))
    print("Frozen",digest(folder/"seal.json"),flush=True)


if __name__=="__main__":main()
