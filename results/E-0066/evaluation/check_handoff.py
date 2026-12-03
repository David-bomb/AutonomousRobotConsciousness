"""Verify the author's handoff against the independent pins and primary registered materials."""
import json
from hashlib import sha256
from pathlib import Path

HERE=Path(__file__).resolve().parent
BR=HERE.parent
ROOT=BR.parents[1]

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def main():
    source=BR/"handoff.json"
    archived=HERE/"S05"/"received-manifest.json"
    with archived.open("xb") as file:
        file.write(source.read_bytes())
    hand=read(archived)
    pins=read(HERE/"S05-pins.json")
    assert hand["experiment"]==BR.name and hand["selection"]==pins["selection"]["winner"]
    for field in ("weights","reference","policy"):
        pin=pins["module" if field=="policy" else field]
        assert Path(hand[field]).resolve()==(BR/pin).resolve()
    verified={}
    assert hand["dev_sha256"]==read(HERE/"S05/inputs.json")["dev_sha256"]
    for rel,h in hand["materials"].items():
        f=(ROOT/rel).resolve()
        assert f.is_relative_to(BR.resolve()) and sha(f)==h
        verified[rel]=h
    official=read(HERE/"S05/inputs.json")["physics"]
    runtime={**{r:h for r,h in pins["runtime"].items() if r.endswith(".py")},**{"maze/"+r+".py":h for r,h in official.items()}}
    for r,h in runtime.items():
        assert hand["runtime"][r]==h==sha(ROOT/r)
    trained=read(BR/"runs/S04q/result.json")
    for k,item in trained.items():
        assert item["weight"]==pins["selection"]["arms"]["G-"+k]["weight_sha256"]
        assert all(r["logit"]<=1e-5 and r["probability"]<=1e-5 and not (r["singleton"] and r["disagree"]) for r in item["checks"])
    result=dict(handoff_sha256=sha(archived),materials_verified=len(verified),runtime_in_scope_verified=runtime,
                official_source_files_in_handoff=len(hand["runtime"]),
                trained_equivariance_sha256=sha(BR/"runs/S04q/result.json"),trained_frames={k:len(v["checks"]) for k,v in trained.items()})
    with (HERE/"S05/handoff-audit.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
        file.write("\n")
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v,dict)}))

if __name__=="__main__":
    main()
