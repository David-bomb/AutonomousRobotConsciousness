"""Register independent generated training blocks before any physical outcome is inspected."""
from pathlib import Path
from hashlib import sha256
import importlib.util
import itertools
import json
import os
import sys

ROOT=Path(os.environ.get("DIPLOM_ROOT", "C:/Users/David/University/Diplom"))
HERE=Path(__file__).resolve().parent
SUITE=ROOT/"results/RL90-2steps"
DATA=ROOT/"results/E-0016"
GEN=ROOT/"results/ARC-dot/source/ARC-stress-100/make_hard_maps.py"
RANGES={"fit":("sequence/spatial/large.jsonl",5100,5600),
        "cal":("sequence/spatial/large.jsonl",6000,6100)}
SEEDS={"first":491128701,"second":491128702}
def save(p,o):
    p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
def jsonrows(p):
    with p.open("rb") as f:
        yield from map(json.loads,f)
def bank(name):
    if name in RANGES:
        f,a,b=RANGES[name]
        return list(itertools.islice(jsonrows(DATA/f),a,b))
    return list(jsonrows(HERE/(name+"-train.jsonl")))
def main():
    reg={"parent_seal":"a9c29a3bdb3400cc32ac7267cbd421f6cb83b9dcf58ad8265f20d28a8f6053ca",
         "fit_and_cal":RANGES,"new_training_seeds":SEEDS,
         "selection":"Fit on fit. Choose one legal controller on cal by most wins minus losses then fewer lost cases. Freeze even if adverse to give held paired counterexample. Evaluate both training hundreds once after freeze. Improvement requires nonnegative effect on both and positive on at least one.",
         "method":"Full map, true start, true lengths and stocks are allowed for training and privileged ablations only. Deployment receives the current ordinary view and one previous pair."}
    assert sha256((SUITE/"wave9/seal.json").read_bytes()).hexdigest()==reg["parent_seal"]
    save(HERE/"registration.json",reg)
    spec=importlib.util.spec_from_file_location("origin_mapgen",GEN)
    g=importlib.util.module_from_spec(spec);sys.modules[spec.name]=g;spec.loader.exec_module(g)
    seen={r["geometry"] for name in ("data/train.jsonl","sequence/train.jsonl","sequence/spatial/large.jsonl") for r in jsonrows(DATA/name)}
    sizes={"previous_training_geometries":len(seen)}
    for name,seed in SEEDS.items():
        g.SEED=seed
        rows=list(g.generate())
        keys={r["geometry"] for r in rows}
        assert len(rows)==len(keys)==100 and not seen.intersection(keys)
        assert all(g.geometry(r["grid"])==r["geometry"] for r in rows)
        for r in rows:r["name"]="inverse-train-"+str(seed)+"-"+r["name"]
        seen.update(keys);p=HERE/(name+"-train.jsonl")
        p.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows),encoding="utf8",newline="\n")
        sizes[name]=dict(hash=sha256(p.read_bytes()).hexdigest(),count=100,prior_overlap=0)
        print(name,sizes[name],flush=True)
    save(HERE/"bank-audit.json",sizes)
if __name__=="__main__":main()
