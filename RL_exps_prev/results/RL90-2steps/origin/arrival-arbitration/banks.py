import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
DIP=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
RUN=DIP/"results/RL90-2steps"
sys.path.insert(0,str(DIP))
RANGES={"fit":(8100,9100),"pick":(9500,9600)}
SEEDS={"hold-1":63124387,"hold-2":63124619}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path,data):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf8")
    tmp.replace(path)

def rows(stage):
    if stage in SEEDS:
        return list(map(json.loads,(HERE/(stage+".jsonl")).read_bytes().splitlines()))
    lo,hi=RANGES[stage]
    from itertools import islice
    with (DIP/"results/E-0016/sequence/spatial/large.jsonl").open("rb") as f:
        return [json.loads(line) for line in islice(f,lo,hi)]

def register():
    generator=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
    excluded=set()
    inputs={}
    for name in ("data/train","sequence/train","sequence/spatial/large"):
        path=DIP/"results/E-0016"/(name+".jsonl")
        with path.open("rb") as stream:
            excluded.update(json.loads(x)["geometry"] for x in stream)
        inputs[name]=sha(path)
    banks={}; used=set()
    for stage in (*RANGES,*SEEDS):
        if stage in SEEDS:
            generator.SEED=SEEDS[stage]
            values=list(generator.generate(excluded))
            for r in values:
                r["name"]=f"arrival-arbitration-{SEEDS[stage]}-"+r["name"]
            target=HERE/(stage+".jsonl")
            target.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in values),encoding="utf8")
            assert len(values)==100 and not {r["geometry"] for r in values}&excluded
        else:
            values=rows(stage)
        geom={r["geometry"] for r in values}
        assert len(geom)==len(values) and not geom&used
        used.update(geom);excluded.update(geom)
        banks[stage]={"ids":[[r["name"],r["geometry"]] for r in values],"sha256":hashlib.sha256("\n".join(sorted(geom)).encode()).hexdigest()}
        print(stage,len(values),flush=True)
    write(HERE/"banks.json",dict(stages=banks,input_hashes=inputs,seeds=SEEDS,ranges=RANGES,
          source_generator=sha(Path(generator.__file__)),geometry_exclusion=len(excluded)))

if __name__=="__main__":
    register()
