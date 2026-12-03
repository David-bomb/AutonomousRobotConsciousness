from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/"maze/environment.py").is_file()),
         Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
SOURCE=DIP/"results/E-0016/sequence/spatial/large.jsonl"
FUEL=DIP/"results/RL90-2steps/transfer/first-choice"
RANGES={"fit":(4500,7700),"pick":(10500,10600),"hold-1":(11000,11100),"hold-2":(11500,11600)}
SEED=4931701


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def put(path,data):
    raw=json.dumps(data,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()+b"\n"
    if path.exists():
        assert path.read_bytes()==raw,path
    else:
        tmp=path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.rename(path)


def rows(split):
    with SOURCE.open("rb") as stream:
        return [json.loads(s) for s in islice(stream,*RANGES[split])]


def register():
    records={}
    seen=set()
    for split in RANGES:
        maps=rows(split)
        geom={r["geometry"] for r in maps}
        assert not geom&seen and len(geom)==len(maps)
        seen|=geom
        records[split]=dict(interval=RANGES[split],geometry_sha256=sha256("\n".join(sorted(geom)).encode()).hexdigest(),
                            maps=[{k:r[k] for k in ("name","tier","geometry","fuel","health")} for r in maps])
    assert sha(FUEL/"seal.json")=="e9fa83cd4cb8099c4ec5bcfe15f69818f9b9ef8bd4a806599a73727c6bfec337"
    put(HERE/"registration.json",dict(seed=SEED,source=SOURCE.relative_to(DIP).as_posix(),source_sha256=sha(SOURCE),
        fuel_strict_seal=sha(FUEL/"seal.json"),splits=records,fit_design="Two real early trajectories per training map; mixing oracle exploration, observation-only navigation and periodic frozen fuel-strict starts.",
        selection="rank complete physical pick successes, then fewer fuel-strict wins lost, then fewer changed moves; retain all trials.",
        hold="Two 100-map original banks fixed at registration. Open movement outcomes after freezing weights and score module."))
    print({k:(len(v["maps"]),v["geometry_sha256"]) for k,v in records.items()})


if __name__=="__main__":
    register()
