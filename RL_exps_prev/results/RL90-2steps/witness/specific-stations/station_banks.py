from hashlib import sha256
from importlib import import_module
from itertools import islice
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/"maze/environment.py").is_file()),
         Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
sys.path.insert(0,str(DIP))
RUN=DIP/"results/RL90-2steps"
E=DIP/"results/E-0016"
SOURCE=E/"sequence/spatial/large.jsonl"
RANGES={"fit":(0,7000),"validation":(7000,7400)}
SEEDS={"pick":691128703,"hold-1":691128701,"hold-2":691128702}
GEN=import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")


def sha(path):return sha256(path.read_bytes()).hexdigest()


def put(path,obj):
    value=json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n"
    if path.is_file():assert path.read_bytes()==value,path
    else:
        tmp=path.with_suffix(".tmp");tmp.write_bytes(value);tmp.rename(path)


def readrows(path,lo=0,hi=None):
    with path.open("rb") as f:return [json.loads(r) for r in islice(f,lo,hi)]


def rows(split):
    if split in RANGES:return readrows(SOURCE,*RANGES[split])
    return readrows(HERE/(split+"-maps.jsonl"))


def generate(split,excluded):
    file=HERE/(split+"-maps.jsonl");truthfile=HERE/(split+"-generator-truth.json")
    if file.is_file():
        assert truthfile.is_file()
        return readrows(file)
    GEN.SEED=SEEDS[split];truth=[];saved=[]
    def capture(frame,event,ret):
        if event=="return" and frame.f_code is GEN.draft.__code__ and isinstance(ret,dict):
            local=frame.f_locals
            saved.append((local["a"],local["b"],local["first"],local["second"],local["first_kind"]))
    # Only the generator call is instrumented. Latent identities never enter the map or robot.
    previous=sys.getprofile();sys.setprofile(capture);result=[]
    try:
        for r in GEN.generate(excluded):
            a,b,first,second,kind=saved[-1];saved.clear()
            assert r["grid"][a[1]][a[0]]=="A" and r["grid"][b[1]][b[0]]=="B"
            assert r["grid"][first[1]][first[0]]==kind
            r["name"]=f"witness-{SEEDS[split]}-"+r["name"]
            result.append(r);truth.append(dict(id=r["name"],first=first,second=second,first_type=kind))
    finally:sys.setprofile(previous)
    assert len(result)==100
    put(truthfile,truth)
    tmp=file.with_suffix(".tmp");tmp.write_bytes(b"".join(json.dumps(r,separators=(",",":")).encode()+b"\n" for r in result));tmp.rename(file)
    return result


def main():
    large=readrows(SOURCE)
    support={str(p.relative_to(DIP)).replace("\\","/"):{r["geometry"] for r in readrows(p)}
             for p in (E/"data/train.jsonl",E/"sequence/train.jsonl")}
    support["spatial/large"]={r["geometry"] for r in large}
    cautious=E/"prev-two/conservative"
    support["cautious ancestor batches"]={r["geometry"] for s in range(9176420,9176428) for r in json.loads((cautious/f"{s}.json").read_bytes())}
    for name in ("phase","reserve"):
        support["departure "+name]={r["geometry"] for r in readrows(RUN/f"departure/train-{name}.jsonl")}
    used=set.union(*support.values());splits={}
    for k in RANGES:
        rr=large[slice(*RANGES[k])]
        splits[k]=dict(n=len(rr),interval=RANGES[k],geometries=sha256("\n".join(sorted(r["geometry"] for r in rr)).encode()).hexdigest())
    for k in SEEDS:
        rr=generate(k,used)
        keys={r["geometry"] for r in rr}
        assert len(keys)==100 and not keys&used and set(Counter(r["tier"] for r in rr).values())=={25}
        assert all(GEN.geometry(r["grid"])==r["geometry"] for r in rr)
        used|=keys
        splits[k]=dict(n=100,seed=SEEDS[k],maps_sha256=sha(HERE/(k+"-maps.jsonl")),
            truth_sha256=sha(HERE/(k+"-generator-truth.json")),
            geometries=sha256("\n".join(sorted(keys)).encode()).hexdigest(),
            inherited_geometry_matches={s:len(ids&keys) for s,ids in support.items()})
        print("registered",k,splits[k]["geometries"],flush=True)
    put(HERE/"bank-registration.json",dict(source_sha256=sha(SOURCE),generator_sha256=sha(Path(GEN.__file__)),
        prior_seal=sha(RUN/"wave9/seal.json"),splits=splits,
        policy="Full map, latent generator pair and margins limited to train labels or frozen diagnostics. Held outcomes remain closed until freeze."))


if __name__=="__main__":main()
