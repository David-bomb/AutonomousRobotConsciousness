"""Bind prior inventories by wall fingerprints; generate three fresh split manifests."""
from collections import Counter
from hashlib import sha256
from itertools import islice
from pathlib import Path
import importlib
import json
import os
import re
import sys
HERE=Path(__file__).resolve().parent
DIP=next((p for p in HERE.parents if (p/"maze/environment.py").is_file()),Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
LAB=next((p for p in HERE.parents if (p/"orchestrator/workflow.py").is_file()),Path(os.environ.get("RESEARCH_LAB","C:/Users/David/pers_projects/Codex_research_lab")))
RUN=DIP/"results/RL90-2steps";OLD=LAB/"projects/diplom-rl90"
LARGE=DIP/"results/E-0016/sequence/spatial/large.jsonl"
sys.path.insert(0,str(DIP))
GEN=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
FOLDS={"archived":(0,600),"fit":(600,3000),"validation":(3000,3240)}
SEEDS={"pick":891131703,"hold-1":891131701,"hold-2":891131702}
KEY=re.compile(rb'"geometry"\s*:\s*"([0-9a-f]{64})"')
def sha(f):return sha256(f.read_bytes()).hexdigest()
def put(p,value):
    data=json.dumps(value,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n"
    if p.is_file():assert p.read_bytes()==data,p
    else:
        tmp=p.with_suffix(".tmp");tmp.write_bytes(data);tmp.rename(p)
def rows(split):
    if split in FOLDS:
        with LARGE.open("rb") as f:return list(map(json.loads,islice(f,*FOLDS[split])))
    return [json.loads(s) for s in (HERE/(split+"-maps.jsonl")).read_bytes().splitlines()]
def main():
    proj=LAB/"projects";oldfile=proj/"diplom-rl90-resource/excluded-before-budget.txt";twins=OLD/"survey/twin-geometries-2400.txt"
    sets={str(p.relative_to(LAB)).replace("\\","/"):set(p.read_text().splitlines()) for p in (oldfile,twins)}
    assert len(sets[next(iter(sets))])==18800
    extras=set(OLD.glob("*-hold/block-*.jsonl"))|set(OLD.glob("transfer-banks-*/block-*.jsonl"))
    for project,task in (("resource","budget-returns"),("witness","specific-stations"),("late","terminal-options")):
        extras.update(p for p in (proj/("diplom-rl90-"+project)/task).glob("*.jsonl") if any(k in p.name for k in ("maps","hold-","pick","calib")))
    for p in sorted(extras):
        with p.open("rb") as f:
            keys={m[1].decode() for line in f for m in [KEY.search(line)] if m}
        if keys:sets[str(p.relative_to(LAB)).replace("\\","/")]=keys
    union=set.union(*sets.values());logs={};history=set()
    for split,seed in SEEDS.items():
        f=HERE/(split+"-maps.jsonl")
        if f.is_file():rr=rows(split)
        else:
            GEN.SEED=seed;rr=[]
            for i,r in enumerate(GEN.generate(union|history)):
                r["name"]=f"contact-{seed}-"+r["name"];rr.append(r)
            tmp=f.with_suffix(".tmp");tmp.write_bytes(b"".join(json.dumps(r,separators=(",",":")).encode()+b"\n" for r in rr));tmp.rename(f)
        ids={r["geometry"] for r in rr};assert len(ids)==len(rr)==100 and not ids&(union|history)
        assert Counter(r["tier"] for r in rr)=={f"H{i}":25 for i in range(1,5)}
        assert all(GEN.geometry(r["grid"])==r["geometry"] for r in rr)
        history|=ids;logs[split]=dict(seed=seed,unique=len(ids),sha256=sha(f),sorted_geometry_sha256=sha256("\n".join(sorted(ids)).encode()).hexdigest())
    registered={"original_ranges":FOLDS,"large_sha256":sha(LARGE),"generator_sha256":sha(Path(GEN.__file__)),
        "wave9_seal_sha256":sha(RUN/"wave9/seal.json"),"sources":{k:{"n":len(s),"id_sha256":sha256("\n".join(sorted(s)).encode()).hexdigest()} for k,s in sets.items()},
        "excluded_union":len(union),"folds":logs,"overlap":0}
    put(HERE/"bank-registration.json",registered);print(len(union),len(sets),logs,flush=True)
if __name__=="__main__":main()
