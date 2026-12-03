"""Register train, model selection, and two fresh transfer banks using geometry fingerprints."""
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
LAB=next((p for p in HERE.parents if (p/"orchestrator/workflow.py").is_file()),Path(os.getenv("RESEARCH_LAB","C:/Users/David/pers_projects/Codex_research_lab")))
DIP=next((p for p in HERE.parents if (p/"maze/grid.py").is_file()),Path(os.getenv("DIPLOM_ROOT","C:/Users/David/University/Diplom")))
RUN=DIP/"results/RL90-2steps";CONTACT=RUN/"contact/contact-values";OLD=LAB/"projects/diplom-rl90"
LARGE=DIP/"results/E-0016/sequence/spatial/large.jsonl"
sys.path[:0]=[str(CONTACT),str(DIP)]
from contact_banks import put,sha
GEN=importlib.import_module("results.ARC-dot.source.ARC-stress-100.make_hard_maps")
SEEDS={"pick":891136803,"hold-1":891136801,"hold-2":891136802}
RANGES={"archive-fit":(0,500),"archive-val":(500,600),"fresh-fit":(3240,3740),"fresh-val":(3740,3840)}
EXTRA={"extended-fit":(3840,4840)}
KEY=re.compile(rb'"geometry"\s*:\s*"([a-f0-9]{64})"')
def rows(split):
    if split in RANGES or split in EXTRA:
        with LARGE.open("rb") as f:return list(map(json.loads,islice(f,*(RANGES|EXTRA)[split])))
    return [json.loads(l) for l in (HERE/(split+"-maps.jsonl")).read_bytes().splitlines()]
def main():
    inventory=json.loads((CONTACT/"exclusion-audit.json").read_bytes())
    files={LAB/name for name in inventory["additional_files"]}
    files.update(OLD.glob("*-hold/block-*.jsonl"));files.update(OLD.glob("development-*/block-*.jsonl"))
    files.update(OLD.glob("transfer-banks-*/block-*.jsonl"));files.update(CONTACT.glob("*-maps.jsonl"))
    files.add(LARGE)
    origins={};history=set();previous_union=set()
    for f in sorted(files):
        with f.open("rb") as stream:ids={m[1].decode() for l in stream for m in [KEY.search(l)] if m}
        previous_union|=ids;origins[str(f)]=[len(ids),sha256("\n".join(sorted(ids)).encode()).hexdigest()]
    for f in (LAB/"projects/diplom-rl90-resource/excluded-before-budget.txt",OLD/"survey/twin-geometries-2400.txt"):
        ids=set(f.read_text().splitlines());previous_union|=ids;origins[str(f)]=[len(ids),sha(f)]
    train={};used=set()
    for s in RANGES:
        rr=rows(s);ids={r["geometry"] for r in rr};assert len(ids)==len(rr) and not used&ids;used|=ids
        train[s]=[len(ids),sha256("\n".join(sorted(ids)).encode()).hexdigest()]
    held={}
    for s,seed in SEEDS.items():
        f=HERE/(s+"-maps.jsonl")
        if not f.exists():
            GEN.SEED=seed;rr=[]
            for r in GEN.generate(previous_union|history|used):
                r["name"]="seq-"+str(seed)+"-"+r["name"];rr.append(r)
            f.write_bytes(b"".join(json.dumps(r,separators=(",",":")).encode()+b"\n" for r in rr))
        rr=rows(s);ids={r["geometry"] for r in rr}
        assert len(rr)==len(ids)==100 and not ids&(history|previous_union|used)
        assert Counter(r["tier"] for r in rr)=={f"H{i}":25 for i in range(1,5)}
        assert all(GEN.geometry(r["grid"])==r["geometry"] for r in rr)
        held[s]=dict(seed=seed,n=100,sha256=sha(f),geometry_sha256=sha256("\n".join(sorted(ids)).encode()).hexdigest());history|=ids
    put(HERE/"bank-registration.json",dict(ranges=RANGES,training=train,held=held,old_inventory=origins,exclusion_union=len(previous_union),overlap=0,
        generator_sha256=sha(Path(GEN.__file__)),ancestor=sha(CONTACT/"seal.json"),large=sha(LARGE)))
    print("registered",len(previous_union),held,flush=True)
def extension():
    used={r["geometry"] for s in (*RANGES,*SEEDS) for r in rows(s)}
    ids={r["geometry"] for r in rows("extended-fit")};assert len(ids)==1000 and not ids&used
    put(HERE/"training-extension.json",dict(base_registration=sha(HERE/"bank-registration.json"),ranges=EXTRA,unique=len(ids),
        geometry_sha256=sha256("\n".join(sorted(ids)).encode()).hexdigest(),overlaps=0,
        design="Before fitting either horizon or any selection drives, enlarge both training sets by the same 1,000 physically rolled geometries."))
if __name__=="__main__":
    if sys.argv[1:]==["extension"]:extension()
    else:main()
