"""Verify T02 geometry using coordinates and verify every native log against its stayed-frozen route."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

from prepare_t02 import HERE, OLD, PRIVATE, REG_SHA, read, save, sha


def rows(path):
    with path.open("rb") as file:
        yield from map(json.loads,file)


def admit():
    assert sha(HERE/"registration.json")==REG_SHA
    reg=read(HERE/"registration.json")
    gate=read(HERE/"geometry-audit.json")
    assert not (PRIVATE/"witness-started.json").exists()
    assert all(sha(HERE/k)==h for k,h in gate["source_sha256"].items())
    assert sha(OLD/"verify_t01.py")==reg["reference_files_sha256"]["results/E-0020/train-t01/verify_t01.py"]
    sys.path.insert(0,str(OLD))
    from verify_t01 import canonical
    ordered=[f"e20-t02-train-{family}-{i+1:04}" for family,n in reg["families"].items() for i in range(n)]
    random.Random("20361206/train/order").shuffle(ordered)
    candidate=PRIVATE/"candidate.jsonl"
    keys=set()
    families=Counter()
    services=Counter()
    fuels=Counter()
    healths=Counter()
    for expected,row in zip(ordered,rows(candidate),strict=True):
        assert row["name"]==expected and row["family"]==expected.split("-")[-2]
        assert set(row)=={"name","family","grid","fuel","health"}
        grid=row["grid"]
        counts=Counter("".join(grid))
        assert len(set(map(len,grid)))==1 and counts["A"]==counts["B"]==1 and set(counts)<=set("#.ABFR")
        key=canonical(grid)
        assert key not in keys
        keys.add(key)
        families[row["family"]]+=1
        services[counts["F"],counts["R"]]+=1
        fuels[row["fuel"]]+=1
        healths[row["health"]]+=1
    assert keys==set((HERE/"train-fingerprints.txt").read_text("ascii").splitlines()) and len(keys)==reg["maps"]
    assert services=={(f,r):120 for f in range(10) for r in range(10)} and families==reg["families"]
    assert min(fuels)>=1 and min(healths)>=1 and max(fuels)<=100 and max(healths)<=100
    index={p.stem:set(p.read_text("ascii").splitlines()) for p in (PRIVATE/"index").glob("*.txt")}
    assert set(index)==set(reg["banks"]) and len(set.union(*index.values()))==190707
    overlaps={k:len(keys & values) for k,values in index.items()}
    assert not any(overlaps.values()) and gate["overlaps"]==overlaps and gate["controls"]["equivalent_variants"]==384
    assert not (PRIVATE/"witness-started.json").exists()
    save(HERE/"admission-check.json",dict(maps=len(keys),independent_matches=len(keys),overlaps=overlaps,
         fuel_range=[min(fuels),max(fuels)],health_range=[min(healths),max(healths)],maps_per_station_pair=120,
         train_sha256=sha(candidate),gate_sha256=sha(HERE/"geometry-audit.json"),verification_sha256=sha(Path(__file__))))


def release():
    manifest=read(HERE/"manifest.json")
    assert manifest["registration_sha256"]==REG_SHA==sha(HERE/"registration.json")
    assert all(sha(HERE/k)==h for k,h in manifest["artifacts_sha256"].items())
    admission=read(HERE/"admission-check.json")
    assert admission["verification_sha256"]==sha(Path(__file__))
    assert admission["train_sha256"]==manifest["sha256"] and not any(admission["overlaps"].values())
    n=steps=0
    families=Counter()
    for m,c,w in zip(rows(HERE/"train.jsonl"),rows(PRIVATE/"routes.jsonl"),rows(PRIVATE/"witnesses.jsonl"),strict=True):
        assert m["name"]==c["name"]==w["name"] and w["status"]=="SUCCESS" and w["steps"]==len(c["path"])-1>0
        route=c["path"]
        ax,ay=route[0]
        bx,by=route[-1]
        assert m["grid"][ay][ax]=="A" and m["grid"][by][bx]=="B"
        n+=1
        steps+=w["steps"]
        families[m["family"]]+=1
    retries=Counter(r["reason"] for r in rows(PRIVATE/"rejections.jsonl"))
    assert retries==read(HERE/"geometry-audit.json")["retries"] and families==manifest["families"]
    assert steps==manifest["witness_steps"] and n==manifest["maps"]==manifest["witness_success"]==12000
    record=dict(verified_maps=n,matching_native_witnesses=n,physical_commands=steps,train_sha256=manifest["sha256"],
                manifest_sha256=sha(HERE/"manifest.json"),admission_check_sha256=sha(HERE/"admission-check.json"),
                native_witness_log_sha256=sha(PRIVATE/"witnesses.jsonl"),families=dict(families),retries=dict(retries))
    save(HERE/"release-check.json",record)
    save(HERE/"admitted-train.json",dict(id="E-0020/T02",purpose="train only for separately designated actors",rows=n,
         path="results/E-0020/train-t02/train.jsonl",sha256=manifest["sha256"],manifest_sha256=record["manifest_sha256"],
         release_check_sha256=sha(HERE/"release-check.json"),runtime="BlindView only; geometry fingerprints, names, routes, seeds and private logs excluded"))
    print(json.dumps(record))


if __name__=="__main__":
    {"admit":admit,"release":release}[sys.argv[1]]()
