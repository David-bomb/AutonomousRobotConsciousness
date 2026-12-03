"""Generate and screen T02, then execute its single registered native witness per admitted row."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"train-t01"
ROOT=HERE.parents[2]
PRIVATE=HERE/"custodian"
REG_SHA="08b6fdc3bd116301e0a8c0286c7bb599f4ed25964a49ecb14f78139644057c6f"


def sha(path):
    with path.open("rb") as file:
        from hashlib import file_digest
        return file_digest(file,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path,data):
    with path.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")


def inputs():
    assert sha(HERE/"registration.json")==REG_SHA
    reg=read(HERE/"registration.json")
    assert all(sha(ROOT/k)==h for k,h in reg["reference_files_sha256"].items())
    sys.path.insert(0,str(OLD))
    import prepare_t01 as old
    _,t00,validation,v00,parent,auditor,generator=old.inputs()
    return reg,old,t00,validation,v00,parent,auditor,generator


def geometry():
    reg,old,t00,validation,v00,parent,auditor,generator=inputs()
    PRIVATE.mkdir(exist_ok=True)
    assert not (PRIVATE/"candidate.jsonl").exists() and not (HERE/"geometry-audit.json").exists()
    banks,refs=old.references(t00,validation,v00,parent,auditor)
    t01=reg["banks"]["e20_t01"]
    assert sha(ROOT/t01["locator"])==t01["sha256"]
    assert sha(ROOT/t01["index"])==t01["fingerprints_sha256"]
    t01_keys=set((ROOT/t01["index"]).read_text("ascii").splitlines())
    assert len(t01_keys)==8000 and len(set.union(*banks.values()))==182707
    banks["e20_t01"]=t01_keys
    refs["e20_t01"]=t01
    assert refs==reg["banks"] and len(banks)==len(refs)==21
    previous=set.union(*banks.values())
    assert len(previous)==190707
    save(HERE/"bank-registry.json",refs)
    for k,index in banks.items():
        p=PRIVATE/"index"
        p.mkdir(exist_ok=True)
        v00.write(p/(k+".txt"),("\n".join(sorted(index))+"\n").encode())
    controls=v00.verify_shape(auditor.shape)
    cases=[]; routes={}; retries=[]; seen={}
    assert list(generator.FAMILIES)==list(reg["families"])
    for fi,family in enumerate(generator.FAMILIES):
        for i in range(reg["families"][family]):
            name=f"e20-t02-train-{family}-{i+1:04}"
            seed=int.from_bytes(sha256(f"{reg['seed']}/train/{family}/{i}".encode()).digest()[:8],"big")
            rng=random.Random(seed)
            nf=(i+3*fi+i//10)%10
            nr=(3*nf+fi+3*(i//10))%10
            for attempt in range(1,1001):
                try:
                    case,route,*_=generator.build(family,nf,nr,rng,frozenset())
                except generator.Retry as exc:
                    retries.append(dict(name=name,attempt=attempt,reason=str(exc),seed=seed))
                    continue
                key=auditor.shape(case["grid"])
                if key in previous or key in seen:
                    retries.append(dict(name=name,attempt=attempt,reason="D4 collision",seed=seed,
                                   fingerprint=key,earlier_slot=seen.get(key),banks=sorted(k for k,index in banks.items() if key in index)))
                    continue
                assert 1<=case["fuel"]<=100 and 1<=case["health"]<=100
                seen[key]=name
                cases.append(dict(name=name,family=family,**case))
                routes[name]=dict(name=name,seed=seed,attempt=attempt,path=route)
                break
            else:
                raise ValueError(f"No candidate for slot {name}")
        print(family,len(cases),flush=True)
    random.Random(f"{reg['seed']}/train/order").shuffle(cases)
    staged=PRIVATE/"candidate.jsonl"
    v00.write(staged,v00.jsonl_bytes(cases))
    v00.write(PRIVATE/"routes.jsonl",v00.jsonl_bytes(routes[m["name"]] for m in cases))
    v00.write(PRIVATE/"rejections.jsonl",v00.jsonl_bytes(retries))
    saved=[json.loads(line) for line in staged.read_bytes().splitlines()]
    keys={auditor.shape(row["grid"]) for row in saved}
    pairs=Counter(("".join(row["grid"]).count("F"),"".join(row["grid"]).count("R")) for row in saved)
    assert pairs=={(f,r):120 for f in range(10) for r in range(10)}
    assert Counter(row["family"] for row in saved)==reg["families"] and keys==set(seen)
    assert len(saved)==len(routes)==len(keys)==reg["maps"]
    overlaps={k:len(keys & values) for k,values in banks.items()}
    assert not any(overlaps.values())
    v00.write(HERE/"train-fingerprints.txt",("\n".join(sorted(keys))+"\n").encode())
    frozen=[staged,PRIVATE/"routes.jsonl",PRIVATE/"rejections.jsonl",HERE/"registration.json",HERE/"bank-registry.json",
            HERE/"train-fingerprints.txt",Path(__file__),*sorted((PRIVATE/"index").glob("*.txt"))]
    gate=dict(run="T02-geom",utc=datetime.now(timezone.utc).isoformat(),admitted=len(saved),families=reg["families"],
              seed=reg["seed"],station_pairs=len(pairs),maps_per_pair=120,internal_duplicates=0,overlaps=overlaps,
              previous_unique=len(previous),controls=controls,retries=Counter(q["reason"] for q in retries),
              source_sha256={p.relative_to(HERE).as_posix():sha(p) for p in frozen})
    save(HERE/"geometry-audit.json",gate)
    print("gate",sha(HERE/"geometry-audit.json"),flush=True)


def witness(admission_sha):
    reg,_,t00,_,v00,*_=inputs()
    assert sha(HERE/"admission-check.json")==admission_sha
    admission=read(HERE/"admission-check.json")
    gate=read(HERE/"geometry-audit.json")
    assert admission["gate_sha256"]==sha(HERE/"geometry-audit.json") and admission["maps"]==12000
    assert all(sha(HERE/k)==h for k,h in gate["source_sha256"].items())
    assert not any(admission["overlaps"].values()) and admission["independent_matches"]==12000
    src=PRIVATE/"candidate.jsonl"
    assert sha(src)==admission["train_sha256"]
    save(PRIVATE/"witness-started.json",dict(admission_sha256=admission_sha,gate_sha256=admission["gate_sha256"],utc=datetime.now(timezone.utc).isoformat()))
    statuses=Counter(); steps=0
    with src.open("rb") as maps,(PRIVATE/"routes.jsonl").open("rb") as certs,(PRIVATE/"witnesses.jsonl").open("xb") as log:
        for m,c in zip(maps,certs,strict=True):
            row,cert=json.loads(m),json.loads(c)
            name=row["name"]
            assert name.startswith("e20-t02-train-") and name==cert["name"]
            cert["path"]=list(map(tuple,cert["path"]))
            out,=v00.replay([row],{name:cert})
            assert out["status"]=="SUCCESS" and out["steps"]==len(cert["path"])-1>0
            statuses[out["status"]]+=1
            steps+=out["steps"]
            log.write(v00.jsonl_bytes([dict(name=name,status=out["status"],steps=out["steps"])]))
    assert statuses=={"SUCCESS":reg["maps"]} and sha(src)==admission["train_sha256"]
    dest=HERE/"train.jsonl"
    assert not dest.exists()
    src.rename(dest)
    files=[dest,HERE/"train-fingerprints.txt",HERE/"bank-registry.json",HERE/"geometry-audit.json",HERE/"admission-check.json",
           HERE/"registration.json",PRIVATE/"routes.jsonl",PRIVATE/"rejections.jsonl",PRIVATE/"witnesses.jsonl",
           PRIVATE/"witness-started.json",Path(__file__),HERE/"verify_t02.py"]
    manifest=dict(run="D-T02",seed=reg["seed"],split="train",train=dest.name,sha256=sha(dest),maps=reg["maps"],families=reg["families"],
                  fingerprints_sha256=sha(HERE/"train-fingerprints.txt"),registration_sha256=REG_SHA,
                  geometry_audit_sha256=admission["gate_sha256"],admission_sha256=admission_sha,
                  geometry_overlap=0,internal_duplicates=0,rejected_collisions=gate["retries"].get("D4 collision",0),
                  witness_success=statuses["SUCCESS"],witness_steps=steps,previous_bank_rollouts=0,policy_rollouts=0,
                  python=sys.version,source_hashes=t00["sources_sha256"],reference_pins=reg["reference_files_sha256"],
                  artifacts_sha256={p.relative_to(HERE).as_posix():sha(p) for p in files},utc=datetime.now(timezone.utc).isoformat())
    save(HERE/"manifest.json",manifest)
    print("T02-witness",statuses,steps,flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["geom"]:
        geometry()
    elif len(sys.argv)==3 and sys.argv[1]=="witness":
        witness(sys.argv[2])
    else:
        raise SystemExit("Pass geom or witness <admission SHA>")
