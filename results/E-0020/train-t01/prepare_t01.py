"""Подготовить T01 в две фазы с отдельной проверкой байтов перед первой поездкой."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import sys


HERE = Path(__file__).resolve().parent
E20 = HERE.parent
DIPLOM = E20.parents[1]
SPLIT = E20 / "split"
T00 = E20 / "train-extra"
PRIVATE = HERE / "custodian"
REG_SHA = "82f732bcc1eb8cd92ae10c775c986d902396e4164d3f40cc55458c961e59b813"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def checked_json(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Изменилась SHA-256 {path}")
    return json.loads(path.read_bytes())


def inputs():
    reg = checked_json(HERE/"registration.json",REG_SHA)
    if f"`{REG_SHA}`" not in (DIPLOM/"docs/experiments/E-0020-blind-validation.md").read_text(encoding="utf-8-sig"):
        raise ValueError("Регистрация в карточке")
    t00 = checked_json(T00/"manifest.json",reg["t00_manifest_sha256"])
    validation = checked_json(SPLIT/"manifest.json",reg["v00_manifest_sha256"])
    for relative, expected in t00["sources_sha256"].items():
        if digest(DIPLOM/relative) != expected:
            raise ValueError("Источник "+relative)
    if digest(SPLIT/"prepare_v00.py") != t00["v00_replay_module_sha256"] or digest(T00/"prepare_t00.py") != t00["procedure_sha256"]:
        raise ValueError("Версия процедуры T00/V00")
    sys.path.insert(0,str(SPLIT))
    import prepare_v00 as v00
    parent = v00.load_module("t00",T00/"prepare_t00.py")
    auditor = v00.load_module("geometry",DIPLOM/"results/E-0018/audit/audit_splits.py")
    generator = v00.load_module("maps",DIPLOM / reg["generator"])
    return reg,t00,validation,v00,parent,auditor,generator


def references(t00,validation,v00,parent,auditor):
    proof = checked_json(SPLIT/validation["audit"],validation["audit_sha256"])
    banks = parent.load_references(v00,auditor,validation,proof)
    gate = checked_json(T00/"geometry-audit.json",t00["artifacts_sha256"]["geometry-audit.json"])
    refs = dict(gate["references"])
    for name in banks:
        if name in auditor.MAP_BANKS:
            loc = auditor.MAP_BANKS[name][0]
        elif name in auditor.HASH_BANKS:
            loc = auditor.HASH_BANKS[name][0]
        else:
            loc = {"catalog":"maze/datasets/test-manifest.json","e18_train":"results/E-0018/data/train.jsonl",
                   "e18_dev":"results/E-0018/data/dev.jsonl","e19_holdout":"results/E-0019/holdout/e19-holdout-v1.jsonl",
                   "e20_validation":"results/E-0020/split/validation-100.jsonl"}[name]
        refs[name]["locator"] = loc
    src = T00/t00["train"]
    if digest(src) != t00["sha256"] or digest(T00/"train-fingerprints.txt") != t00["artifacts_sha256"]["train-fingerprints.txt"]:
        raise ValueError("Байты T00")
    keys = {auditor.shape(grid) for _,_,grid in auditor.records(src.read_bytes(),src)}
    assert len(keys)==3000 and keys == set((T00/"train-fingerprints.txt").read_text("ascii").splitlines())
    refs["e20_t00"] = dict(records=3000,sha256=t00["sha256"],locator=src.relative_to(DIPLOM).as_posix())
    banks["e20_t00"] = keys
    archive_path = PRIVATE/"archive-registry.json"
    archive = json.loads(archive_path.read_bytes())
    compatibility = json.loads((PRIVATE/"archive-compatibility.json").read_bytes())
    assert compatibility["archive_registry_sha256"]==digest(archive_path) and compatibility["unclassified_geometry_fingerprints"]==0
    index = PRIVATE/"checked-archive-fingerprints.txt"
    assert digest(index)==compatibility["checked_archive_sha256"]
    banks["historical_archive"] = set(index.read_text("ascii").splitlines())
    assert len(banks["historical_archive"]) == compatibility["combined_fingerprints"]
    refs["historical_archive"] = dict(records=compatibility["combined_fingerprints"],sha256=digest(archive_path),
                                      indexed_sources=archive["sources"],additional_json_documents=len(compatibility["additional_json_documents"]),
                                      compatibility_sha256=digest(PRIVATE/"archive-compatibility.json"),
                                      locator=archive_path.relative_to(DIPLOM).as_posix())
    return banks,refs


def geometry():
    reg,t00,validation,v00,parent,auditor,generator = inputs()
    gate_path = HERE/"geometry-audit.json"
    assert not gate_path.exists() and not (HERE/"train.jsonl").exists()
    banks,refs = references(t00,validation,v00,parent,auditor)
    controls = v00.verify_shape(auditor.shape)
    previous = set.union(*banks.values())
    maps, witnesses, retries, seen = [], {}, [], {}
    for family_idx,family in enumerate(generator.FAMILIES):
        for i in range(reg["families"][family]):
            name = f"e20-t01-train-{family}-{i+1:03}"
            seed = int.from_bytes(sha256(f"{reg['seed']}/train/{family}/{i}".encode()).digest()[:8],"big")
            rng = random.Random(seed)
            nf = (i + 3*family_idx + i//10) % 10
            nr = (3*nf + family_idx + 3*(i//10)) % 10
            for attempt in range(1,1001):
                try:
                    case,route,_,_,_ = generator.build(family,nf,nr,rng,frozenset())
                except generator.Retry as exc:
                    retries.append(dict(name=name,attempt=attempt,reason=str(exc),seed=seed))
                    continue
                key = auditor.shape(case["grid"])
                if key in seen or key in previous:
                    retries.append(dict(name=name,attempt=attempt,reason="D4 collision",seed=seed,fingerprint=key,
                                        earlier_slot=seen.get(key),banks=sorted(bank for bank,keys in banks.items() if key in keys)))
                    continue
                seen[key] = name
                maps.append(dict(name=name,family=family,**case))
                witnesses[name] = dict(seed=seed,attempt=attempt,path=route)
                break
            else:
                raise ValueError("Исчерпан лимит попыток "+name)
        print("D-T01",family,len(maps),flush=True)
    random.Random(f"{reg['seed']}/train/order").shuffle(maps)
    staged = PRIVATE/"candidate.jsonl"
    routes = PRIVATE/"routes.jsonl"
    rejected = PRIVATE/"rejections.jsonl"
    v00.write(staged,v00.jsonl_bytes(maps))
    v00.write(routes,v00.jsonl_bytes(dict(name=m["name"],**witnesses[m["name"]]) for m in maps))
    v00.write(rejected,v00.jsonl_bytes(retries))
    saved = [json.loads(line) for line in staged.read_bytes().splitlines()]
    keys = {auditor.shape(row["grid"]) for row in saved}
    families = Counter(row["family"] for row in saved)
    pairs = Counter(("".join(row["grid"]).count("F"),"".join(row["grid"]).count("R")) for row in saved)
    assert len(saved)==len(witnesses)==len(keys)==8000 and set(witnesses)=={row["name"] for row in saved}
    assert keys==set(seen) and families==reg["families"] and pairs=={(f,r):80 for f in range(10) for r in range(10)}
    overlaps = {name:len(keys & comparison) for name,comparison in banks.items()}
    assert not any(overlaps.values())
    independent = auditor.audit(DIPLOM/"results/E-0018/data/train.jsonl",staged,DIPLOM)
    assert independent["clean"] and independent["sources"]["dev"]["unique_shapes"] == 8000
    v00.write(HERE/"train-fingerprints.txt",("\n".join(sorted(keys))+"\n").encode())
    v00.write(HERE/"bank-registry.json",v00.json_bytes(refs))
    gate = dict(run="E-0020/T01-geom",utc=datetime.now(timezone.utc).isoformat(),admitted=8000,seed=reg["seed"],
                families=dict(families),maps_per_station_pair=80,internal_duplicates=0,overlaps=overlaps,
                controls=controls,algorithm=independent["geometry"],prior_unique_fingerprints=len(previous),
                retries_by_reason=Counter(r["reason"] for r in retries),
                sha256={p.relative_to(HERE).as_posix():digest(p) for p in (staged,routes,rejected,HERE/"train-fingerprints.txt",
                        HERE/"registration.json",HERE/"bank-registry.json",PRIVATE/"archive-registry.json",
                        PRIVATE/"checked-archive-fingerprints.txt",PRIVATE/"archive-compatibility.json",
                        HERE/"archive_banks.py",HERE/"check_archive.py",Path(__file__))})
    v00.write(gate_path,v00.json_bytes(gate))
    print("T01-geom",digest(gate_path),"admitted",gate["admitted"],flush=True)


def witness(gate_sha):
    reg,t00,_,v00,_,_,_ = inputs()
    gate = checked_json(HERE/"geometry-audit.json",gate_sha)
    for rel,expected in gate["sha256"].items():
        assert digest(HERE/rel)==expected,rel
    assert gate["admitted"]==8000 and gate["internal_duplicates"]==0 and not any(gate["overlaps"].values())
    rows = [json.loads(line) for line in (PRIVATE/"candidate.jsonl").read_bytes().splitlines()]
    certs = {}
    for line in (PRIVATE/"routes.jsonl").read_bytes().splitlines():
        cert = json.loads(line)
        cert["path"] = list(map(tuple,cert["path"]))
        certs[cert.pop("name")] = cert
    assert len(rows)==len(certs)==8000 and {m["name"] for m in rows}==set(certs)
    started = PRIVATE/"witness-started.json"
    v00.write(started,v00.json_bytes(dict(gate_sha256=gate_sha,utc=datetime.now(timezone.utc).isoformat())))
    logs = PRIVATE/"witnesses.jsonl"
    count = steps = 0
    with logs.open("xb") as f:
        for row in rows:
            result, = v00.replay([row],{row["name"]:certs[row["name"]]})
            v00.check(result["status"]=="SUCCESS" and result["steps"]>0,"Ошибка свидетеля "+row["name"])
            f.write(v00.jsonl_bytes([dict(name=row["name"],status=result["status"],steps=result["steps"])]))
            count += 1
            steps += result["steps"]
    assert count==8000 and digest(PRIVATE/"candidate.jsonl")==gate["sha256"]["custodian/candidate.jsonl"]
    dest=HERE/"train.jsonl"
    assert not dest.exists()
    (PRIVATE/"candidate.jsonl").rename(dest)
    manifest = dict(run="E-0020/D-T01",split="train",seed=reg["seed"],maps=count,families=gate["families"],
                    train="train.jsonl",sha256=digest(dest),fingerprints_sha256=digest(HERE/"train-fingerprints.txt"),
                    registration_sha256=REG_SHA,geometry_audit_sha256=gate_sha,geometry_overlap=0,internal_duplicates=0,
                    rejected_collisions=gate["retries_by_reason"].get("D4 collision",0),witness_success=count,
                    witness_steps=steps,previous_bank_rollouts=0,policy_rollouts=0,python=sys.version,source_hashes=t00["sources_sha256"],
                    artifacts_sha256={p:digest(HERE/p) for p in ("train.jsonl","train-fingerprints.txt","geometry-audit.json",
                    "bank-registry.json","custodian/archive-registry.json","custodian/archive-compatibility.json",
                    "custodian/checked-archive-fingerprints.txt","custodian/routes.jsonl","custodian/rejections.jsonl",
                    "custodian/witnesses.jsonl","custodian/witness-started.json","prepare_t01.py","archive_banks.py",
                    "check_archive.py","registration.json")},
                    utc=datetime.now(timezone.utc).isoformat())
    v00.write(HERE/"manifest.json",v00.json_bytes(manifest))
    print("T01-witness",count,steps,manifest["sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["geom","witness"])
    parser.add_argument("--gate-sha256")
    args=parser.parse_args()
    if args.phase=="geom":
        geometry()
    elif args.gate_sha256:
        witness(args.gate_sha256)
    else:
        parser.error("Нужна SHA-256 завершённой T01-geom")
