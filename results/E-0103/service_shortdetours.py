"""Дополнительные карты с небольшим обязательным объездом. Сравнение со старшими уровнями service-skills-v1."""
from collections import Counter
import random
from pathlib import Path
from unittest.mock import patch

import service_skills_maps as maps
import service_skills_verify as verify
from service_skills_maps import OUT as BASE, ROOT, TYPES, freeze, digest, read, identity, shape

OUT = ROOT/"short-detours-v1"
SEED = 1031214
SOURCES = maps.SOURCES + ("E-0103/service-skills-v1/train.json","E-0103/service-skills-v1/validation.json")
BANDS = (*maps.BANDS[:2],(1,4),(1,4))
SIZES = dict(validation=10,train=50)
LEVELS = (3,4)


def reference():
    old = read(BASE/"checks.json")
    assert old["generator"]==digest(ROOT/"service_skills_maps.py")
    assert old["verifier"]==digest(ROOT/"service_skills_verify.py")
    assert all(value==digest(BASE/name) for name,value in old["files"].items())
    assert old["unique_geometries"]==old["optimal_lengths_verified"]==1200
    assert all("test" not in p.lower() and "e-0020" not in p.lower() for p in SOURCES)
    with patch.object(maps,"SOURCES",SOURCES):
        known,sources=maps.reserved()
    assert len(known)>=1200 and set(sources)==set(SOURCES)
    return known,sources


def control(split):
    return {k:[v for v in group if v["band"] in LEVELS] for k,group in read(BASE/(split+".json")).items()}


def generate(split,known):
    new = {kind:[] for kind in TYPES}
    witnesses = {}
    rejected = Counter()
    unique = set()
    for kind,old in control(split).items():
        assert len(old)==2*SIZES[split]
        for meta in old:
            level,i=meta["band"],meta["index"]
            rng=random.Random(f"{SEED}/small/{split}/{kind}/{level}/{i}")
            for j in range(2500):
                p=maps.proposal(rng,kind,level-1,i,meta["heading"],bool(meta["side"]),meta["first_site"])
                if p is None:
                    rejected["no_layout"]+=1
                    continue
                geometry=shape(p["grid"])
                if geometry in known or geometry in unique:
                    rejected["duplicate"]+=1
                    continue
                break
            else:
                raise RuntimeError((split,kind,level,i))
            key=identity(p)
            unique.add(geometry)
            witnesses[key]=p.pop("witness")
            assert meta["required"]==p["required"] and meta["topology"]==p["topology"]
            row=dict(name=f"svc2-{split}-{kind}-{level}-{i+1:02d}",task_id=key,geometry=geometry,
                family=meta["family"],stage=6,group=meta["group"],band=level,index=i,**p)
            new[kind].append(row)
        print("generated",split,kind,len(new[kind]),flush=True)
    return new,witnesses,dict(rejected)


def check(split,data,certificates,known,seen):
    controls=control(split)
    result={}
    counts={}
    assert set(data)==set(TYPES)
    for k in TYPES:
        counts[k]=Counter()
        for row,other in zip(data[k],controls[k],strict=True):
            for name in ("family","stage","group","band","index","required","heading","side","first_site","topology"):
                assert row[name]==other[name]
            assert row["name"].startswith(f"svc2-{split}-{k}-") and row["task_id"] not in result
            assert not set(row)&{"witness","commands","actions","teacher","action"}
            assert row["geometry"] not in known
            known.add(row["geometry"])
            low,high = (15,36) if row["band"]==3 else (25,57)
            assert low<=row["shortest"]<=high
            key=row["task_id"]
            rec=verify.check_row(row,k,certificates[key],seen)
            result[key]=rec
            counts[k][str(rec["excess"])]+=1
            if k=="skip":
                assert rec["excess"]==0 and not rec["services"]
            else:
                assert 1<=rec["excess"]<=4 and len(rec["services"])==len(row["required"])
        print("verified",split,k,len(data[k]),flush=True)
    assert result.keys()==certificates.keys()
    return result,counts


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    if (ROOT/"verified-target.json").exists():return
    known,sources=reference()
    ref=len(known)
    freeze(OUT/"design.json",dict(code=digest(Path(__file__)),seed=SEED,parents=sources,levels=LEVELS,
        code_files={name:digest(ROOT/name) for name in ("service_skills_maps.py","service_skills_verify.py")},
        reference=digest(BASE/"checks.json"),sizes=SIZES,excess=BANDS[2:],baseline_excess=maps.BANDS[2:],
        plan="Separate validation first. Match each high-level original map by type, direction, side, "
        "service order, spur subtype and size band. Fresh geometry only. Compare small detours in both length "
        "bands to prior large ones with the same per-cell sampling procedure. Never supply certificates to policy. "
        "Original banks and all external evaluations stay unchanged."))
    seen={}
    ids=set()
    report={}
    with patch.object(maps,"BANDS",BANDS),patch.object(verify,"BANDS",BANDS):
        for split,n in SIZES.items():
            if (ROOT/"verified-target.json").exists():return
            if split=="train":
                assert (OUT/"validation.json").exists() and (OUT/"validation-checks.json").exists()
            bank,witness,problems=generate(split,known)
            proofs,counts=check(split,bank,witness,known,seen)
            assert not ids.intersection(proofs)
            ids.update(proofs)
            assert len(proofs)==len(TYPES)*2*n
            freeze(OUT/(split+".json"),bank)
            freeze(OUT/(split+"-witnesses.json"),witness)
            freeze(OUT/(split+"-certificates.json"),proofs)
            files={split+ext:digest(OUT/(split+ext)) for ext in (".json","-witnesses.json","-certificates.json")}
            freeze(OUT/(split+"-checks.json"),dict(design=digest(OUT/"design.json"),files=files,rejected=problems,
                count=len(proofs),by_excess=counts,control=digest(BASE/(split+".json"))))
            report[split]=digest(OUT/(split+"-checks.json"))
    assert len(known)-ref==len(ids)==600
    freeze(OUT/"checks.json",dict(design=digest(OUT/"design.json"),splits=report,unique_tasks=len(ids),
        optimal_lengths_verified=len(ids),independent_geometries=len(known)-ref,excluded=ref,
        observed_inputs=len(seen),witness_conflicts=0,training=False))
    print(read(OUT/"checks.json"))


if __name__=="__main__":
    main()
