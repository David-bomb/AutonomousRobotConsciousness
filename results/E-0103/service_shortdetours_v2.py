"""Второй допуск. Учитывается возврат через первую станцию при выезде из тупика."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from service_shortdetours import (SOURCES, BANDS, SIZES, LEVELS, SEED, ROOT, BASE, TYPES,
    maps, verify, reference, control, generate, freeze, digest, read, OUT as PRIOR)

OUT=ROOT/"short-detours-v2"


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
                # check_row has established the ordered list of distinct sites and recorded native services.
                # A single spur with two stations passes the first twice on the way out and back.
                repeated = int(k=="both-return" and row["topology"]=="spur")
                assert 1<=rec["excess"]<=4 and len(rec["services"])==len(row["required"])+repeated
                if repeated:
                    x,y,z = rec["services"]
                    assert y-x==z-y and rec["reversed_edges"]>=1
        print("verified",split,k,len(data[k]),flush=True)
    assert result.keys()==certificates.keys()
    return result,counts


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    if (ROOT/"verified-target.json").exists():return
    assert read(PRIOR/"design.json")["code"]==digest(ROOT/"service_shortdetours.py")
    known,sources=reference()
    assert sources==read(PRIOR/"design.json")["parents"]
    ref=len(known)
    freeze(OUT/"design.json",dict(code=digest(Path(__file__)),first=digest(PRIOR/"design.json"),seed=SEED,parents=sources,levels=LEVELS,
        code_files={name:digest(ROOT/name) for name in ("service_skills_maps.py","service_skills_verify.py","service_shortdetours.py")},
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
