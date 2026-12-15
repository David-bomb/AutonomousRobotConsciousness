"""Audit actual registered geometry hashes without opening held trajectories or controls."""
import json
import sys
from hashlib import sha256
from itertools import islice
from banks import HERE,DIP,FUEL,RANGES,put,sha
sys.path.insert(0,str(FUEL))
from lineage import add_more


def batch(path,start=0,end=None):
    with path.open("rb") as f:return [json.loads(s) for s in islice(f,start,end)]


def names(rows):
    return {x["geometry"] for x in rows}


def audit():
    reg=json.loads((HERE/"registration.json").read_bytes())
    current={k:names(v["maps"]) for k,v in reg["splits"].items()}
    source=DIP/"results/E-0016"
    data=batch(source/"data/train.jsonl")
    sequence=batch(source/"sequence/train.jsonl")
    byname={r["name"]:r["geometry"] for r in sequence}
    head=json.loads((FUEL/"path-head-training-names.json").read_bytes())
    upper=names(batch(source/"sequence/spatial/large.jsonl",0,8400))
    assert len(upper)==8400
    assert len(head)==716
    banks={"survey/path-head":{byname[n] for n in head},"survey/spatial fit and validation":upper,
        "survey/path dictionary":names(data[200:800]),"fuelreturn fit":names(data[200:400]),
        "fuelreturn selection":names(data[500:600]),"recovery800, pilot200 and wall prior":names(data)}
    for kind in ("phase","reserve"):
        banks["departure "+kind]=names(batch(DIP/("results/RL90-2steps/departure/train-"+kind+".jsonl")))
    add_more(banks,source,byname,data)
    banks["fuel-strict held transfer (assessed only)"]=names(json.loads((FUEL/"hold-bank.json").read_bytes())["maps"])
    seen=set()
    for split,ids in current.items():
        assert not ids&seen;seen|=ids
        assert sha256("\n".join(sorted(ids)).encode()).hexdigest()==reg["splits"][split]["geometry_sha256"]
    tab={}
    for k,geoms in banks.items():
        tab[k]=dict(size=len(geoms),sha256=sha256("\n".join(sorted(geoms)).encode()).hexdigest(),
                    intersect={split:len(v&geoms) for split,v in current.items()})
        for split in ("pick","hold-1","hold-2"):assert not current[split]&geoms,(k,split)
    put(HERE/"ancestry.json",dict(reference_seal=sha(FUEL/"seal.json"),parent_evidence=sha(FUEL/"ancestry-evidence.json"),
           parent_lineage=sha(FUEL/"lineage.py"),parent_names=sha(FUEL/"path-head-training-names.json"),
           new_registration=sha(HERE/"registration.json"),distinct=len(seen),sources=tab,
           limits="Recorded geometric identities, including recovered names of 716 parent maps. Unrecorded exploratory runs cannot be audited. The 3200 new fit geometries were intentionally drawn from the spatial predictor's former fitting bank. The physical selection and both held banks have zero matches with all listed sources; central controls were never opened."))
    extra=HERE/"calibration-register.json"
    if extra.is_file():
        ids=names(json.loads(extra.read_bytes())["maps"])
        assert len(ids)==700 and not ids&seen
        put(HERE/"calibration-ancestry.json",dict(geometry_sha256=sha256("\n".join(sorted(ids)).encode()).hexdigest(),
            register_sha256=sha(extra),size=len(ids),known_ancestors={k:len(v&ids) for k,v in banks.items()},
            own_split_intersections={k:len(v&ids) for k,v in current.items()},distinct_total=len(ids|seen)))
        delay=HERE/"delay-register.json"
        if delay.is_file():
            d=names(json.loads(delay.read_bytes())["maps"])
            assert len(d)==100 and not d&(ids|seen)
            matches={k:len(v&d) for k,v in banks.items()}
            assert not any(matches.values())
            put(HERE/"delay-ancestry.json",dict(register_sha256=sha(delay),inherited_intersections=matches,
                own_previous_maps=len(ids|seen),own_intersection=0,distinct_total=len(d|ids|seen)))
    print("ancestry verified",len(tab),len(seen))


if __name__=="__main__":
    audit()
