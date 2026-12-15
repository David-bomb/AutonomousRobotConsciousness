"""Preserve each completed selection, including failed physical trials and supervised evidence."""
import argparse
import json
from zipfile import ZipFile, ZIP_DEFLATED
from prepare_wave3 import HERE,SURVEY

LABELS={"rotor-return":("rotor-return-data",2400),"passage":("passage-training",6000),
        "initial-scenario":("initial-scenario-data",1600),"resource-sensitivity":("resource-sensitivity-data",600),
        "fuel-gradient":("fuel-walk-data",2400),"walk-grammar":("walk-grammar-data",2400),
        "budget-risk":("budget-risk-data",2400),"exit-distribution":("exit-distribution-data",60),
        "mixed-budget":("mixed-budget-data",1600),"early-probe":("early-probe-labels",2400),"density-worlds":("density-pairs",1600)}


def archive(name,paths):
    paths=sorted(set(paths))
    dest=HERE/(name+".zip")
    if not dest.exists():
        tmp=dest.with_suffix(".building")
        with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=4) as stream:
            for p in paths:stream.write(p,p.relative_to(HERE).as_posix())
        tmp.replace(dest)
    with ZipFile(dest) as stream:
        assert len(stream.namelist())==len(paths)
        for p in paths:assert stream.read(p.relative_to(HERE).as_posix())==p.read_bytes()
    print(dest.name,len(paths),dest.stat().st_size,flush=True)


def confirmed_credit(folder):
    from combined_credit_confirmation import registration, rows, preflight, log_path, read, check_pair, digest_bytes, require
    spec, reg = registration(folder)
    bank_rows = rows(spec)
    require(not preflight(folder,spec,reg,bank_rows), "Combined-credit confirmation is incomplete")
    decision = read(folder/"decision.json")
    require(decision.get("registration")==reg and decision.get("selection")==spec["selection"],
            "Decision belongs to a different combined-credit registration")
    trips = {}
    hashes = {}
    for row,bank in bank_rows:
        p=log_path(folder,row)
        trips[row["name"]]=check_pair(read(p),spec,reg,row,bank)
        hashes[row["name"]]=digest_bytes(p.read_bytes())
    require(decision.get("pairs")==hashes, "Decision references different combined-credit pairs")
    return trips


def pack(family):
    folder=HERE/"terminal-confirmation"/family
    sel=json.loads((folder/"selection.json").read_bytes())
    collected=[folder/"selection.json"]
    for split,num,configs in (("fit",80,13),("pick",100,len(sel["selection"]))):
        place=SURVEY/"action-search"/family/split
        paths=list(place.glob("*.json"))
        assert sum(not p.name.startswith("scores-") for p in paths)==num*configs,(family,split)
        collected.extend(paths)
    if sel["winner"] is not None:
        assert (folder/"decision.json").is_file()
        if family=="combined-credit":
            confirmed_credit(folder)
            verified=folder/"verified-v2"
            hold=[folder/"decision.json",verified/"registration.json",*sorted((verified/"pairs").glob("*.json"))]
            if (verified/"verified-replay.json").is_file():
                hold.append(verified/"verified-replay.json")
                originals=json.loads((verified/"registration.json").read_bytes())["legacy_inputs"]
                hold.extend(folder/f"{name}.{arm}.json" for name,arms in originals.items() for arm in arms)
        else:
            hold=[p for p in folder.glob("*.json") if p.name!="independent-replay.json"]
            assert len(hold)==402
        collected.extend(hold)
    archive(family+"-selection-trips",collected)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    from confirm_terminal import MODULES
    p.add_argument("family",choices=MODULES)
    p.add_argument("--labels",action="store_true")
    args=p.parse_args()
    if args.labels:
        folder,n=LABELS[args.family];files=list((SURVEY/folder).glob("*.npz"))
        assert len(files)==n
        archive(args.family+"-training-labels",files)
    else:pack(args.family)
