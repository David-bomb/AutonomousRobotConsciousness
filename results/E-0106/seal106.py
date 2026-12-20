"""Verify old inputs and link the finished strict results without opening any other split."""
import argparse
import json
from pathlib import Path
import zipfile
from generations import require, bind, sha, read, pack
from runtime106 import ROOT, D, F, R, ARCH, MAN, MARK, ARCHIVE, digest, pinned, check_inputs
from material106 import EXTRA


def old():
    check_inputs()
    seal=read(ARCH/"seal.json")
    require(seal["manifest"]==MARK and seal["zip"]==ARCHIVE,"Wrong archive seal")
    with zipfile.ZipFile(ARCH/"pre106.zip") as z:
        names=z.namelist()
        require(len(names)==len(set(names))==len(MAN["files"])+1 and sha(z.read("manifest.json"))==MARK,"Manifest")
        for key,v in MAN["files"].items():
            data=z.read(key)
            require(len(data)==v["size"] and sha(data)==v["sha256"] and digest(D/key)==v["sha256"],key)
    x=ROOT/"assess-inputs.zip"
    require(digest(x)==EXTRA,"Lost receipts")
    with zipfile.ZipFile(x) as z:
        extra=z.namelist()
        for key in extra:
            if key=="metadata.json":
                continue
            require(key.startswith("results/E-0103/return-pretraining/"),"Unexpected analysis input")
            require(sha(z.read(key))==digest(D/key),key)
    champ=F/"runs/grpo-g4-axisstart49-east128-0-s95002-elite-transfer/1024"
    rides=read(pinned(champ/"dev/rides.json"))
    m1=read(pinned(champ/"summary.json"))
    dev=R/"E-0018/data/dev.jsonl"
    ids={json.loads(line)["name"] for line in pinned(dev).read_bytes().splitlines()}
    require(m1["dev"]==sum(v["success"] for v in rides)==50 and len(rides)==100 and
            {v["name"] for v in rides}==ids and digest(pinned(champ/"weights.pt"))==m1["weights"],"Historical M1")
    return dict(zip=ARCHIVE,manifest=MARK,verified_zip_and_originals=len(MAN["files"]),supplement=EXTRA,
        supplementary_files=sum(k.startswith("results/") for k in extra),dev=digest(dev),
        archived_M1=dict(weights=m1["weights"],rides=digest(champ/"dev/rides.json"),dev=50,trained_here=False))


def results(base):
    proof=read(ROOT/"verification.json")
    require(proof["reached_both"] and proof["exact_groups"] and proof["exact_all_recorded_states"] and
            proof["registration"]==digest(ROOT/"registration.json") and proof["trace"]==digest(ROOT/"state-trace.json"),
            "Strict pair not confirmed")
    for k,v in read(ROOT/"registration.json")["local_code"].items():
        require(digest(ROOT/k)==v,k)
    checks=read(ROOT/"checks/copies.json")
    require(checks["generation"]==digest(ROOT/"generations.py") and len(checks["cases"])==20,"Fault checks")
    dev=read(ROOT/"dev.json")
    require(dev["verification"]==digest(ROOT/"verification.json") and dev["bank"]==base["dev"],"Dev reference")
    frames=[k for k in proof["boundaries"] if k["closed"]]
    require(set(dev["paired"])=={str(f["budget"]) for f in frames},"Omitted budgets")
    links=read(ROOT/"links.json")
    for name,val in links["files"].items():
        require(digest(D/name)==val,name)
    order=read(ROOT/"order.json")
    require(order["heads"]==proof["heads"],"Replay reference")
    wire=read(ROOT/"serialization.json")
    require(wire["verification"]==digest(ROOT/"verification.json") and
            wire["script"]==digest(ROOT/"serialization106.py") and wire["all_storage_bytes_equal"] and
            wire["after_interning_queue_strings_equal"],"Storage reference")
    folder=ROOT/"material/confirmed"
    impact=read(folder/"impact.json")
    require(impact["head"]==proof["heads"][0] and impact["archive"]==digest(ROOT/"material/baseline.json")
            and impact["new_native"]==digest(folder/"native.json")
            and impact["new_goals"]==digest(folder/"relabeled.json")
            and impact["equal_groups_achieved"]["native_digest"]==digest(folder/"groups-native.json")
            and impact["equal_groups_achieved"]["goals_digest"]==digest(folder/"groups-relabeled.json"),"Material")
    for p,h in [("order106.py",order["by"]),("links106.py",links["script"]),("copy_check106.py",checks["by"]),
                ("dev106.py",dev["driver"]),("material106.py",impact["script"]),("check106.py",proof["verified_by"])]:
        require(digest(ROOT/p)==h,p)
    manifest={}
    def track(path):
        manifest[path.relative_to(ROOT).as_posix()]=digest(path)
        return manifest[path.relative_to(ROOT).as_posix()]
    for p in list(ROOT.glob("*.py"))+list(ROOT.glob("*.json"))+list((ROOT/"checks").glob("*.json"))+list(
            (ROOT/"material").glob("**/*.json"))+list((ROOT/"frozen").glob("**/*.*")):
        if p.name!="complete.json":
            track(p)
    pairs=[]
    for i,x in enumerate(["A","B"]):
        branch=ROOT/x
        track(branch/"run.json")
        for p in list((branch/"restarts").glob("*.json"))+list(branch.glob("planned.json")):
            track(p)
        key=proof["heads"][i]
        all_paths={}
        for p in (branch/"generations").glob("*/COMMIT"):
            if p.stat().st_size==64:
                all_paths[p.read_bytes()]=p.parent
        chain=[]
        while key:
            path=all_paths[key.encode()]
            require(track(path/"receipt.json")==key and (path/"COMMIT").read_bytes()==key.encode(),"Generation")
            rec=read(path/"receipt.json")
            require(rec["file"]==digest(path/"state.pt") and rec["segment"]==digest(path/"groups.jsonl")
                     and rec["branch"]==x and rec["registration"]==proof["registration"],"Generation files")
            if rec["closed"]:
                b=str(rec["budget"])
                ev=dev["paired"][b]["strict"]
                frozen=ROOT/"frozen"/x/b
                require(read(frozen/"binding.json")["key"]==key and
                        digest(frozen/"weights.pt")==ev["weight"] and digest(frozen/"dev/rides.json")==ev["tape"]
                        and rec["end"]==ev["end"],"Dev binding")
            chain.append([rec["file"],rec["segment"],rec["parts"]])
            key=rec["parent"]
        require(len(chain)==proof["generations"],"Missing receipts")
        pairs.append(chain)
    require([r[1:] for r in pairs[0]]==[r[1:] for r in pairs[1]],"Pair changed")
    result=dict(before=base,keys=proof["heads"],end=proof["end"],generations_per_replica=len(pairs[0]),
                budgets=len(frames),equal_serialized_states=sum(a[0]==b[0] for a,b in zip(*pairs)),
                exact_state_components_and_tapes=True,hashes=manifest)
    require(result["equal_serialized_states"]==wire["exact_raw"],"Serialization mismatch")
    bind(ROOT/"complete.json",result)
    print("Final checks",len(manifest),result["end"],result["equal_serialized_states"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--archive",action="store_true")
    args=cli.parse_args()
    base=old()
    print("Original files and receipts",base["verified_zip_and_originals"],base["supplementary_files"],flush=True)
    if not args.archive:
        results(base)
