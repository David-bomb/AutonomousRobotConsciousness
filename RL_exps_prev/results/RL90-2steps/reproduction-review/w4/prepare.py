"""Seal the archived model and evidence, then restore a separate clean training tree."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import json
import lzma
import shutil
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path("C:/Users/David/University/Diplom")
STUDY=ROOT/"results/RL90-2steps"
BASE="results/RL90-2steps/"
CLEAN=HERE/"clean"
BACK=HERE/"backup"
FAMILY=("direct","proof","surveys","combination","learned","ensemble")
FRESH={"fuelreturn/gate.pt","fuelreturn/weights.json","fuelreturn/freeze.json","fuelreturn/reported-configs.json","wave4/seal.json"}
CODE=("fuelreturn/fit_gate.py","fuelreturn/branching.py","fuelreturn/run.py","fuelreturn/select_head.py","fuelreturn/analysis_support.py",
      "verify/audit.py","verify/evaluate.py","prepare_wave4.py","wave4-plan.json")
sha=lambda b:sha256(b).hexdigest()
def required(test,why):
    if not test:raise ValueError(why)
def evidence():
    files=["wave4-control/episodes.json","wave4-control/conditions.json","wave4-control/summary.json","wave4-decision.json",
           "fuelreturn/gate-train.json","fuelreturn/gate-data.npz","fuelreturn/pick-configs.json","fuelreturn/plan.json",
           "wave4-training/C.jsonl","wave4-training/D.jsonl"]
    for name in [*(f"{f}-fit" for f in FAMILY),"selection-fit","selection-pick","reported-A","reported-B","reported-dev","control-fit","control-pick"]:
        files.extend(["fuelreturn/"+name+ext for ext in (".jsonl","-summary.json")])
    return files
def main():
    sdir=STUDY/"wave4";spec=json.loads((sdir/"seal.json").read_bytes())
    required(sha((sdir/"seal.json").read_bytes())=="51b7192831575f572dcd726abd1e896213bf10cf9d2e13425c77dcf3c1bf3fb3","seal")
    targets={(sdir/k).resolve().relative_to(ROOT).as_posix():v for k,v in spec["files"].items()}
    source_ref=json.loads((STUDY/"wave4-control/conditions.json").read_bytes())
    for k,h in source_ref["evaluator"].items(): targets[BASE+"verify/"+k]=h
    targets[BASE+"wave4/seal.json"]=sha((sdir/"seal.json").read_bytes())
    banks={(ROOT/v["source"]).resolve().relative_to(ROOT).as_posix():v["sha256_lf"] for v in source_ref["geometry_audit"].values()}
    extra={BASE+n for n in [*evidence(),*CODE]}
    traces={p.relative_to(ROOT).as_posix() for p in (STUDY/"wave4-control").rglob("*.jsonl.gz")}
    required(len(traces)==400,"400 official traces")
    BACK.mkdir(exist_ok=True);dest=BACK/"original-w4.zip";tmp=dest.with_suffix(".partial")
    if dest.exists() or tmp.exists() or CLEAN.exists():raise FileExistsError("An independent backup or clean tree exists")
    inv={}
    with ZipFile(tmp,"x",ZIP_DEFLATED,compresslevel=2) as z, ZipFile(STUDY/"wave1-runtime.zip") as archived:
        for n in sorted(set(targets)|set(banks)|extra|traces):
            b=(ROOT/n).read_bytes();origin="published";kind="evidence"
            if n in banks:
                required(sha(b.replace(b"\r\n",b"\n"))==banks[n],n);kind="input"
            if n in targets:
                expected=targets[n];kind="registered"
                if sha(b)!=expected:
                    if n.endswith("/survey/paths.bin"):
                        b=lzma.decompress((STUDY/"wave1/paths.bin.xz").read_bytes());origin="wave1/paths.bin.xz"
                    elif n in archived.namelist():
                        b=archived.read(n);origin="wave1-runtime.zip"
                    if sha(b)!=expected and n.endswith((".py",".json")):
                        b=b.replace(b"\r\n",b"\n");origin+=" LF"
                required(sha(b)==expected,n)
            if n in {BASE+c for c in CODE} and n not in targets:kind="source"
            member=n
            if n.endswith("/survey/paths.bin"):
                member=n+".xz";payload=(STUDY/"wave1/paths.bin.xz").read_bytes()
                required(sha(lzma.decompress(payload))==sha(b),"path dictionary")
            else:payload=b
            inv[n]=dict(sha256=sha(b),size=len(b),member=member,source=origin,role=kind)
            z.writestr(member,payload)
        z.writestr("MANIFEST.json",json.dumps(inv,indent=2,sort_keys=True))
    with ZipFile(tmp) as z:
        for n,meta in inv.items():
            b=z.read(meta["member"])
            if meta["member"]!=n:b=lzma.decompress(b)
            required(sha(b)==meta["sha256"],n)
    tmp.rename(dest)
    (BACK/"inventory.json").write_text(json.dumps(inv,indent=2,sort_keys=True),encoding="utf8")
    (BACK/"backup.sha256").write_text(sha(dest.read_bytes())+"  original-w4.zip\n",encoding="ascii")
    with ZipFile(dest) as z:
        for n,meta in inv.items():
            if meta["role"] not in ("registered","source","input") or n.removeprefix(BASE) in FRESH: continue
            if n==BASE+"wave4-plan.json":continue  # archival plan references historical digests; consumed only after a new policy is selected.
            b=z.read(meta["member"])
            if meta["member"]!=n:b=lzma.decompress(b)
            dst=CLEAN/n; dst.parent.mkdir(parents=True,exist_ok=True)
            with dst.open("xb") as f:f.write(b)
    print("Verified",len(inv),"original files,",len(targets),"sealed/evaluator entries and",len(banks),"input banks.",dest.stat().st_size,flush=True)

if __name__=="__main__":main()

