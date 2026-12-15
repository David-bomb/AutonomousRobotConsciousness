"""Construct the second W4 root from independent retraining receipts and immutable shared inputs."""
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
from zipfile import ZipFile
from prepare import FRESH
HERE=Path(__file__).resolve().parent
OLD=HERE/"clean"
NEW=HERE/"rebuilt"
BASE="results/RL90-2steps/"
def sha(p):
    with p.open("rb") as f:
        h=sha256()
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()
def main():
    inventory=json.loads((HERE/"backup/inventory.json").read_bytes());paths={n for n,m in inventory.items() if m["role"] in ("registered","source","input") and n.removeprefix(BASE) not in FRESH}
    paths.discard(BASE+"wave4-plan.json")
    paths.update(BASE+n for n in ("fuelreturn/gate.pt","fuelreturn/gate-data.npz","fuelreturn/gate-train.json","prepare_wave3.py","wave1/seal.json","wave1-runtime.json","survey/search.py"))
    hp=HERE.parent/"path-heads"
    trained={BASE+"survey/paths.bin":hp/"paths.bin",BASE+"survey/path-head.pt":hp/"path-head.pt",BASE+"survey/spatial.pt":HERE/"parents/spatial/spatial.pt",
             BASE+"departure/train-phase-weights.json":HERE/"parents/departure/train-phase-weights.json",BASE+"departure/train-reserve-weights.json":HERE/"parents/departure/train-reserve-weights.json",
             "results/verification-rl80/wave3-conservative/model.pt":HERE/"parents/conservative-root/results/E-0016/prev-two/conservative/frozen.pt",
             BASE+"fuelreturn/gate.pt":OLD/BASE/"fuelreturn/gate.pt"}
    for name,p in trained.items():
        if not p.is_file():raise FileNotFoundError(p)
    if NEW.exists() and any(p.relative_to(NEW).as_posix() not in paths for p in NEW.rglob("*") if p.is_file()):
        raise FileExistsError("Output directory contains material outside the input inventory")
    hashes={}
    for n in sorted(paths):
        raw=trained.get(n,OLD/n)
        target=NEW/n;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            if raw.stat().st_size>5_000_000:os.link(raw,target)
            else:shutil.copyfile(raw,target)
        a=sha(raw);assert sha(target)==a
        if n in inventory and n not in trained:assert a==inventory[n]["sha256"],n
        hashes[n]=dict(sha256=a,source=str(raw.relative_to(HERE.parent)))
    (HERE/"retrained-inputs.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")
    with ZipFile(HERE/"backup/original-w4.zip") as archive:
        ref=json.loads(archive.read(BASE+"wave4/seal.json"))
    # Only the entry point, relative filenames, bank hashes and module search path cross this boundary.
    ref["files"]=list(ref["files"])
    (HERE/"interface-template.json").write_text(json.dumps(ref,indent=2),encoding="utf8")
    print("New policy tree",len(hashes),"files, 7 independently trained artifacts")
if __name__=="__main__":main()

