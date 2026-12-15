"""Copy the sealed research package and compare every exported byte."""
import hashlib
import json
from pathlib import Path
import shutil
import os
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
OUT=ROOT/"results/RL90-2steps/transfer/single-service"
SUFFIX={".cpp",".py",".dll",".json",".jsonl",".npz",".cmd",".md"}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert (HERE/"freeze.json").is_file() and (HERE/"sealed-dev.summary.json").is_file()
    OUT.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in HERE.iterdir() if p.is_file() and p.suffix.lower() in SUFFIX and p.name not in ("delivery.json","export-check.json"))
    records={}
    for p in files:
        target=OUT/p.name
        if not target.is_file() or digest(target)!=digest(p):shutil.copy2(p,target)
        sha=digest(p);assert digest(target)==sha
        records[p.name]=dict(sha256=sha,bytes=p.stat().st_size)
    checked=subprocess.run([sys.executable,"-B",str(HERE/"verify_export.py"),str(OUT)],capture_output=True,check=True)
    verification=HERE/"export-check.json"
    verification.write_text(json.dumps(json.loads(checked.stdout),indent=2),encoding="utf8")
    shutil.copy2(verification,OUT/verification.name)
    assert digest(verification)==digest(OUT/verification.name)
    records[verification.name]=dict(sha256=digest(verification),bytes=verification.stat().st_size)
    report=HERE/"delivery.json"
    report.write_text(json.dumps(dict(count=len(records),destination=str(OUT),files=records),indent=2))
    shutil.copy2(report,OUT/report.name)
    assert digest(report)==digest(OUT/report.name)
    print(len(records),"files + delivery manifest",digest(report),flush=True)

if __name__=="__main__":main()
