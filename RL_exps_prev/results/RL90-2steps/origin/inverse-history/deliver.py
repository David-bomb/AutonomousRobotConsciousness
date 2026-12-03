"""Publish only the assigned folder, with byte hashes and a fresh public-controller playback."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
HERE=Path(__file__).resolve().parent
DEST=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))/"results/RL90-2steps/origin/inverse-history"
def digest(p):return sha256(p.read_bytes()).hexdigest()
def main():
    from report import make
    make()
    assert all((HERE/f).exists() for f in ("README.md","held-first.audit.json","held-second.audit.json","freeze.json","seal.json","smoke-summary.json"))
    DEST.mkdir(parents=True,exist_ok=True)
    skip={"delivery.json","export-check.json","reverse.dll"}
    records={}
    for p in sorted(HERE.iterdir()):
        if not p.is_file() or p.name in skip or p.suffix not in {".py",".json",".jsonl",".cpp",".dll",".cmd",".npz",".pt",".md"}:continue
        dst=DEST/p.name;sig=digest(p)
        if not dst.is_file() or digest(dst)!=sig:shutil.copy2(p,dst)
        assert digest(dst)==sig;records[p.name]=dict(sha256=sig,bytes=p.stat().st_size)
    child=subprocess.run([sys.executable,"-B",str(HERE/"verify_export.py"),str(DEST)],capture_output=True)
    if child.returncode:sys.stderr.buffer.write(child.stderr);raise SystemExit(child.returncode)
    out=HERE/"export-check.json";out.write_text(json.dumps(json.loads(child.stdout),indent=2),encoding="utf8")
    shutil.copy2(out,DEST/out.name);assert digest(out)==digest(DEST/out.name)
    records[out.name]=dict(sha256=digest(out),bytes=out.stat().st_size)
    manifest=HERE/"delivery.json";manifest.write_text(json.dumps(dict(destination=str(DEST),count=len(records),files=records),indent=2),encoding="utf8")
    shutil.copy2(manifest,DEST/manifest.name);assert digest(manifest)==digest(DEST/manifest.name)
    print(len(records),digest(manifest),flush=True)
if __name__=="__main__":main()
