"""Copy the reproducible experiment to the named Diplom results folder, verifying bytes."""
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent
TARGET=Path("C:/Users/David/University/Diplom/results/RL90-2steps/returns")
def checksum(path):
    value=sha256()
    with path.open("rb") as stream:
        while b:=stream.read(1024*1024):
            value.update(b)
    return value.hexdigest()
def main():
    TARGET.mkdir(parents=True,exist_ok=True)
    allowed={".cpp",".cmd",".dll",".npz",".py",".pt",".json",".jsonl",".zip",".post",".md"}
    files=[(p,p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and
           p.suffix in allowed and p.name!="delivery.json" and "__pycache__" not in p.parts]
    for name in ("paths.bin","paths.json","paths.cpp","joint_paths.cpp","posterior.cpp","posterior.dll"):
        files.append((HERE.parent/"survey"/name,Path("posterior-assets")/name))
    manifest={}
    for source,rel in sorted(files):
        dest=TARGET/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        sig=checksum(source)
        if not dest.exists() or checksum(dest)!=sig:
            if rel.suffix==".bin" and not dest.exists():
                try:
                    os.link(source,dest)
                except OSError:
                    shutil.copy2(source,dest)
            else:
                shutil.copy2(source,dest)
        assert checksum(dest)==sig,dest
        manifest[rel.as_posix()]=dict(bytes=dest.stat().st_size,sha256=sig)
    text=json.dumps(manifest,indent=2)
    (HERE/"delivery.json").write_text(text)
    (TARGET/"delivery.json").write_text(text)
    print(len(manifest),sum(record["bytes"] for record in manifest.values()),checksum(TARGET/"delivery.json"))
if __name__=="__main__":
    main()
