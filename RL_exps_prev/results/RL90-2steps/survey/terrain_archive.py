"""Store and restore the learned terrain dictionary with SHA-256 verification."""
import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
import shutil

def main():
    p=argparse.ArgumentParser();p.add_argument("action",choices=["pack","unpack"]);a=p.parse_args()
    root=Path(__file__).resolve().parent
    raw=root/"terrain.bin";packed=root/"terrain.bin.xz"
    expected=json.loads((root/"terrain-fit.json").read_bytes())["sha256"]
    if a.action=="pack":
        assert sha256(raw.read_bytes()).hexdigest()==expected
        tmp=packed.with_suffix(".partial")
        with raw.open("rb") as src,lzma.open(tmp,"wb",preset=1) as dst:shutil.copyfileobj(src,dst)
        tmp.replace(packed)
    else:
        if raw.exists() and sha256(raw.read_bytes()).hexdigest()==expected:return
        tmp=raw.with_suffix(".partial")
        with lzma.open(packed,"rb") as src,tmp.open("wb") as dst:shutil.copyfileobj(src,dst)
        if sha256(tmp.read_bytes()).hexdigest()!=expected:raise ValueError("Terrain dictionary checksum differs")
        tmp.replace(raw)
    print(expected,packed.stat().st_size)
if __name__=="__main__":main()
