"""Regenerate the spatial samples, verify their streaming equality, then train from a new CUDA initialization."""
from hashlib import sha256
from pathlib import Path
import importlib.util
import json
import os
import shutil
import sys
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]/"survey"
ROOT=HERE/"clean"
OUT=HERE/"parents/spatial"
def checksum(path):
    with path.open("rb") as stream:
        h=sha256()
        for chunk in iter(lambda:stream.read(2**20),b""):h.update(chunk)
    return h.hexdigest()
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for f in ("fit_spatial.py","spatial_model.py","spatial.dll"):
        source=LAB/f if f=="fit_spatial.py" else ROOT/"results/RL90-2steps/survey"/f
        target=OUT/f
        if target.exists():assert checksum(target)==checksum(source)
        else:shutil.copyfile(source,target)
    os.environ["DIPLOM_ROOT"]=str(ROOT)
    for n in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[n]="1"
    sys.path.insert(0,str(OUT))
    import fit_spatial as f
    import numpy as np
    import torch
    rows=list(map(json.loads,f.SOURCE.read_bytes().splitlines()))
    assert len({r["geometry"] for r in rows[:8400]})==8400
    inv={}
    for role,group in (("fit",rows[:8000]),("validation",rows[8000:8400])):
        old=LAB/"spatial-data"/(role+".bin")
        buf=np.empty((128,f.RECORD),dtype=np.uint8)
        digest=sha256();count=0
        with old.open("rb") as stream:
            for row in group:
                grid=row["grid"]
                n=f.lib.sample_walks("".join(grid).encode(),len(grid[0]),len(grid),row["fuel"],row["health"],int(row["geometry"][:8],16),len(buf),buf)
                assert 0<=n<=len(buf)
                data=buf[:n].tobytes()
                if stream.read(len(data))!=data:raise ValueError((role,row["geometry"]))
                digest.update(data);count+=n
            assert not stream.read(1)
        inv[role]=dict(maps=len(group),samples=count,sha256=digest.hexdigest(),bytes=old.stat().st_size)
        print(role,inv[role],flush=True)
    (OUT/"inputs.json").write_text(json.dumps(inv,indent=2),encoding="utf8")
    assert torch.cuda.is_available() and not (OUT/"spatial.pt").exists()
    f.FOLDER=LAB/"spatial-data"  # read-only mmap on the same, just independently verified, bytes
    f.fit(4000,160)
    print("Fresh weight",checksum(OUT/"spatial.pt"),flush=True)
if __name__=="__main__":main()

