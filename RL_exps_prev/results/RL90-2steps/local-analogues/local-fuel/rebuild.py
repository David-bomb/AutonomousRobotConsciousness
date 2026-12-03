"""Rebuild the full index from archived training grids, independently of large.jsonl."""
from pathlib import Path
import json,os,sys
from zipfile import ZipFile
try:from .common import HERE,read,sha
except ImportError:from common import HERE,read,sha
try:from .analogs import native
except ImportError:from analogs import native
def rebuild(root,dest):
    manifest=read(root/"index-build.json");train=read(root/"training.json")
    if dest.is_file():
        assert sha(dest)==manifest["sha"]
        return
    tmp=dest.with_suffix(".building");lib=native();lib.clear_index();entries=[]
    with ZipFile(root/"inputs.zip") as z,z.open("training-grids.jsonl") as stream:
        for i,line in enumerate(stream):
            r=json.loads(line);assert r["geometry"]==train[i][1]
            g=r["grid"];entries.append(lib.add_grid("".join(g).encode(),len(g[0]),len(g),i))
    assert len(entries)==4000 and entries==manifest["per_geometry"]
    assert lib.store_index(os.fsencode(tmp))==manifest["cells"] and sha(tmp)==manifest["sha"]
    tmp.replace(dest)
if __name__=="__main__":
    root=HERE;rebuild(root,root/"index.bin");print(sha(root/"index.bin"),flush=True)
