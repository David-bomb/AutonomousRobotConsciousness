import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import os

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
lib=ct.CDLL(str(HERE/"paths.dll"))
lib.add_paths.argtypes=[ct.c_char_p,ct.c_int,ct.c_int]
lib.add_paths.restype=None
lib.save_paths.argtypes=[ct.c_char_p]

def main():
    source=ROOT/"results/E-0016/data/train.jsonl"
    rows=[json.loads(x) for x in source.read_bytes().splitlines()]
    # Keep independent policy-search and sensor fitting geometries separate from the path prior.
    batch=rows[200:]
    for i,r in enumerate(batch):
        grid=r["grid"]
        lib.add_paths("".join(grid).encode(), len(grid[0]),len(grid))
        if (i+1)%100==0: print(i+1,flush=True)
    out=HERE/"paths.bin"
    groups=lib.save_paths(os.fsencode(out))
    metadata=dict(train=str(source.relative_to(ROOT)),train_sha256=sha256(source.read_bytes()).hexdigest(),
                  indices=[200,800],count=len(batch),groups=groups,sha256=sha256(out.read_bytes()).hexdigest(),bytes=out.stat().st_size)
    (HERE/"paths.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(metadata,flush=True)

if __name__=="__main__": main()
