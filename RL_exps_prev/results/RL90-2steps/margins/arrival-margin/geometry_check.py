"""Independent recomputation from actual wall arrays over all eight symmetries."""
from hashlib import sha256
from itertools import islice
import json
import numpy as np
from banks import HERE,SOURCE,put,sha


def fingerprint(grid):
    raw=np.frombuffer("".join(grid).encode(),dtype=np.uint8).reshape(len(grid),len(grid[0]))
    walls=np.where(raw==35,35,46).astype(np.uint8)
    alternatives=[]
    for angle in range(4):
        rot=np.rot90(walls,angle)
        for version in (rot,np.flip(rot,axis=1)):
            alternatives.append(b"\n".join(x.tobytes() for x in version))
    return sha256(min(alternatives)).hexdigest()


def main():
    r=json.loads((HERE/"registration.json").read_bytes())
    assert sha(SOURCE)==r["source_sha256"]==json.loads(SOURCE.with_suffix(".json").read_bytes())["sha256"]
    groups=dict(r["splits"])
    groups["calibration"]=json.loads((HERE/"calibration-register.json").read_bytes())
    groups["physical-delays"]=json.loads((HERE/"delay-register.json").read_bytes())
    all_ids=set();out={}
    for tag,entry in groups.items():
        with SOURCE.open("rb") as f:
            actual=[json.loads(s) for s in islice(f,*entry["interval"])]
        found=[]
        for row,registered in zip(actual,entry["maps"],strict=True):
            assert all(row[k]==registered[k] for k in ("name","tier","geometry","fuel","health"))
            key=fingerprint(row["grid"])
            assert key==row["geometry"] and key not in all_ids
            all_ids.add(key);found.append(key)
        digest=sha256("\n".join(sorted(found)).encode()).hexdigest()
        assert digest==entry["geometry_sha256"]
        out[tag]=dict(n=len(found),sha256=digest)
    put(HERE/"geometry-check.json",dict(source_sha256=sha(SOURCE),distinct=len(all_ids),groups=out))
    print("verified wall arrays",len(all_ids))


if __name__=="__main__":main()
