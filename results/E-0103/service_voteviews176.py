"""Восстановить входы головы по зафиксированным поездкам двух сетей фазы 176."""
from pathlib import Path
import numpy as np
import torch

from protocol import HERE, course, digest, read
from service_radial47 import policy
from service_post176 import PARENTS, source, TRIAL
from service_post48 import capture, merged
from frontier_data import FOLDER

OUT=HERE/"voteviews176"
KEYS=("eachnativerescue","eachbothfull")


def meta(tag):
    return dict(tool=digest(Path(__file__)),actor=digest(PARENTS[tag]/"weights.pt"),
                train=digest(FOLDER/"train.json"),reference=digest(TRIAL/tag/"result.json"),
                loader=digest(HERE/"service_post176.py"),collector=digest(HERE/"service_post48.py"),
                source=digest(HERE/"service_post49.py"))


def bank(tag):
    assert tag in KEYS
    root=OUT/tag
    info=read(root/"result.json")
    assert info["spec"]==meta(tag)
    z=merged(root,info["files"])
    assert int(z["won"].sum())==info["successful_commands"]
    return {k:torch.from_numpy(v) for k,v in z.items()}


@torch.inference_mode()
def prepare(tag):
    root=OUT/tag
    if (root/"result.json").exists():
        bank(tag)
        return
    spec=meta(tag)
    rows,tapes=source(tag)
    net=policy(PARENTS[tag]/"weights.pt","cpu")
    root.mkdir(exist_ok=True,parents=True)
    hashes={}
    for i in range(0,960,20):
        data=capture(net,rows,tapes,i)
        path=root/f"{i:04d}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as old:
                assert set(data)==set(old.files) and all(np.array_equal(old[k],v)for k,v in data.items())
        else:
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,**data)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        if i%240==0:
            print(tag,i,flush=True)
    z=merged(root,hashes)
    assert int(z["won"].sum())==sum(t["steps"] for t in tapes if t["success"])
    assert np.array_equal(z["won"],np.array([t["success"] for t in tapes])[z["index"]])
    course.register(root/"result.json",dict(spec=spec,files=hashes,successful_commands=int(z["won"].sum()),
        count=len(z["action"]),parents=len(rows)))
    bank(tag)
    print(tag,"verified",len(z["action"]),flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    for k in KEYS:
        prepare(k)
