"""Confirm label bytes and distinguish differing parameter values from container metadata."""
import ctypes as ct
from pathlib import Path
import shutil
import sys

from refit import OUT, SURVEY, read, save
sys.path.insert(0,str(SURVEY))
import fit_opening as fit
import numpy as np
import torch


def labels():
    fn=ct.CDLL(str(SURVEY/"opening_data.dll")).opening_samples
    fn.argtypes=[ct.c_char_p,*([ct.c_int]*3),ct.c_uint32,ct.c_int,ct.c_int,fit.byte,fit.ivec]
    fn.restype=ct.c_int
    import json
    rows=fit.SOURCE.read_bytes().splitlines()
    checks={}
    for tag,first,last,placements in (("train",0,4800,64),("check",8000,8200,32)):
        accepted=states=0
        buf=np.empty((placements*5,fit.RECORD),np.uint8);got=np.zeros(1,np.int32)
        with (SURVEY/"opening-data"/(tag+".bin")).open("rb") as source:
            for line in rows[first:last]:
                row=json.loads(line);g=row["grid"]
                n=fn("".join(g).encode(),len(g[0]),len(g),int(row["tier"][1:])-1,
                     int(row["geometry"][:8],16)^156171,placements,len(buf),buf,got)
                if not 0<=n<=len(buf):raise ValueError(row["name"])
                data=buf[:n].tobytes()
                if data!=source.read(len(data)):raise RuntimeError(f"Different teaching labels at {row['name']}")
                accepted+=int(got[0]);states+=n
            if source.read(1):raise ValueError("Remaining unverified training bytes")
        checks[tag]=dict(states=states,placements=accepted,geometries=last-first)
    save(OUT/"labels-check.json",checks);print(checks,flush=True)


def diff(a,b):
    first=torch.load(a,weights_only=True,map_location="cpu")
    second=torch.load(b,weights_only=True,map_location="cpu")
    if first.keys()!=second.keys():raise ValueError("Tensor names changed")
    sizes={};peaks={}
    for n in first:
        x,y=first[n],second[n]
        if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError(n)
        sizes[n]=int((x!=y).sum())
        peaks[n]=float((x.to(torch.float64)-y.to(torch.float64)).abs().max())
    return dict(tensors=len(first),different_tensors=sum(v>0 for v in sizes.values()),different_values=sum(sizes.values()),
                total=sum(v.numel() for v in first.values()),max_abs=max(peaks.values()))


def diagnostic():
    if not (OUT/"rollback.zip").exists():raise ValueError("Missing rollback")
    directory=OUT/"second-fit"
    directory.mkdir(exist_ok=False)
    shutil.copyfile(SURVEY/"identity.pt",directory/"identity.pt")
    fit.HERE=directory
    fit.fit(3600)
    primary=OUT/"trained/opening.pt"
    save(OUT/"repeatability.json",dict(training_seed=41841,torch=torch.__version__,cuda=torch.version.cuda,
         device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",cudnn=torch.backends.cudnn.version(),
         deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
         archived_vs_first=diff(SURVEY/"opening.pt",primary),first_vs_second=diff(primary,directory/"opening.pt")))


if __name__=="__main__":{"labels":labels,"diagnostic":diagnostic}[sys.argv[1]]()
