import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[var]="1"
import time
from actor88 import HERE,sha,torch
from data73 import ROOT,PINS,WIT,Status,bank,env_for,key,read,rows,record,setup,wave,write
RUNS=HERE/"runs"
def split(rr):
    fam=sorted(set(r["family"] for r in rr));assert len(fam)==10
    bins={f:sorted((r for r in rr if r["family"]==f),key=lambda r:key(8801,r)) for f in fam}
    D=[];H=[]
    for f,group in bins.items():
        d,h=(48,40) if f=="rings" else (4,5)
        D+=group[:d];H+=group[d:d+h];bins[f]=iter(group[d+h:])
    others=[f for f in fam if f!="rings"];rl=[]
    for block in range(34):
        rl.extend(next(bins["rings"]) for _ in range(6))
        rl.extend(next(bins[others[(2*block+i)%9]]) for i in range(2))
    names=[r["name"] for r in D+H+rl]
    assert len(D)==84 and len(H)==85 and len(rl)==272 and len(names)==len(set(names))
    return dict(D=D,H=H,rl=rl)
def splits():
    groups=split(bank("fit"))
    assert {k:[r["name"] for r in group] for k,group in groups.items()}==read(RUNS/"RG00/split.json")
    return groups
def begin(tag):
    out=RUNS/tag;out.mkdir(parents=True,exist_ok=False)
    files=list(HERE.glob("*.py"))+[HERE/n for n in ("rings.cpp","build.cmd","rings88.dll","protocol.md","hypothesis.md")]
    write(out/"inputs.json",dict(tag=tag,time=time.time(),pins={str(p.relative_to(ROOT)):s for p,s in PINS.items()},
          files={p.name:sha(p) for p in files},torch=str(torch.__version__)))
    return out

