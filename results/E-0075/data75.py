"""Named bank access shared with the archived E73, with a disjoint E75 stage layout."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import time
from actor75 import HERE,fresh
from data73 import ROOT,PINS,WIT,bank,env_for,key,read,record,rows,setup,sha,torch,wave,write,Status
RUNS=HERE/"runs"

def panels(rr):
    groups=[sorted([r for r in rr if r["family"]==f],key=lambda r:key(7501,r)) for f in ("trees","mazes")]
    return groups[0][:6]+groups[1][:6],groups[0][6:38]+groups[1][6:38]
def train_order(rr):
    p,t=panels(rr);reserved={r["name"] for r in p+t}
    ordered=sorted((r for r in rr if r["name"] not in reserved),key=lambda r:key(7502,r))
    bins=[[r for r in ordered if r["family"]==f] for f in ("trees","mazes")]
    bins.append([r for r in ordered if r["family"] not in ("trees","mazes")])
    return [r for i in range(66) for group,n in zip(bins,(3,3,2)) for r in group[i*n:(i+1)*n]]
def begin(tag):
    out=RUNS/tag;out.mkdir(parents=True,exist_ok=False)
    files=list(HERE.glob("*.py"))+[HERE/"protocol.md",HERE/"review-response.md"]+[
           HERE.parent/"E-0073"/f for f in ("actor73.py","sampler.py","growth.cpp","growth73.dll","data73.py","native73.py")]
    write(out/"inputs.json",dict(tag=tag,time=time.time(),pins={str(p.relative_to(ROOT)):s for p,s in PINS.items()},
           files={str(p.relative_to(ROOT).as_posix()):sha(p) for p in files},torch=str(torch.__version__)))
    return out
