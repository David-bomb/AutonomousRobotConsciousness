"""Allowlisted archives and deterministic split; all bank access is evaluator-side."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import json
import hashlib
import time
from actor81 import A72,HERE,ROOT,START,START_SHA,sha,torch,np
from common import environment,clone,signature
from maze.environment import Status
R=HERE.parent;RUN=HERE/"runs"
TRAIN=R/"E-0020/train-t01/train.jsonl";DEV=R/"E-0018/data/dev.jsonl"
FIT=R/"E-0047/runs/J01/split.json";OLD=A72/"runs/A-LOCK/order.json"
PINS={START:START_SHA,TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
      FIT:"3f403625a5d20897de4555d2ecf35f6f7df4ce056be7ad17e3e11d539b286b6a",
      OLD:"3d8fbd8afd40921a1ef8f9d2a28658939cf2f1973c946d17a2a046c3ba7616ca"}
def secure(p):
    if sha(p)!=PINS[p]:raise ValueError(f"Hash failure {p}")
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(s) for s in p.read_bytes().splitlines()]
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def record(p,x):
    with p.open("a",encoding="utf-8") as f:print(json.dumps(x,ensure_ascii=False,allow_nan=False),file=f)
def begin(tag):
    out=RUN/tag;out.mkdir(parents=True,exist_ok=False)
    files=list(HERE.glob("*.py"))+list(A72.glob("*.py"))+[HERE/"protocol.md",R/"E-0018/policy.py"]
    write(out/"inputs.json",dict(tag=tag,time=time.time(),pins={p.relative_to(ROOT).as_posix():s for p,s in PINS.items()},
          code={p.relative_to(ROOT).as_posix():sha(p) for p in files},torch=str(torch.__version__)))
    return out
def key(seed,name):return hashlib.sha256(f"{seed}/{name}".encode()).digest()
def geometry(grid):
    a=np.asarray([[c!="#" for c in r] for r in grid],dtype=np.uint8)
    yy,xx=np.nonzero(a);a=a[yy.min():yy.max()+1,xx.min():xx.max()+1]
    variants=[]
    for _ in range(4):
        for v in (a,a[:,::-1]):
            variants.append(np.asarray(v.shape,dtype="<u4").tobytes()+v.tobytes())
        a=np.rot90(a)
    return hashlib.sha256(min(variants)).hexdigest()
def split(out):
    for p in PINS:secure(p)
    train=lines(TRAIN);fit=read(FIT);order=read(OLD);dev=lines(DEV)
    assert len(train)==len(order)==len(set(order))==8000 and len(dev)==100
    legacy={};ids=order[:768];oldnames=[train[i]["name"] for i in ids]
    for arm in "AS":
        rr=[]
        for tag in ("p","t"):
            path=A72/f"runs/A01{tag}-{arm}/episodes.jsonl"
            a=lines(path);rr+=a;legacy[path.relative_to(ROOT).as_posix()]=sha(path)
        assert [r["i"] for r in rr]==ids and [r["name"] for r in rr]==oldnames
    oldgeom={geometry(train[i]["grid"]) for i in ids};devgeom={geometry(r["grid"]) for r in dev}
    assert len(oldnames)==len(set(oldnames))==len(oldgeom)==768
    seen=set(oldgeom);reserved=set(oldnames)
    bins={f:sorted([r for r in train if r["family"]==f and r["name"] not in reserved and fit[r["name"]]=="fit"],
                     key=lambda r:key(8101,r["name"])) for f in sorted({r["family"] for r in train})}
    selected=[];skip=[]
    for i in range(max(map(len,bins.values()))):
        for f,group in bins.items():
            if i>=len(group):continue
            r=group[i];h=geometry(r["grid"])
            if h in seen:
                skip.append(r["name"]);continue
            if h in devgeom:raise ValueError("New section overlaps dev")
            seen.add(h);selected.append(dict(name=r["name"],family=f,geometry=h))
            if len(selected)==848:break
        if len(selected)==848:break
    assert len(selected)==848 and len({r["name"] for r in selected})==848
    groups=dict(C=selected[:320],H=selected[320:576],pilot=selected[576:592],train=selected[592:])
    write(out/"split.json",dict(groups=groups,old_indices=ids,old_names=oldnames,old_geometry=sorted(oldgeom),
          dev_geometry=sorted(devgeom),skipped_geometry_duplicates=skip,archive_pins=legacy))
    return {k:len(v) for k,v in groups.items()}
def bank(tag):
    if tag=="dev":secure(DEV);return lines(DEV)
    if tag not in ("C","H","pilot","train"):raise ValueError(tag)
    lock=RUN/"M00/split.json"
    if sha(lock)!=read(RUN/"M00/result.json")["split_sha"]:raise ValueError("M00 split changed")
    names=[r["name"] for r in read(lock)["groups"][tag]];secure(TRAIN)
    by_name={r["name"]:r for r in lines(TRAIN)}
    return [by_name[n] for n in names]
def setup():torch.set_num_threads(1)
def outcome(e,moves):
    return dict(moves="".join(map(str,moves)),steps=e.steps,status=e.status.name,success=int(e.status is Status.SUCCESS),
           refuels=e.refuels,repairs=e.repairs,reward=float(e.status is Status.SUCCESS)-.0005*min(e.steps,200))
def view_fields(v):
    return dict(memory=v.memory,window=v.window,position=v.position,dx=v.dx,dy=v.dy,fuel_distance=v.fuel_distance,
           repair_distance=v.repair_distance,last_move=v.last_move.name if v.last_move is not None else None,moved=v.moved)
