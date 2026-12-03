import hashlib
import json
from pathlib import Path
import numpy as np
from policy_impl import ROOT

HERE = Path(__file__).resolve().parent
RUN = HERE/"runs"
TRAIN = ROOT/"results/E-0020/train-t01/train.jsonl"
DEV = ROOT/"results/E-0018/data/dev.jsonl"
J01 = ROOT/"results/E-0047/runs/J01"
ROLES = ROOT/"results/E-0041/runs/Y-SPLIT0/split.json"
PINS = {TRAIN:"ad9d1224b63f5cef2d674e0a52b15f618a8e87be525b3a998e97d79e721ad0c3",
        DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537",
        J01/"index.jsonl":"13e480f67f16959bec713f60c67659df494554781ff2e0fe3fdf908fd6bd812c",
        ROLES:"bc3c8fb42dc37346a44915395a7a49d057f4e78b5144edda08ffc1a3f56a2d5d"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(v) for v in p.read_bytes().splitlines()]


def admitted(p):
    if sha(p)!=PINS[p]:
        raise ValueError(f"source mismatch {p}")
    return p


def write(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding="utf-8")


def append(p,v):
    with p.open("a",encoding="utf-8") as f:
        f.write(json.dumps(v,ensure_ascii=False)+"\n")


def output(tag):
    out=RUN/tag
    out.mkdir(parents=True,exist_ok=False)
    write(out/"inputs.json",dict(code={p.name:sha(p) for p in HERE.glob("*.py")},
                                 pins={p.relative_to(ROOT).as_posix():v for p,v in PINS.items()}))
    return out


def geometry(grid):
    a=np.stack([np.frombuffer(row.encode(),np.uint8)!=ord("#") for row in grid])
    y,x=np.nonzero(a)
    a=a[y.min():y.max()+1,x.min():x.max()+1]
    forms=[]
    for _ in range(4):
        for v in (a,a[:,::-1]):
            forms.append(np.array(v.shape,dtype="<u4").tobytes()+v.tobytes())
        a=np.rot90(a)
    return hashlib.sha256(min(forms)).hexdigest()


def lock():
    out=output("F87-LOCK")
    for p in PINS:admitted(p)
    bank={r["name"]:r for r in rows(TRAIN)}
    roles=read(ROLES)
    seen={geometry(r["grid"]) for r in rows(DEV)}
    fams=sorted({r["family"] for r in bank.values()})
    parts={k:[] for k in ("pilot","fit","held","rl")}
    rejected=[]
    for fam in fams:
        for role,segments in (("held",[("held",20)]),("fit",[("pilot",2),("fit",100),("rl",16)])):
            names=sorted((n for n in roles[role] if bank[n]["family"]==fam),
                         key=lambda n:hashlib.sha256(("87001/"+n).encode()).digest())
            it=iter(names)
            for tag,count in segments:
                block=[]
                while len(block)<count:
                    name=next(it)
                    key=geometry(bank[name]["grid"])
                    if key in seen:
                        rejected.append(name)
                        continue
                    seen.add(key)
                    block.append(name)
                parts[tag].append(block)
    split={k:[n for group in zip(*blocks) for n in group] for k,blocks in parts.items()}
    write(out/"split.json",split)
    write(out/"result.json",dict(sizes={k:len(v) for k,v in split.items()},rejected=rejected,
                                 split_sha=sha(out/"split.json"),families=fams))


if __name__=="__main__":
    lock()
