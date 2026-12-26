"""Frozen boundaries. Only E-0106 can receive writes, never E-0103."""
import ast
import collections
import hashlib
import importlib.util
import os
from pathlib import Path
import random
import sys
import types

from generations import require, read, sha

ROOT=Path(__file__).resolve().parent
R=ROOT.parent
D=R.parent
E=R/"E-0105"
F=R/"E-0103"
BANK=F/"family-frontier"
ARCH=ROOT/"archive-v1"
BRANCH="grpo-g4-grpo-s95002-family-fixed"
DONOR=R/"E-0102/scratch/b12/weights.pt"
SEED=95002
MARK="fa94038ada3596f50b110ee4567d0fd25f6b68be0ff597f4d4986e5a54fc29dd"
ARCHIVE="2e58d9ebbc9ed3f4cbb53df33609445b72af1bb2d842906df37bf2755924af0b"
if not __debug__:
    raise RuntimeError("Run without -O")


def guard(event,args):
    if event not in {"open","os.rename","os.remove","os.listdir","os.scandir","os.mkdir","os.rmdir"}:
        return
    for target in args[:2] if event=="os.rename" else args[:1]:
        if not isinstance(target,(str,bytes)):
            continue
        p=Path(os.path.abspath(os.fsdecode(target)))
        if not p.is_relative_to(D):
            continue
        q=p.as_posix().lower()+"/"
        if any(s in q for s in ("/maze/datasets/","owner-test","validation-100","diverse-100","/e-0020/",
                "/official/","/validation/","/e-0102/result.json","/e-0102/verification.json")):
            raise PermissionError(q)
        writing=event not in {"open","os.listdir","os.scandir"} or (event=="open" and
            args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing and (not p.is_relative_to(ROOT) or p.is_relative_to(ARCH) or p.is_relative_to(ROOT/"archive")):
            raise PermissionError(q)


sys.dont_write_bytecode=True
sys.addaudithook(guard)
sys.path.insert(0,str(E))
from cuda_profile import profile, require_strict, fingerprint

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


require(digest(ARCH/"manifest.json")==MARK,"Archive manifest changed")
MAN=read(ARCH/"manifest.json")


def pinned(p):
    require(digest(p)==MAN["files"][p.relative_to(D).as_posix()]["sha256"],f"Source changed {p}")
    return p


def check_inputs():
    require(digest(ARCH/"pre106.zip")==ARCHIVE,"Wrong archive")
    for k in read(pinned(E/"registration.json"))["sources"]:
        pinned(D/k)
    for k in MAN["registered_sources"].values():
        pinned(D/k)
    for p in (F/"registration.json",BANK/"registration.json",F/"train-pools.json",BANK/"train.json",
              DONOR,F/"implementation-family-course-v1/manifest.json"):
        pinned(p)
    require(digest(DONOR)==MAN["donor"]["sha256"]==read(F/"registration.json")["donors"]["grpo"],"B12")
    require(digest(BANK/"train.json")==MAN["protocol"]["train"],"Family bank")


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,pinned(path))
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def load_original():
    """Load historical collector, seed initialization, schedule and loss, without the unsafe historical driver."""
    check_inputs()
    sys.path[:0]=[str(F),str(R/"E-0102")]
    import protocol
    from common import SEED as original_seed
    require(SEED==original_seed==protocol.SEED,"Seed")
    names=MAN["registered_sources"]
    for k,v in names.items():
        require(digest(D/v)==MAN["protocol"]["sources"][k],k)
    source=F/"implementation-extended-v1/protocol.py"
    def select(path,kind,symbol):
        mod=ast.parse(pinned(path).read_text("utf-8-sig"))
        item,=[obj for obj in mod.body if isinstance(obj,kind) and getattr(obj,"name",None)==symbol]
        return item
    # Compare the scheduling and initialization paths to the registered originals.
    package=read(F/"implementation-family-course-v1/manifest.json")
    require(digest(pinned(source))==package["protocol.py"]["sha256"],"Old scheduling base")
    namespace=dict(random=random,defaultdict=collections.defaultdict)
    bands,=[n for n in ast.parse((D/names["frontier_data.py"]).read_text("utf8")).body
            if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="BANDS"]
    namespace["BANDS"]=ast.literal_eval(bands.value)
    for path,symbol in [(source,"Schedule"),(D/names["frontier.py"],"FamilySchedule")]:
        exec(compile(ast.Module([select(path,ast.ClassDef,symbol)],[]),str(path),"exec"),namespace)
    obj=load_module("objectives",D/names["objectives.py"])
    load_module("reserve_objectives",F/"implementation-extended-v1/reserve_objectives.py")
    m=load_module("measure",D/names["measure.py"])
    night=load_module("night",D/names["night.py"])
    require(night.fit is obj.fit and night.initialize is m.initialize and protocol.DONORS["grpo"]==DONOR,"Imports")
    pools=read(F/"train-pools.json")
    pools.update(read(BANK/"train.json"))
    rows={r["task_id"]:r for pool in pools.values() for r in pool}
    require(len(pools["native"])==960 and all("train" in r["name"] for r in rows.values()),"Training only")
    for module in list(sys.modules.values()):
        p=getattr(module,"__file__",None)
        if p and Path(p).is_absolute() and Path(p).is_relative_to(R) and not Path(p).is_relative_to(ROOT):
            pinned(Path(p))
    return types.SimpleNamespace(night=night,objective=obj,measure=m,course=protocol.course,
            pools=pools,rows=rows,schedule=namespace["FamilySchedule"],bands=namespace["BANDS"])


def strict():
    require("torch" not in sys.modules,"Start a separate process")
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    import torch
    import numpy as np
    require(torch.cuda.is_available(),"No CUDA")
    torch.use_deterministic_algorithms(True,warn_only=False)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    require_strict(torch)
    return torch


def plan(budget):
    return dict(method="grpo",group=4,origin="grpo",seed=SEED,budget=budget,course="family-fixed",
                family_bank=MAN["protocol"]["train"],level=0,per_family=96)


def freeze_queue(s):
    out=dict(vars(s))
    out["rng"]={k:v.getstate() for k,v in s.rng.items()}
    out["randomizer"]=s.randomizer.getstate()
    out["weak"]=sorted(s.weak)
    return out


def thaw_queue(factory,pools,q):
    s=factory(pools,SEED)
    for name in ("keys","index","families"):
        require(q[name]==getattr(s,name),"Wrong family bank")
    require(set(vars(s)).issubset(q) and set(q["rng"])==set(s.rng),"Incomplete scheduler")
    for key,v in q["rng"].items():
        s.rng[key].setstate(v)
    s.randomizer.setstate(q["randomizer"])
    s.weak=set(q["weak"])
    for key in ("draws","i","decks","family_decks","variant","level","width"):
        setattr(s,key,q[key])
    require(fingerprint(freeze_queue(s))==fingerprint(q),"Scheduler did not round-trip")
    return s
