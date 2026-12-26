"""Local-only utilities and the pinned CUDA profile."""
import ast
import io
import os
import random
import sys
import uuid
import zipfile
from pathlib import Path
from archive107 import H,R,D,G,F,N,Q,DONOR,OUT,read,sha,pack,digest,name,check,verify

SEED=95002
SITES=(128,512,2048,8192)
LATER=(12288,16384,24576,32768)
SPLIT=R/"E-0018/data/dev.jsonl"
MARK="bc12cf66e967993233225769931687b64cdd7c9b36febb52531565fd72f50f3c"
ZIP="eb0ad7b19e377b25cd06737d12a340564923a26518af756f4130d10d2334337e"
check(__debug__ and digest(OUT/"manifest.json")==MARK and read(OUT/"seal.json")["archive"]==ZIP,"Archive")
MAN=read(OUT/"manifest.json")
def pinned(path):
    check(MAN["files"][name(path)]["sha256"]==digest(path),name(path))
    return path

def save(path,data):
    if path.exists():
        check(digest(path)==sha(data),"Published result changed "+str(path))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(uuid.uuid4().hex+".part")
        with tmp.open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        tmp.rename(path)
    return sha(data)

def bind(path,x):return save(path,pack(x))

def select(source,names,scope):
    tree=ast.parse(source)
    parts=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    check({n.name for n in parts}==set(names),"Symbols")
    exec(compile(ast.Module(parts,[]),"<archived>", "exec"),scope)
    return [scope[k] for k in names]

def engine(cuda=False):
    check("torch" not in sys.modules,"Process isolation")
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    sys.path[:0]=[str(F),str(R/"E-0105"),str(R/"E-0102")]
    import torch
    import numpy as np
    from cuda_profile import profile, require_strict
    torch.set_num_threads(1)
    if cuda:
        check(torch.cuda.is_available(),"CUDA required")
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        require_strict(torch)
        check(profile(torch)==read(pinned(G/"registration.json"))["device"],"CUDA profile")
    from protocol import course
    import policy_impl
    for m in list(sys.modules.values()):
        p=getattr(m,"__file__",None)
        if p and Path(p).is_absolute() and Path(p).is_relative_to(D) and not Path(p).is_relative_to(H):
            if Path(p).is_relative_to(R) or Path(p).is_relative_to(D/"maze"):
                pinned(Path(p))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if cuda:torch.cuda.manual_seed_all(SEED)
    return torch,course,policy_impl

def serialize(x):
    import torch
    b=io.BytesIO()
    torch.save(x,b)
    return b.getvalue()

def decode(raw):
    import torch
    with zipfile.ZipFile(io.BytesIO(raw)) as z:check(z.testzip() is None,"Storage CRC")
    return torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
