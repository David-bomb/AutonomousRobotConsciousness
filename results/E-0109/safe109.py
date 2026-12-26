"""Only released train material and E-0018 dev. Unique writes in E-0109."""
import sys,os,hashlib,json,zipfile,io
from pathlib import Path
K=Path(__file__).resolve().parent
R=K.parent
D=R.parent
E=R/"E-0105"
F=R/"E-0103"
G=R/"E-0106"
H=R/"E-0107"
I=R/"E-0108"
Y=F/"paired-policy-student"
O=F/"paired-orientation-student"
U=F/"second-policy-decisions"
S=F/"side-passage-student"
J=F/"side-passage-native-decisions"
C=F/"leader-family"
B=F/"achieved34-train"
P=F/"paired-policy-suffix"
N=F/"elite-initialization"
V=F/"family-frontier/train.json"
DEV=R/"E-0018/data/dev.jsonl"
MOUNT=K/"archive-v1"
BR=K/"runs"
SEED=95002
ARMS=("hist","old","new")
def check(ok,note):
    if not ok:raise ValueError(note)
def guard(event,args):
    if event not in ("open","os.rename","os.mkdir","os.remove","os.rmdir","os.listdir","os.scandir"):return
    for target in args[:2] if event=="os.rename" else args[:1]:
        if not isinstance(target,(str,bytes)):continue
        p=Path(os.path.abspath(os.fsdecode(target)))
        if not p.is_relative_to(D):continue
        key=p.as_posix().lower()+"/"
        if any(s in key for s in ("/maze/datasets/","validation-100","diverse-100","owner-test","/e-0020/","/official/","/validation/","/e-0102/result.json","/e-0102/verification.json","/held/","/probe.json/")):raise PermissionError(key)
        write=event not in ("open","os.listdir","os.scandir") or (event=="open" and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if write and (not p.is_relative_to(K) or (p.is_relative_to(MOUNT) and Path(sys.argv[0]).name!="archive109.py")):raise PermissionError(key)
sys.dont_write_bytecode=True
sys.addaudithook(guard)
sys.path[:0]=[str(F),str(R/"E-0102"),str(G),str(E)]
from generations import bind,put,pack,sha,read,encode,parts,decode,Store
from cuda_profile import profile,fingerprint,require_strict
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def name(p):return p.relative_to(D).as_posix()
def filesame(p,h):
    check(digest(p)==h,name(p))
    return p
def obj(path,raw):
    if path.exists():check(path.read_bytes()==raw,"Conflict "+str(path))
    else:put(path,raw)
    return sha(raw)
def frozen(path):
    import torch
    return torch.load(path,weights_only=True,map_location="cpu")
def mount():
    seal=read(MOUNT/"seal.json")
    return read(filesame(MOUNT/"manifest.json",seal["manifest"]))
line=F/"review-20261216/lineage.json"
W=read(line)["weights"]
def path(k):return D/W[k]["path"]
def teacher(tag,arm):
    return path(tag) if arm=="hist" else I/"frozen"/(tag+"-"+arm)/"65536/weights.pt"
def train_rows():return {r["task_id"]:r for r in read(V)["native"]}
def native_arm(arm):return "new" if arm=="new" else "old"
queue=read(I/"priorities.json")["queue"]
selected={f"L{i:02d}":t for i,t in enumerate(queue,1) if t["tier"]==1}
def setup(gpu=False):
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    import random,torch,numpy as np
    torch.set_num_threads(1)
    if gpu:
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        require_strict(torch)
        check(profile(torch)==read(I/"registration.json")["environment"],"CUDA profile")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if gpu:torch.cuda.manual_seed_all(SEED)
    return torch
def extract(src,symbols,ns):
    import ast
    tree=ast.parse(src)
    sub=[z for z in tree.body if isinstance(z,(ast.FunctionDef,ast.ClassDef)) and z.name in symbols]
    check({n.name for n in sub}==set(symbols),"Symbols "+str(symbols))
    exec(compile(ast.Module(body=sub,type_ignores=[]),"<registered>","exec"),ns)
def source(k):
    m=mount()
    if k in m["code"]:
        with zipfile.ZipFile(MOUNT/"before.zip") as f:raw=f.read("registered/"+k)
        check(sha(raw)==m["code"][k],k)
        return raw.decode("utf8")
    return filesame(F/k,m["files"][name(F/k)]["sha"]).read_text("utf-8-sig")
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
