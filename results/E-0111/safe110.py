"""Only released train material and E-0018 dev. Unique writes in E-0110."""
import sys,os,hashlib,json,zipfile,io
from pathlib import Path
X=Path(__file__).resolve().parent
Z=X.parent/"E-0110"
R=Z.parent
K=R/"E-0109"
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
MOUNT=Z/"archive-v1"
BR=X/"runs"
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
        if any(s in key for s in ("/maze/datasets/","validation-100","diverse-100","owner-test","/e-0020/","/official/","/validation/","/e-0102/result.json","/e-0102/verification.json","/held/","/stage/","/probe/","/val/","/probe.json/","/validation.json/","diverse-maps","/stages/")):raise PermissionError(key)
        write=event not in ("open","os.listdir","os.scandir") or (event=="open" and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if write and (not p.is_relative_to(X) or p.is_relative_to(X/"archive-v1")):raise PermissionError(key)
sys.dont_write_bytecode=True
sys.addaudithook(guard)
sys.path[:0]=[str(X),str(Z),str(F),str(R/"E-0102"),str(G),str(E)]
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
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines()]
w=path
d=lambda k:path(k).parent
nodes=[]
tag='M1'
while tag!='S38':
 nodes.insert(0,tag);tag=W[tag]['parent']
def online(k):return 'runs/' in W[k]['path']
offline=[k for k in nodes if not online(k)]
def root(k):
 p=d(k).parent
 return p.parent.parent if p.name=='warm' else p
nodes.insert(nodes.index('E50'),'U46')
offline=[k for k in nodes if not online(k)]
def driver(k):return F/W[k]['driver']
def register(k):return D/W[k]['reference']

def thresholds(k):
 if online(k):return [x[0] for x in W[k]['track']]
 return sorted(int(p.name) for p in d(k).parent.iterdir() if p.name.isdigit() and int(p.name)<=W[k]['budget'])
def seed(k):return 95007 if k=='R45' else SEED
def source(k):
 m=mount()
 if k in m['code']:
  return filesame(MOUNT/'registered'/k,m['code'][k]).read_text('utf-8-sig')
 return filesame(F/k,m['files'][name(F/k)]['sha']).read_text('utf-8-sig')
def orig(k,b):
 return d(k).parent/str(b)
def output(k,a,b=None):
 return X/'frozen'/(k+'-'+a)/str(b if b is not None else thresholds(k)[-1])
def donor(k,a):
 if a=='hist':return filesame(w(k),W[k]['sha256'])
 base=K if k=='S38' else Z
 label=k+'-'+a
 b=str(thresholds(k)[-1])
 return filesame(base/'frozen'/label/b/'weights.pt',read(base/'runs'/label/'closed.json')['points'][b]['weights'])
def oldfile(p):
 return filesame(p,mount()['files'][name(p)]['sha'])

seal111=filesame(X/'archive-v1/seal.json',digest(X/'archive-v1/seal.json'))
check(read(seal111)['archive']=='e4b5042073377adb809b630876968ebed1ac1d5d38d246cb00c43bb8b2a07358','Archive')
pre=read(filesame(X/'archive-v1/manifest.json',read(seal111)['manifest']))
def prior(p):return filesame(p,pre['files'][name(p)]['sha'])
def code111(*keys):return {k:digest(X/k) for k in ('safe110.py','fit110.py','online110.py','align110.py','plan.json',*keys)}
