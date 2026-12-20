"""Fail closed on known non-training panels. Whitelist input files in each runner in addition."""
import os,sys,hashlib,json,re,datetime
from pathlib import Path
X=Path(__file__).resolve().parent
R=X.parent; D=R.parent
def e(i):return R/f"E-{i:04d}"
F=e(103); A=X/'archive-v1'
DENY=('/maze/datasets/','validation-100','diverse-100','owner-test','/e-0020/','/official/','/validation/','/e-0102/result.json/','/e-0102/verification.json/','/held/','/stage/','/probe/','/val/','/probe.json/','/validation.json/','diverse-maps','/stages/','/stage.jsonl/','/stage.json/','/frontier-probe.json/','/official-sources/','/test/','/tests-data/','/closed/','/holdout/','/test-100/','/val.jsonl/','/heldout.json/','/validation.jsonl/','/tests/fixtures/','/private/','/heldout/')
def permitted(p):
    s=p.as_posix().lower()+'/'
    return p.is_relative_to(D) and not any(q in s for q in DENY)
def guard(event,args):
    if event not in ('open','os.rename','os.mkdir','os.remove','os.rmdir','os.listdir','os.scandir','os.link','os.symlink','os.chdir'):return
    for target in args[:2] if event in ('os.rename','os.link','os.symlink') else args[:1]:
        if not isinstance(target,(str,bytes)):continue
        p=Path(os.path.abspath(os.fsdecode(target)))
        if not p.is_relative_to(D):continue
        write=event not in ('open','os.listdir','os.scandir','os.chdir') or (event=='open' and args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if not permitted(p) or (write and (not p.is_relative_to(X) or (p.is_relative_to(A) and (A/'seal.json').exists()))):raise PermissionError(p)
sys.dont_write_bytecode=True
sys.addaudithook(guard)
def require(cond,note):
    if not cond: raise ValueError(note)
def read(p):return json.loads(p.read_bytes())
def pack(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def name(p):return p.relative_to(D).as_posix()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def save(p,x):
    data=pack(x) if not isinstance(x,bytes) else x
    if p.is_file():require(p.read_bytes()==data, str(p)+' conflict')
    else:
        import uuid
        p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_name(uuid.uuid4().hex+'.part')
        with tmp.open('xb') as f:
            f.write(data);f.flush();os.fsync(f.fileno())
        tmp.rename(p)
    return sha(data)
