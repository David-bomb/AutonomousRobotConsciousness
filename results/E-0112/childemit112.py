"""M-50 and M-60. First attempts only. Bind the only authorized regular stdout log before evaluation."""
from scope112 import *
import cutlist112,childlogs112 as worker
import stat
g=worker.g
ENTRY=Path(__file__)
def identity(path,seed,fd=None):
    require(seed in ('96101','96102')and path.parent==worker.ic.ct.ROOTS and
            re.fullmatch(seed+r'-\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d\.log',path.name),'wrong log name')
    require(g.owner.present(path),'log disappeared')
    at=path.stat()
    require(stat.S_ISREG(at.st_mode)and at.st_ino>0 and at.st_nlink==1,'aliased log')
    if fd is not None:
        opened=os.fstat(fd)
        require(stat.S_ISREG(opened.st_mode)and os.path.samestat(opened,at),'foreign stdout')
    return dict(seed=seed,path=name(path),dev=at.st_dev,inode=at.st_ino)
def initial(path,seed,file):
    cert=identity(path,seed,file.fileno())
    require(file.tell()==path.stat().st_size==0,'nonempty child file')
    return cert
def roster(plan):
    require(set(plan)=={'96101','96102'},'two processes required')
    roots=worker.ic.ct.ROOTS
    expected=set()
    for seed,record in sorted(plan.items()):
        path=D/record['path']
        require(record==identity(path,seed),'scheduled file changed')
        expected.add(path)
    require(len(expected)==2 and len({(v['dev'],v['inode'])for v in plan.values()})==2,'duplicate logs')
    found={p for p in roots.iterdir()if p.name.lower().endswith('.log')}
    require(found==expected,'extra or missing log')
def completed(ctx,plan):
    roster(plan)
    seed=worker.seed_key(ctx);dest=D/plan[seed]['path']
    snap=worker.read_all(ctx)
    ordered=worker.names(seed)
    require(list(snap['owners'])==ordered and set(snap['sources'])=={name(dest)} and
            set(snap['where'].values())=={dest}and len(snap['records'])==1,'incomplete worker')
    path,item=snap['records'][0]
    require(path==dest and set(item['claims'])==ctx['targets']==set(ordered),'wrong final claims')
    expected=[b'OWNER50 '+pack(snap['owners'][token])for token in ordered]+[b'INTENTS45 '+pack(item)]
    data=dest.read_bytes()
    require(sha(data)==snap['sources'][name(dest)]and data.endswith(b'\n')and
            [r for r in data.splitlines()if b'OWNER50'in r or b'INTENTS45'in r]==expected and
            data.splitlines()[-1]==expected[-1],'last line or record order')
    for tok in ordered:
        p=D/tok;request=g.owner.validate(p,ctx)
        require(g.owner.document(p,request,ctx)==snap['owners'][tok] and digest(p)==item['claims'][tok],'local owner')
    roster(plan)
    return snap
class Channel:
    def __init__(self,ctx,cert,raw):
        self.ctx=ctx
        self.key=worker.seed_key(ctx)
        self.cert=cert;self.raw=raw;self.fd=raw.fileno()
        self.order=worker.names(self.key);self.done=[]
        self.floor=0
        require(ctx['targets']==set(self.order),'wrong targets')
        self.check()
    def check(self):
        require(self.raw is sys.stdout.buffer and self.fd==sys.stdout.fileno(),'not process stdout')
        sys.stdout.flush()
        require(self.raw.fileno()==self.fd and self.cert==identity(D/self.cert['path'],self.key,self.fd),'log identity')
        offset=os.lseek(self.fd,0,os.SEEK_CUR)
        require(offset==os.fstat(self.fd).st_size and offset>=self.floor,'log offset or truncation')
        self.floor=offset
        return offset
    def send(self,p,request,ctx):
        start=self.check()
        require(ctx is self.ctx and len(self.done)<3 and name(p)==self.order[len(self.done)]and
                request['folder']==name(p.parent),'foreign worker or order')
        line=b'OWNER50 '+pack(g.owner.document(p,request,ctx))+b'\n'
        self.raw.flush()
        require(self.raw.write(line)==len(line),'partial external record')
        require(self.sync()==start+len(line),'unexpected byte count')
        self.done.append(name(p))
    def sync(self):
        self.raw.flush()
        os.fsync(self.fd)
        return self.check()
    def finish(self):
        require(self.done==self.order,'missing reservations')
        previous=self.floor
        require(self.sync()>previous,'missing final report')
