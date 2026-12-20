"""M-60. Two real redirected children and a synthetic early job with no policy or maps."""
from scope112 import *
import cutlist112,childemit112 as emit,confirmtests112 as mock
import contextlib,subprocess,types
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/redirected-workers'/digest(ENTRY)[:10]
ROOT=BASE/'cohort';REG=BASE/'plan.json'
c=emit.worker;g=c.g;ct=c.ic.ct
SEEDS=('96101','96102')
def logs(seed):return ROOT/(seed+'-2000-01-02T03-04-05.log')
def worker(seed,h):
    require(seed in SEEDS and digest(REG)==h,'registration')
    reg=read(REG);plan=reg['logs']
    require(reg['entry']==digest(ENTRY) and reg['module']==digest(emit.ENTRY),'simulator')
    with patch.object(ct,'ROOTS',ROOT):
        ctx=mock.child_spec(seed)
        ch=emit.Channel(ctx,plan[seed],sys.stdout.buffer)
        root=ROOT/seed/'A'
        def dispatch(action,which,n):
            require((action,which,n)==('one','roots',int(seed)),'job')
            mock.early.original.fresh_only(root,[])
            with mock.f.mock(mock.early,root)as(call,count):
                for tag in ('low5','normal5','B12'):call(root/tag)
                require(count()==300,'synthetic calls')
        module=types.SimpleNamespace(__file__=str(X/'seedguard112.py'),dispatch=dispatch)
        def synthetic(n):
            require(n in ('seedguard112','once112'),'no other jobs')
            return module if n=='seedguard112'else mock.early
        with patch.multiple(g.runner,validate=lambda:ctx['authority'],importlib=types.SimpleNamespace(import_module=synthetic)),(
             g.install(mock.early,ctx,{},emit=ch.send)):
            g.runner.invoke('seedguard112',['one','roots',seed])
        ch.finish()
def refuse(fn,msg):
    try:fn()
    except (ValueError,OSError)as ex:
        require(msg in str(ex),'unrelated refusal '+str(ex))
        return str(ex)[:132]
    raise ValueError('failure expected '+msg)
def stale(mode):
    base=BASE/mode
    base.mkdir()
    with patch.object(ct,'ROOTS',base):
        seed=SEEDS[0];ctx=mock.child_spec(seed);p=base/logs(seed).name
        claims={};lines=[]
        for f in c.names(seed):
            rec=g.owner.document(D/f,dict(folder=name((D/f).parent)),ctx)
            claims.update(rec['claims']);lines.append(b'OWNER50 '+pack(rec)+b'\n')
        report=dict(authority=ctx['authority'],key=ctx['key'],claims=claims)
        save(p,b''.join(lines)+b'INTENTS45 '+pack(report)+b'\n')
        save(base/logs(SEEDS[-1]).name,b'other seed\n')
        plan={s:emit.identity(base/logs(s).name,s)for s in SEEDS}
        emit.roster(plan)
        additional=base/(seed+'-2000-01-02T03-04-06.log')
        data=b'INTENTS45 '+pack(dict(report,claims={}))if mode=='empty-intent'else b'extra text'
        save(additional,data+b'\n')
        old=c.read_all(ctx)
        require(len(old['records'])==(2 if mode=='empty-intent'else 1)and len(old['sources'])==2,'legacy')
        return dict(previous=len(old['records']),files=len(old['sources']),blocked=refuse(lambda:emit.completed(ctx,plan),'extra or missing'))
class Writer:
    def __init__(self,file):self.file=file;self.fail=''
    def fileno(self):return self.file.fileno()
    def flush(self):
        if self.fail=='flush':raise OSError('flush error')
        self.file.flush()
    def write(self,b):
        return self.file.write(b[:-2]if self.fail=='short'else b)
def interrupted(mode):
    directory=BASE/mode
    directory.mkdir()
    seed=SEEDS[0];path=directory/logs(seed).name
    with patch.object(ct,'ROOTS',directory),path.open('xb',buffering=0)as handle:
        spec=mock.child_spec(seed)
        cert=emit.initial(path,seed,handle)
        out=Writer(handle)
        with patch.object(sys,'stdout',types.SimpleNamespace(buffer=out,fileno=out.fileno,flush=out.flush)):
            link=emit.Channel(spec,cert,out)
            tokens=[D/v for v in c.names(seed)]
            def send(i):link.send(tokens[i],dict(folder=name(tokens[i].parent)),spec)
            if mode=='other':return refuse(lambda:emit.Channel(spec,cert,handle),'not process stdout')
            if mode=='wrong-file':
                with (directory/logs(SEEDS[-1]).name).open('xb')as another:
                    return refuse(lambda:emit.identity(path,seed,another.fileno()),'foreign stdout')
            if mode in ('short','flush'):
                out.fail=mode
                why=refuse(lambda:send(0),'partial external' if mode=='short'else'flush error')
                out.fail=''
            elif mode=='fsync':
                with patch.object(os,'fsync',side_effect=OSError('fsync error')):
                    why=refuse(lambda:send(0),'fsync error')
            elif mode in ('seek','truncate'):
                send(0)
                if mode=='truncate':handle.truncate(0)
                handle.seek(0)
                why=refuse(lambda:send(1),'log offset')
            elif mode=='interrupted':
                send(0)
                before=c.read_all(spec)
                require(set(before['owners'])=={name(tokens[0])},'missing external record')
                why=refuse(lambda:g.preflight(mock.early,spec,set(),{v:[]for v in spec['targets']},
                           evidence=before['owners']),'external evidence')
            else:raise ValueError('unsupported fault')
            for tok in tokens:g.owner.absence(tok)
            require(len(link.done)==int(mode in ('seek','truncate','interrupted')),'after partial write')
            return why
def parent():
    require(not BASE.exists(),'already tested')
    ROOT.mkdir(parents=True)
    older={k:stale(k)for k in ('empty-intent','text-only')}
    faults={k:interrupted(k)for k in ('other','wrong-file','short','flush','fsync','seek','truncate','interrupted')}
    with patch.object(ct,'ROOTS',ROOT),contextlib.ExitStack()as stack:
        handles={seed:stack.enter_context(logs(seed).open('xb'))for seed in SEEDS}
        plan={seed:emit.initial(logs(seed),seed,f)for seed,f in handles.items()}
        emit.roster(plan)
        key=save(REG,dict(entry=digest(ENTRY),module=digest(emit.ENTRY),logs=plan))
        jobs={};codes={}
        try:
            for seed in SEEDS:
                args=[sys.executable,'-B','-u','-X','utf8',str(ENTRY),'synthetic',seed,key]
                jobs[seed]=subprocess.Popen(args,stdout=handles[seed],stderr=subprocess.STDOUT)
        finally:
            for seed,job in jobs.items():codes[seed]=job.wait()
        require(codes=={seed:0 for seed in SEEDS},str(codes))
        evidence={}
        for seed in SEEDS:
            ctx=mock.child_spec(seed)
            seen=emit.completed(ctx,plan)
            values=g.preflight(mock.early,ctx,set(),{v:[]for v in ctx['targets']},evidence=seen['owners'])
            require(len(values)==3 and values==seen['records'][0][1]['claims'],'missing assignments')
            evidence[seed]=dict(hash=digest(logs(seed)),claims=values)
        require(digest(REG)==key,'schedule drift')
        return dict(entry=digest(ENTRY),source=digest(emit.ENTRY),plan=key,synthetic=evidence,extra=older,negatives=faults,exit=codes)
if __name__=='__main__':
    args=sys.argv[1:]
    if not args:print(name(BASE),save(BASE/'verified.json',parent()))
    else:
        require(len(args)==3 and args[0]=='synthetic','test command')
        worker(args[1],args[2])
