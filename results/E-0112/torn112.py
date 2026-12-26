"""H-02. Fault injection on disposable local copies of each actual protocol. No changes to original generations."""
from phasefit112 import *
import tempfile
BASE_TORN=X/'checks/recovery'/digest(Path(__file__))[:10]
def trials():
    return dict(early=X/'early/A/B06',groups=X/'checks/group/cut',
        pooled=X/'checks/late-config/e2ad43cef7/R45/hist/R45-1024',regular=X/'checks/late-fit/3065b31726/W45/hist/W45-128',
        masked=X/'checks/start-fit/65cfc4f07a/hist/T46-128',transform=X/'checks/shapes/880aa006f1/W48/hist/W48-0',
        teacher=X/'checks/teacher-fit/61503392f2/hist/U46-64')
def verified(folder,ident,required=True):
    return obtain(folder,ident,required) if ident.get('codec')=='zlib' else load(folder,ident,required)
def fails(run):
    try:run()
    except (ValueError,FileNotFoundError) as e:
        return type(e).__name__
    raise RuntimeError('wrong state accepted')
def temporary_write(d,parts):
    p=d/'gen-local'
    for k,data in parts.items():save(p/k,data)
def case(kind,source):
    root=BASE_TORN/kind
    t=read(source/'contract.json');m,st,tape,info=verified(source,t)
    g,=[q for q in source.glob('gen-*') if (q/'COMMIT').is_file() and read(q/'receipt.json')==m]
    data={n:(g/n).read_bytes() for n in ('receipt.json','state.pt','tape.bin','extra.json','COMMIT')}
    reg=pin(root,dict(kind=kind,inputs=name(source),scope='temporary copies only',source=receipt(m),
           tests=['interruption','wrong identity','torn component','full and partial','ambiguous generation','clean restart']),
           [Path(__file__),X/'engine112.py',X/'bridge112.py',source/'contract.json',*[g/n for n in data]])
    findings={}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        base=Path(tmp)
        # Publication killed at each individual write. Completed COMMIT must be readable even if reporting was interrupted.
        for n in data:
            dst=base/('during-'+n)
            try:
                with codec():publish(dst,t,st,data['tape.bin'],info,interrupt=n)
            except InterruptedError as ex:require(str(ex)==n,'wrong fault')
            else:raise ValueError('publication unexpectedly completed')
            if n=='COMMIT':
                recovered=verified(dst,t)
                require(fingerprint(recovered[1])==fingerprint(st) and recovered[2]==tape and receipt(recovered[0])==receipt(m),'committed interruption')
                findings[n]='restored'
            else:
                require(verified(dst,t,False) is None,'uncommitted')
                findings[n]=fails(lambda:verified(dst,t))
        clean=base/'clean';temporary_write(clean,data)
        for key,v in [('registration','wrong'),('branch','foreign'),('parent','other'),('budget',t['budget']+1),('unit','different')]:
            findings['wrong_'+key]=fails(lambda:verified(clean,{**t,key:v}))
        for key in ('tape.bin','state.pt','receipt.json','COMMIT','extra.json'):
            bad=base/('broken-'+key);temporary_write(bad,{**data,key:data[key][:-1]})
            findings['truncated_'+key]=fails(lambda:verified(bad,t))
        # Also reserialize the replaced component so the outer file checksum is internally readable.
        # The original component ledger must independently reject the substituted value.
        for key in sorted(STATE):
            bad=base/('other-'+key)
            c=dict(st);c[key]=dict(other=[key])
            new=storage.encode(c)
            ledger=pack(dict(m,state=sha(new)))
            temporary_write(bad,{**data,'state.pt':new,'receipt.json':ledger,'COMMIT':sha(ledger).encode()})
            findings['foreign_'+key]=fails(lambda:verified(bad,t))
            try:load_one(bad/'gen-local',t)
            except ValueError as ex:require(str(ex)=='component digest','rejection layer')
            else:raise ValueError(key)
        # A partial successor is invisible. A missing exact target cannot borrow even a fully valid other budget.
        save(clean/'gen-partial'/'state.pt',data['state.pt'][:1024])
        require(verified(clean,t)[0]==m,'partial successor')
        findings['rollback']='same validated parent'
        future=dict(t,budget=t['budget']+1)
        require(verified(clean,future,False) is None,'silent fallback')
        findings['unavailable']=fails(lambda:verified(clean,future))
        for k,b in data.items():save(clean/'gen-ambiguous'/k,b)
        findings['duplicate']=fails(lambda:verified(clean,t))
    require(all((g/n).read_bytes()==v for n,v in data.items()),'original changed')
    after=verified(source,t)
    require(fingerprint(after[1])==fingerprint(st) and receipt(after[0])==receipt(m) and after[2]==tape,'original')
    report=dict(registration=reg,proof=receipt(m),unit=t['unit'],budget=t['budget'],cases=findings,unchanged=True)
    save(root/'verified.json',report);print(utc(),kind,len(findings),m['semantic'],flush=True)
    return report
if __name__=='__main__':
    cpu_only();allruns=trials();keys=list(allruns) if sys.argv[1]=='all' else sys.argv[1].split(',')
    proof={kind:case(kind,allruns[kind]) for kind in keys}
    if set(keys)==set(allruns):save(BASE_TORN/'verified.json',dict(series=proof,total=sum(len(v['cases']) for v in proof.values())))
