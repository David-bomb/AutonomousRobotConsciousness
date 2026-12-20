"""M-37. Bind only the two exact registrations to the unique suffix course.
Do not add an I/O exception. Read-window evidence remains separate from the registration inventory.
"""
from scope112 import *
import cutlist112
import turnread112 as route,suffixaccept112 as calibration
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/suffix-declarations'/digest(ENTRY)[:10];SCOPE=BASE/'control.json'
flow=route.flow;P=flow.pre
OWNER='supply/suffix';SENDER='suffix-balanced'
OLD=route.ACCESS/'5b7b2941d855feb4.json'
PREV='5b7b2941d855feb4e724836790fa32fbeb5b75b2de0a11069b652792a1335525'
SINGLE=name(X/SENDER/'registration.json');SIGNED=name(X/SENDER/'verified.json')
BOUND={SINGLE:'49f949fc46c12ef5dc1772a5160b1cc697b380f6ee217720619bd97daf5f188b',
       SIGNED:'9a0f31e75db0cb4d9161e51efba9bb1310b08a8f7ddfe621f149f9b5766e9cb2'}
HOLDER='d13a696c9d151e54810fc48a40286c201c1f9e21f9f50f2d2873a4b857efc85b'
def exact(worker,source,k,h):
    require(worker==OWNER and source==HOLDER,'wrong consumer or generation')
    require(k in BOUND and BOUND[k]==h,'changed binding')
    require(digest(D/k)==h and digest(X/worker/'registration.json')==source,'on-disk change')
    return 'diagnostic-quota'
def approval():
    require(digest(route.ENTRY)=='b5cd32a6751625e8e15be8712b2c7abd6d0e2b1b0dd087ada3eb0cda85b1defb'and
        digest(OLD)==PREV and route.ROOT.name=='native-rotation','first refusal')
    base=X/OWNER;source=read(base/'registration.json')
    require(digest(base/'registration.json')==read(base/'verified.json')['registration']==HOLDER,'consumer')
    mode=source['spec']
    require(mode['diagnostic']and not mode['original_quota_eligible']and mode['kind']=='suffix','quota')
    terms=read(D/SINGLE)['spec'];proof=read(D/SIGNED)
    require(proof['registration']==BOUND[SINGLE] and terms['diagnostic'] and not terms['original_quota_eligible'],'upstream')
    require(all(source['source'][k]==h==digest(D/k) for k,h in BOUND.items()),'hash')
    require(calibration.authorization()==mode['permitted_bands']==[8,16,32]and
        digest(calibration.SUITE)==mode['eligibility']==source['source'][name(calibration.SUITE)],'eligibility')
    for s in 'AB':
        p=X/SENDER
        require(digest(p/s/'data.z')==proof['encoded']and digest(p/s/'done.json')==digest(p/'sync'/s/'complete.json')==BOUND[SIGNED],'proven data')
    return dict(check=digest(ENTRY),baseline=digest(OLD),owner=OWNER,signature=HOLDER,inputs=BOUND,rule=digest(calibration.SUITE),
       modules={name(p):digest(p)for p in (route.ENTRY,Path(flow.__file__),Path(P.__file__),Path(calibration.__file__),Path(cutlist112.__file__))})
def evidence(path,target):
    data=read(path);nodes=data['nodes']
    require(path.parent==route.ACCESS and path.stem==digest(path)[:16]and data['check']==digest(Path(flow.br.__file__))and
        target in data['endpoints']and nodes[target]['complete']and OWNER in nodes and SENDER in nodes,'graph')
    if target==route.ROOT.name:require(digest(path)==PREV,'changed data graph')
    declarations={};files={};records={};calls=0
    for worker,node in nodes.items():
        flow.proof.approved(worker)
        p=D/node['file'];require(digest(p)==node['hash'],'worker')
        obs=read(p);f=X/worker/'registration.json'
        require(digest(f)==obs['registration'] and not obs['archive_inputs']and node['complete'],'material '+worker)
        header=read(f)
        for field in {'early':('code','data'),'ppo':('code','inputs')}.get(worker,('source',)):
            for k,h in header[field].items():
                calls+=1
                require(files.setdefault(k,h)==h,'two versions')
                try:flow.declared(k)
                except ValueError as ex:
                    require(str(ex)=='unreviewed registration input '+k,'other refusal')
                    exact(worker,obs['registration'],k,h)
                    require(k not in declarations,'second consumer')
                    declarations[k]=dict(worker=worker,sha256=h,refusal=str(ex))
        if worker==OWNER:records=obs['external']
    require(set(declarations)==set(BOUND) and records[SINGLE]==dict(A=BOUND[SINGLE],B=BOUND[SINGLE]) and SIGNED not in records,'capture vs declaration')
    door=name(X/SENDER)
    for s in 'AB':
        require(records[door+'/'+s+'/done.json']=={s:BOUND[SIGNED]}and
            records[door+'/'+s+'/data.z']=={s:read(D/SIGNED)['encoded']},'arm-bound payload')
        require(records[door+'/sync/'+s+'/complete.json']==dict(A=BOUND[SIGNED],B=BOUND[SIGNED]),'paired payload')
    return dict(report=digest(path),nodes=len(nodes),declarations=calls,unique=len(files),exceptions=declarations,
                observed={k:v for k,v in records.items()if k.startswith(door+'/')},paths=sha(pack(files)))
def test():
    a=approval();previous=evidence(OLD,'native-rotation')
    failed=[]
    for n,h in BOUND.items():
        for w,f,p,q in [('native-rotation',HOLDER,n,h),('supply/Suffix',HOLDER,n,h),(OWNER,'0'*64,n,h),(OWNER,HOLDER,n,'1'*64),
                 (OWNER,HOLDER,n.upper(),h),(OWNER,HOLDER,n+'.bak',h),(OWNER,HOLDER,n.replace('/suffix-balanced/','/suffix-balanced/../suffix-balanced/'),h),
                 (OWNER,HOLDER,n.replace('/suffix-balanced/','/suffix/'),h),(OWNER,HOLDER,n.rsplit('/',1)[0]+'/A/data.z',h),
                 (OWNER,HOLDER,n,BOUND[SIGNED if n==SINGLE else SINGLE])]:
            try:exact(w,f,p,q)
            except ValueError as err:failed.append([w,f,p,q,str(err)])
            else:raise ValueError('extra scope')
    require(len(failed)==20,'faults')
    doc=dict(binding=a,first=previous,negative=failed,limit='Declaration only. No new training reader, no raw archive input.')
    print(name(SCOPE),save(SCOPE,doc),previous['nodes'],previous['declarations'],previous['unique'],len(failed),flush=True)
def run(target):
    test()
    require(target in ('native-rotation','students/S38','late/M1'),'endpoint')
    eligible=read(SCOPE);original=P.verify
    checked={}
    def examine(k):
        require(k==target and P.br.OUT==route.ACCESS,'wrong graph collector')
        available=[(p,read(p))for p in P.br.OUT.glob('????????????????.json')if P.re.fullmatch('[a-f0-9]{16}',p.stem)]
        path,data=max([(p,r)for p,r in available if k in r['endpoints'] and r['nodes'][k]['complete']],key=lambda v:(len(v[1]['nodes']),v[0].stem))
        obs=evidence(path,k)
        require(obs['exceptions']==eligible['first']['exceptions']and obs['observed']==eligible['first']['observed'],'changed ownership')
        prior=P.classify;accepted=[]
        def classify(n):
            if n not in BOUND:return prior(n)
            accepted.append(n);return exact(obs['exceptions'][n]['worker'],HOLDER,n,BOUND[n])
        with patch.object(P,'classify',classify):original(k)
        require(sorted(accepted)==sorted(BOUND) and evidence(path,k)==obs,'unexpected scope')
        checked.update(obs)
    with patch.object(P,'verify',examine):route.run('teacher'if target==route.ROOT.name else target)
    data=route.ACCESS/'registrations'/target/'verified.json';q=read(data)
    require(q['graph']==checked['report'] and q['unique'].get('diagnostic-quota')==2,'missing registrations')
    record=dict(code=digest(ENTRY),test=digest(SCOPE),source=checked,contract=digest(data),read_log=digest(route.ACCESS/target/'verified.json'))
    print(name(BASE),target,save(BASE/target/'verified.json',record))
if __name__=='__main__':
    if sys.argv[1]=='control':test()
    else:run(sys.argv[1])
