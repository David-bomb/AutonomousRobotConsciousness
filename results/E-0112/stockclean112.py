"""H-29. Historical controls only. Obtain actor order from the four registered identities.
Keep the old registration and every old result read-only. No mixed reports, even to obtain names.
"""
from scope112 import *
from unittest.mock import patch
import ast,collections
HERE=Path(__file__)
OUT=X/'checks/clean-stock'/digest(HERE)[:10]
ORDER=['leader34','candidate1','candidate2','candidate3']
TARGET=F/'service-specialists/registration.json'
BANNED=('service-specialists/result.json','orientation37-sources/result.json','service-avoidance/result.json',
    'series-service-coverage/result.json','service-source-transfer/screen.json',
    'service-source-transfer/complete.json','service-source-transfer/result.json')
def blocked(p):
    parts=p.relative_to(D).as_posix().lower().split('/')
    return any(p.as_posix().lower().endswith('/'+q)for q in BANNED) or any(w in parts for w in
        ('test','held','validation','stage','official','holdout','probe','private','val','heldout','service-hard','service-safe','held-native'))
observed=set()
def observe(event,args):
    if event=='open' and isinstance(args[0],(bytes,str)):
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if not p.is_relative_to(D):return
        if blocked(p):raise PermissionError('unnecessary external summary')
        if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
            require(p.is_relative_to(OUT),'read-only previous evidence '+name(p))
        elif not p.is_relative_to(OUT)and p.suffix.lower() not in ('.pyc','.dll','.pyd','.py')and not p.is_relative_to(D/'venv'):
            observed.add(name(p))
def controls():
    # Pure path checks. No probe opens an actual unauthorized file.
    for n in list(BANNED)+[t.upper() for t in BANNED]:
        try:observe('open',(str(F/n),'rb',os.O_RDONLY))
        except PermissionError:pass
        else:raise ValueError('unprotected '+n)
    require(not blocked(TARGET)and not blocked(F/'service-specialists/leader34/train/0000.json'),'positive')
    return 2*len(BANNED)
checks=controls();sys.addaudithook(observe)
import stock112 as original
def clean_files():
    refs=original.legacy_source_ids()['files']
    def checked(f):
        require(not blocked(f) and digest(f)==refs[name(f)],'unbound training input')
        return read(f)
    for k in original.AUXILIARY:
        for t,v in checked(F/k)['best'].items():yield t,None,v.get('record',v),k,t
    for t,h in checked(F/'achieved-prefix-release/result.json')['files'].items():
        f=F/'achieved-prefix-release/cases'/(t+'.json')
        require(digest(f)==h,'release hash')
        for i,r in checked(f)['native_records'].items():yield t,None,r,'release',[t,i]
    registry=read(TARGET)['actors']
    require(list(registry)==ORDER and digest(TARGET)==read(A/'manifest.json')['files'][name(TARGET)]['sha256'],'registered order')
    signed=read(X/'checks/panels'/digest(X/'panels112.py')[:10]/'registration.json')['spec']['parents']
    require(signed=={k:v['weights'] for k,v in registry.items()},'identities')
    root=F/'service-specialists'
    for key in ORDER:
        for offset in range(0,960,20):
            f=root/key/'train'/(format(offset,'04d')+'.json')
            batch=checked(f)
            require(len(batch)==20,'train batch')
            for r in batch:yield None,r['name'],r,'greedy-'+key,f.relative_to(F).as_posix()
    filenames=sorted(D/k for k in refs if '/service-source-transfer/candidates/' in k and Path(k).parent.name in ('fit','selection'))
    require(len(filenames)==36,'fit and selection')
    for f in filenames:
        for r in checked(f):yield None,r['name'],r,'mixture',f.relative_to(F).as_posix()
def evidence():
    src=Path(original.__file__);tree=ast.parse(src.read_text('utf-8'))
    m,=[fn for fn in tree.body if getattr(fn,'name',None)=='mission_files']
    targets=[v for v in ast.walk(m)if isinstance(v,ast.For) and 'specialists/result.json' in ast.unparse(v.iter)]
    require(len(targets)==1 and ast.unparse(targets[0].iter).endswith("['summaries']")and
            ast.unparse(targets[0].target)=='x','prior rule')
    return dict(producer=digest(F/'service_specialists.py'),former=digest(src),use=ast.unparse(targets[0].iter),
                replacement=name(TARGET),registration=digest(TARGET),order=ORDER)
def main(mode):
    if mode=='stock':module=original;expected=original.stock_proof();method=original.measure
    elif mode=='long':
        import longimpact112 as module
        expected=module.ROOT_EFFECT/'verified.json';method=module.evaluate
    elif mode=='road':
        import roadimpact112 as module
        expected=module.ROOT_EFFECT/'verified.json';method=module.historical
    elif mode=='quota':
        import quotaeffect112 as module
        expected=module.OLD/'verified.json';method=module.old
    else:raise ValueError('unknown control')
    previous=digest(expected)
    spec=dict(source=digest(HERE),module=digest(Path(module.__file__)),arch=digest(A/'seal.json'),
              old=previous,outcome=name(expected),block=BANNED,controls=checks,**evidence())
    place=OUT/mode
    reg=save(place/'registration.json',spec)
    counter=collections.Counter()
    def forwarded():
        for t,n,r,k,q in clean_files():
            counter[k]+=1
            yield t,n,r,k,q
    writes={}
    def identical(dest,value):
        require(not blocked(dest) and dest.is_relative_to(X),'prior target')
        h=sha(value if isinstance(value,bytes)else pack(value))
        require(h==digest(dest),'changed output '+name(dest))
        writes[name(dest)]=h
        return h
    with patch.object(module,'mission_files',forwarded),patch.object(module,'save',identical):method()
    require(writes[name(expected)]==previous and counter['mixture']==720 and
            all(counter['greedy-'+k]==960 for k in ORDER),'incomplete')
    require(all(not blocked(D/n)for n in observed)and name(TARGET)in observed,'unnecessary report')
    verified=dict(registration=reg,recomputed=writes,training_records=counter,observed=save(place/'reads.json',sorted(observed)),
                  limit='Original controls obtained a name list from a mixed aggregate. The same results have now been reconstructed without that file. No external metrics were used for ranking.')
    save(place/'verified.json',verified)
    print(name(place),previous,len(observed),dict(counter),flush=True)
if __name__=='__main__':main(sys.argv[1])
