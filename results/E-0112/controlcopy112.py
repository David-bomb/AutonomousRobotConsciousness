"""L-06. Supplemental physical copy of new diagnostic states and receipts.
No training imports, no fallback to evaluation, no discovery of legacy files.
"""
from scope112 import *
import cutlist112
import freshcopy112 as disk
import progresscopy112 as prev
import shutil
HERE=Path(__file__)
C=prev.C
BASE=C/'final-controls'/digest(HERE)[:10]
DATA=BASE/'files'
LOCK=C/'dispersion-safety/5192d8ef34'
LEDGER=C/'seed-ledger/ef45975a5d'
SEED=C/'dispersion/fcd9cbfbda'
FOLD=C/'fold-transfer/f8ba217236'
CODE=C/'code-after-m1/ecc08a592e'
EXACT={F/'axisstart49/east128/0/weights.pt',F/'service-diagnosis-dev-20261215/required-dev.csv'}
STEPS=['local','orders','roots','complete']
def bind(t,h,out):
    if t not in EXACT:
        disk.add(t,out,h)
        return
    require(permitted(t)and not cutlist112.forbidden(t) and t.resolve(strict=True)==t and
            not t.is_symlink() and digest(t)==h,'specific input')
    row=dict(bytes=t.stat().st_size,sha256=h)
    require(out.setdefault(t,row)==row,'inconsistent release')
def evidence(scope):
    n=STEPS.index(scope)
    out={}
    guard=read(LOCK/'registration.json')
    disk.add(LOCK/'registration.json',out,'ff93a66fbb13bc77dd175f8439d8b95687d3139add58581fb08bf944f20e7230')
    disk.add(LOCK/'plan.json',out,guard['plan'])
    for f,h in read(LOCK/'plan.json')['sources'].items():bind(D/f,h,out)
    for f in [HERE,disk.ENTRY,prev.HERE,Path(cutlist112.__file__),X/'scope112.py',A/'seal.json',disk.BASE/'M1.json',
              X/'claimtrack112.py',X/'exclusive112.py',X/'claim112.py',X/'postclosure112.py']:
        disk.add(f,out)
    scopes=[('local',SEED/'local',40)]
    if n>=2:scopes.append(('roots',SEED/'roots',28))
    if n==3:scopes.append(('cut',C/'seed-boundaries/d33b83d203',4))
    claims={}
    def own(key):
        p=prev.LABEL/(key+'.json');disk.add(p,out)
        t=read(p)
        require(len(t['claims'])==t['count']>0 and t['script']==digest(X/'claimtrack112.py'),'claims')
        for s,h in t['sources'].items():disk.add(D/s,out,h)
        for f,v in t['claims'].items():
            src=D/f;d=src.parent
            require(src in out,'not in target scope')
            disk.add(src,out,v['marker'])
            disk.add(d/'dev.json',out,v['tape'])
            disk.add(d/('dev-published.json' if src.name=='dev-start.json'else'evaluation-proof.json'),out,v['release'])
            require(v['actor']==read(d/'score.json')['weights'],'different weights')
        claims[key]=t['count']
        return set(t['claims'])
    for key,p,count in scopes:
        reg=p/'registration.json';disk.add(reg,out,guard['participants'][name(p)])
        for src,h in read(reg)['source'].items():bind(D/src,h,out)
        proof=LOCK/(key+'.json');table=LEDGER/(key+'.json')
        disk.add(proof,out);disk.add(table,out)
        require(read(table)['guard']==digest(proof),'seed ledger')
        data=read(proof)
        disk.add(p/'verified.json',out,data['summary'])
        disk.files(p,out)
        require(own(key)=={k+'/dev-start.json' for k in data['measurements']}and claims[key]==count,'evaluation coverage')
    if n:
        for i in range(1,n+1):disk.add(CODE/(STEPS[i]+'.json'),out)
        for f in [prev.BASE/'3.json',prev.BASE/'verified.json',prev.ORD/'registration.json',prev.ORD/'verified.json',
                  C/'label-effects/9c50c322a8/matched.json',prev.STAGES/'verified.json',FOLD/'verified.json',
                  C/'detour-deadlines/1f06861f39/complete.json',C/'detour-interpretation/f93c70114c/complete.json']:
            disk.add(f,out)
        disk.add(prev.ORD/'effects.json',out,read(prev.ORD/'verified.json')['comparisons'])
        require(digest(prev.BASE/'3.json')==read(prev.BASE/'verified.json')['manifest'],'previous supplement')
        for i in range(4,9):
            key=str(i);p=prev.ORD/('input-'+key);disk.files(p,out)
            plan=read(prev.ORD/'registration.json')['spec']['plan'][i]
            r=read(p/'verified.json')
            require(r['registration']==digest(p/'registration.json')and
                    read(p/'registration.json')['spec']['plan']==plan and set(r['rows'])==set(plan['remaining']),'plan')
            for k,h in r['rows'].items():disk.add(p/k/'verified.json',out,h)
            require(own(key)=={name(p/k/'evaluation-start.json') for k in r['rows']},'ordered experiment')
            for root in [prev.COST,prev.STAGES,FOLD]:disk.add(root/(key+'.json'),out)
    if n==3:
        for f in (LEDGER/'verified.json',LEDGER/'report.md',prev.LABEL/'verified.json'):disk.add(f,out)
        receipt=read(prev.LABEL/'verified.json')
        joined=read(prev.BASE/'3.json')['claims']|claims
        require({k:v['count']for k,v in receipt['records'].items()}==joined and
                receipt['overall']==sum(joined.values()),'assignment scope')
    actors={}
    for f in sorted(out):
        if f.name!='state.pt' or not f.is_relative_to(X):continue
        parent=f.parent;doc=read(parent/'receipt.json')
        require(parent.name.startswith('gen-') and (parent/'COMMIT').read_text('ascii')==digest(parent/'receipt.json')
                and read(parent.parent/'contract.json')==doc['identity'],'generation '+name(f))
        for part,file in [('state','state.pt'),('tape','tape.bin'),('extra','extra.json')]:
            require(out[parent/file]['sha256']==doc[part],'payload '+name(f))
        actors[name(parent)]=dict(key=doc['semantic'],parent=doc['identity']['parent'],weights=doc['weights'],
                parts=doc['parts'],budget=doc['end'],receipt=digest(parent/'receipt.json'))
    require(len(actors)>=40,'absent states')
    objects={v['sha256']:v['bytes']for v in out.values()}
    return dict(stage=scope,script=digest(HERE),claims=claims,actors=actors,states=len(actors),
        files={name(k):v for k,v in sorted(out.items())},objects=len(objects),entries=len(out),bytes=sum(objects.values()),
        policy='Stored bytes of supplemental runs. Combined with progress-copies/7e005120a0/3.json and main manifests. No training or evaluation executed.')
def run(scope,mode):
    require(mode in ('inspect','copy','verify') and scope in STEPS,'usage')
    data=evidence(scope);files=data['files'];manifest=BASE/(scope+'.json')
    for s in STEPS[:STEPS.index(scope)]:
        path=BASE/(s+'.json')
        if path.is_file():
            require(all(files.get(k)==v for k,v in read(path)['files'].items()),'older generation changed')
    measure={k:v for k,v in data.items() if k not in ('files','actors','policy')}
    if mode=='inspect':
        print(name(BASE),measure,flush=True)
        return
    if mode=='copy':
        need=sum({r['sha256']:r['bytes']for r in files.values()if not(DATA/r['sha256']).exists()}.values())
        require(shutil.disk_usage(X).free>need+1_000_000_000,'space')
    for k,r in files.items():
        src=D/k;h=r['sha256'];f=DATA/h
        if mode=='copy' and not f.exists():require(save(f,src.read_bytes())==h,'source drift')
        disk.safe(f)
        require(not os.path.samefile(f,src) and f.stat().st_size==r['bytes'] and digest(f)==h,'copy '+k)
    if mode=='copy':save(manifest,data)
    require(data==read(manifest),'manifest')
    measure['manifest']=digest(manifest)
    if mode=='verify':print('receipt',save(BASE/(scope+'-verified.json'),measure),flush=True)
    print(name(BASE),mode,measure,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
