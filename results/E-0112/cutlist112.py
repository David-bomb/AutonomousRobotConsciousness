"""H-30. Reconstruct the first release set using only training lineage. Never open old evaluation reports."""
from scope112 import *
import collections
from unittest.mock import patch
HERE=Path(__file__);OUT=X/'checks/train-cuts'/digest(HERE)[:10]
LIMITS=OUT/'limits.json';REPORT=OUT/'verified.json'
INITIAL=F/'native-archive-256/result.json'
PREVIOUS=X/'checks/stock-41b75f0f83.json'
SPECS=X/'resolved.json'
PRIOR='results/E-0103/through-leader-family-verification.json'
BLOCK=('service-specialists/result.json','orientation37-sources/result.json','service-avoidance/result.json',
    'series-service-coverage/result.json','service-source-transfer/screen.json','service-source-transfer/complete.json',
    'service-source-transfer/result.json','events.jsonl')
HASH={PREVIOUS:'2afe28c2ba97d1f1ad08def62300dc8382d3346f4bd6a9034799737fd91d1823',
      INITIAL:'71281061840e8c0e79cc720ebd0e5582cf07232d2c8ac8a1559f91a8ee2fd942',
      SPECS:'9601030666622c017d3a1bcbae353f5ab2ffaee5177150122bb77915a54d1bfa',
      X/'refresh112.py':'41b75f0f837f7cd879567fb7f2efdd3e2be54403e7bd25f750a053b09e007cf6',
      X/'stock112.py':'0236f7455ae269d229441b7296e668456236d89f47b54edc3a3aa0ed379cdc5d',
      F/'verify_series.py':'702db395a224cb92c92b7914ec08b1a7794dce14101b5b9efd275cf944f6a77c'}
def forbidden(p):
    if not p.is_relative_to(F):return False
    n=p.relative_to(F).as_posix().lower()
    return n.endswith('-verification.json') or n in BLOCK or p.name.lower()=='summary.json' and 'dev' not in n.split('/')
def guard_cuts(event,args):
    if event=='open' and isinstance(args[0],(str,bytes)):
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if forbidden(p):raise PermissionError('mixed report unnecessary '+name(p))
sys.addaudithook(guard_cuts)
def controls():
    count=0
    for s in (*BLOCK,'through-leader-family-verification.json','through-midway-training-frozen-verification.json','runs/z/1/summary.json'):
        for p in (s,s.upper()):
            try:guard_cuts('open',(str(F/p),))
            except PermissionError:count+=1
            else:raise ValueError('scope '+s)
    require(not forbidden(INITIAL)and not forbidden(F/'runs/z/groups.jsonl'),'training input refused')
    return count
def derive():
    for p,h in HASH.items():require(digest(p)==h,name(p))
    seal=read(A/'seal.json');require(digest(A/'manifest.json')==seal['manifest'],'archive')
    frozen=read(A/'manifest.json')['files']
    old=read(PREVIOUS)
    require(old['cut']==frozen[PRIOR]['sha256']and frozen[name(INITIAL)]['sha256']==old['original']==HASH[INITIAL],'old cutoff')
    require(frozen[name(F/'verify_series.py')]['sha256']==HASH[F/'verify_series.py'],'old source')
    trouble={}
    for mode in ['stock','long','road','quota']:
        d=X/'checks/clean-stock/8d1c626ed2'/mode
        require(read(d/'verified.json')['observed']==digest(d/'reads.json') and PRIOR in read(d/'reads.json'),'earlier read')
        trouble[mode]=[k for k in read(d/'reads.json')if forbidden(D/k)]
    inputs=read(INITIAL)['prefixes'];contracts=read(SPECS)['registrations']
    require(len(inputs)==134 and len(contracts)==161 and sha(pack(inputs))==old['details']['prefixes'],'sources')
    spans={};ceilings={}
    for branch,t in sorted(inputs.items()):
        require(branch in contracts and re.fullmatch('[A-Za-z0-9._-]+',branch)and '..'not in branch,'origin')
        p=F/'runs'/branch/'groups.jsonl'
        rows=contracts[branch]['contracts']
        limits=[r[0]for r in rows if r[0]<=t['commands']]
        require(limits==sorted(set(limits))and limits and t['groups']>0,'threshold set')
        cuts=[];i=0;previous=0;h=hashlib.sha256()
        with p.open('rb')as f:
            for j in range(1,t['groups']+1):
                b=f.readline();r=json.loads(b);h.update(b)
                cmd=r['commands'];require(j==r['group'] and cmd>previous,'stream')
                while i<len(limits)and limits[i]<=cmd:
                    require(previous<limits[i] and rows[i][2]['budget']==limits[i],'threshold')
                    cuts.append(dict(budget=limits[i],before=previous,commands=cmd,group=j,prefix=h.hexdigest(),contract=rows[i][1]))
                    i+=1
                previous=cmd
        require(i==len(limits) and cuts[-1]['group']==j and previous==t['commands'] and h.hexdigest()==t['prefix'],'prefix '+branch)
        ceilings[branch]=limits[-1]
        spans[branch]=cuts
    # Equality is checked only after deriving all branches and budgets.
    require({k:v['budget']for k,v in old['points'].items()}==ceilings and sum(map(len,spans.values()))==256,'historical comparison')
    spec=dict(code=digest(HERE),inputs={name(p):h for p,h in HASH.items()},scope=controls(),earlier=trouble,proof=save(OUT/'crossings.json',spans),
            selection=save(LIMITS,ceilings),sources=len(ceilings),cuts=sum(map(len,spans.values())),commands=sum(v['commands']for v in inputs.values()),
            groups=sum(v['groups'] for v in inputs.values()),rule='First crossing of each registered budget within the consumed physical training prefix. Only 134 names and cutoffs pass to training. The old stage-bearing release report is not opened.')
    save(REPORT,spec);print(name(REPORT),spec['sources'],spec['cuts'],spec['commands'],spec['groups'],spec['selection'],flush=True)
def limits():
    rec=read(REPORT)
    require(rec['code']==digest(HERE)and rec['selection']==digest(LIMITS)and rec['inputs'][name(SPECS)]==digest(SPECS),'cut proof')
    d=read(LIMITS);require(len(d)==rec['sources']==134,'release')
    return d
def imported():
    import refresh112 as m
    require(digest(Path(m.__file__))==HASH[X/'refresh112.py'],'physical intake')
    m.boundaries=limits
    import stock112 as old
    old.boundaries=limits
    return m,old
def control(mode):
    limits()
    if mode=='first':
        m,_=imported()
        m.cpu_only();spec=m.points(limits(),True)
        result,info=m.refresh(spec,'hist');meta=read(PREVIOUS)
        require(spec==meta['points']and pack(info)==pack(meta['details']),'training stock')
        save(OUT/'first.json',dict(source=digest(REPORT),full=sha(pack(result)),details=info,inputs=sha(pack(spec)),previous=digest(PREVIOUS)))
        print(name(OUT/'first.json'),len(result['best']))
        return
    import stockclean112 as clean
    clean.OUT=OUT/'controls';clean.HERE=HERE
    m,old=imported()
    path=clean.OUT/mode
    clean.main(mode)
    observed=read(path/'reads.json')
    require(not any(forbidden(D/k)for k in observed),'old report')
    previous=read(X/'checks/clean-stock/8d1c626ed2'/mode/'verified.json')
    now=read(path/'verified.json')
    require(now['recomputed']==previous['recomputed']and now['training_records']==previous['training_records'],'changed output')
    save(path/'confirmed.json',dict(limits=digest(LIMITS),script=digest(X/'stockclean112.py'),result=digest(path/'verified.json'),
                  inputs=len(observed),identical=now['recomputed']))
def paired(form,side):
    limits()
    m,old=imported()
    import finalstock112 as final,excluded112 as road,quotaeffect112 as quota
    modules=[m,old,final,road,quota]
    for lib in modules:lib.boundaries=limits
    require(len(old.boundaries2())==28 and len(set(limits())|set(old.boundaries2()))==161,'cut order')
    proofs=[HERE,LIMITS,REPORT,OUT/'first.json']+[OUT/'controls'/v/'confirmed.json'for v in ('stock','long','road','quota')]
    require(all(p.is_file() for p in proofs),'complete controls before consumption')
    homes=dict(first=m.REFRESH,build=final.ADMIT,finish=final.INVENTORY,road=road.AFFECT,quota=quota.NEW)
    require(form in homes and side in ('A','B','run'),'invocation')
    home=homes[form]
    if side=='run':
        register=m.paired_register
        def binding(r,spec,paths):
            require(r==home and not any(forbidden(p)for p in paths),'registered inputs')
            register(r,dict(spec,train_cuts=digest(LIMITS),cut_control=digest(REPORT)),[*paths,*proofs])
        if form=='first':
            spec=dict(sources=m.points(limits(),False),banks={name(r):read(r/'verified.json')['raw']for r in (m.LAYOUT,m.PACKED,m.EXPAND,m.REPEAT)},
                teacher=read(m.PAIRS/'first/verified.json')['result'],tie='steps, commands, existing first',scope='960 train, physical native only')
            binding(home,spec,[*m.FRESH_CODE,SPECS,m.inventory_proof()])
        elif form in ('build','finish'):
            with patch.object(final,'paired_register',binding):final.final_reg(form=='finish')
        elif form=='road':
            with patch.object(road,'paired_register',binding):road.compare_ready()
        else:
            with patch.object(quota,'paired_register',binding):quota.register()
        m.run_pair(HERE,home,[form])
    else:
        spec=read(home/'registration.json')['spec']
        require(spec['train_cuts']==digest(LIMITS)and spec['cut_control']==digest(REPORT),'own control')
        if form=='first':m.fresh_arm(side)
        elif form in ('build','finish'):final.fresh_collect(form=='finish',side)
        elif form=='road':road.fresh(side)
        else:
            with patch.object(road,'AFFECT',quota.NEW):road.fresh(side)
if __name__=='__main__':
    if sys.argv[1]=='derive':derive()
    elif sys.argv[1]=='control':control(sys.argv[2])
    else:paired(*sys.argv[1:])
