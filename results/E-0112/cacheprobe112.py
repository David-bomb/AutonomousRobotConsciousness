"""L-05. Separate short CUDA trials, no impact on the pair, no new donor and no dev.
Measure live and reserved memory after real first groups in a clean process for each mode.
"""
from scope112 import *
import sources112 as src, stream112 as learn
import torch,gc,time
HERE=Path(__file__)
ROOT=X/'checks/graph-cache'/digest(HERE)[:10]
ORD=[16,32]*12
FIRST=src.FIRST
def experiment():
    learn.setup()
    p=read(FIRST/'registration.json');proof=read(FIRST/'verified.json')
    require(proof['registration']==digest(FIRST/'registration.json') and
       all(digest(D/k)==v for k,v in p['source'].items()) and p['spec']['device']==learn.profile(torch),'must finish pair first')
    cases={}
    for width in set(ORD):
        key='grpo-g'+str(width)+'-grpo-s95002';cfg=p['spec']['programs'][key][0]
        tag=key+'-'+str(cfg['budget'])
        require(cfg['budget']==65536 and cfg['group']==width and cfg['method']=='grpo' and cfg['seed']==95002,'config')
        a,b=[read(FIRST/'sync'/s/(tag+'.json'))for s in 'AB']
        require(a==b,'not paired')
        cases[str(width)]=dict(key=key,cfg=cfg,tag=tag,proof=a)
    spec=dict(order=ORD,modes=['ordinary','release'],groups=1,arms=cases,source=proof['registration'],
       layout=read(src.LAYOUT/'verified.json')['raw'],archive=digest(A/'seal.json'),device=learn.profile(torch),
       test='two separate processes, no reordering. release = synchronize, collect, empty_cache between completed trials only')
    return learn.pin(ROOT,spec,[HERE,FIRST/'verified.json',FIRST/'registration.json',*map(lambda k:D/k,p['source'])]),spec
def mem():
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
      peak=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
      heap_free=free,total=total,retries=torch.cuda.memory_stats()['num_alloc_retries'])
def attempt(c,maps,origin,expected):
    cfg=c['cfg']
    q,rows=src.configure(cfg,maps,None)
    l=learn.new_learner(origin[1]['net'],cfg);h={}
    getter=src.collector(l,cfg);fit=src.fast(l,cfg);src.choose(q,cfg,None)
    initial=learn.fingerprint(learn.full(l,q,h))
    contract=expected[0]
    require(contract['before']==initial and contract['tasks']==sha(pack(rows))and contract['parent']==origin[0] and
        contract['options']['fit']==type(fit).__name__=='Mini','initial state')
    handle=src.temperature(l,cfg)
    try:out,start=learn.sample_groups(l,q,h,cfg,rows,collect=getter,fit=fit,limit=1)
    finally:
        if handle:handle.remove()
    require(len(out)==1 and learn.tape_text(out).splitlines()[0]==expected[1] and start==expected[2],'sample or gradient drift')
    return dict(initial=initial,final=learn.fingerprint(learn.full(l,q,h)),first=sha(pack(start)),
       commands=l.commands,updates=l.updates,hash=sha(learn.tape_text(out)))
def run(mode):
    h,s=experiment();require(mode in s['modes'],'trial')
    out=ROOT/mode
    opened=learn.fresh_only(out,[*src.layout_files('A'),*learn.parent_files(X/'early','A','B12'),
       *[p for c in s['arms'].values()for p in learn.parent_files(FIRST,'A',c['tag'])]])
    maps,side=src.bundle(src.LAYOUT,'A')
    require(side['raw']==s['layout'],'maps')
    origin=src.early_source('A')
    expected={}
    for k,c in s['arms'].items():
        m,_,tape,info=src.verified_end(FIRST,'A',c['key'],c['cfg']['budget'])
        require(learn.receipt(m)==c['proof'],'primary receipt')
        expected[k]=(m['identity'],tape.splitlines()[0],info['probe'])
    observations=[];anchors={}
    for i,n in enumerate(s['order']):
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic();before=mem()
        record=attempt(s['arms'][str(n)],maps,origin,expected[str(n)])
        require(anchors.setdefault(n,record)==record,'nondeterministic first group')
        returned=mem()
        if mode=='release':gc.collect();torch.cuda.empty_cache()
        final=mem()
        observations.append(dict(i=i,width=n,before=before,returned=returned,final=final,seconds=time.monotonic()-start))
        if i%4==3:print(learn.utc(),mode,i+1,record['commands'],final['allocated'],final['reserved'],flush=True)
    stats=dict(peak=max(m['returned']['peak_reserved']for m in observations),end=observations[-1]['final'],
        commands=sum(anchors[g]['commands']for g in ORD),updates=sum(anchors[g]['updates']for g in ORD))
    token=sha(pack(observations))[:12]
    save(out/('sample-'+token+'.json'),dict(registration=h,config=mode,observations=observations,reads=sorted(opened),stats=stats,anchors=anchors))
    print(mode,token,stats)
def seal():
    h=digest(ROOT/'registration.json')
    probes={};reports={};anchor=None
    for mode in read(ROOT/'registration.json')['spec']['modes']:
        files=sorted((ROOT/mode).glob('sample-*.json'));require(len(files)==1,'need one trial')
        p=read(files[0])
        require(p['registration']==h and len(p['observations'])==len(ORD)and p['config']==mode,'identity')
        if anchor is None:anchor=p['anchors']
        require(p['anchors']==anchor,'end changed')
        probes[mode]=digest(files[0]);reports[mode]=p['stats']
    save(ROOT/'verified.json',dict(registration=h,proof=probes,measurements=reports,anchors=anchor,
        scope='First-group trials only. Driver residency and causes outside the PyTorch allocator are not identified.'))
    print(name(ROOT),reports)
if __name__=='__main__':
    a=sys.argv[1]
    if a=='seal':seal()
    else:run(a)
