"""H-07, H-01. Verify greedy and 2x8 training calibrations against physics. Recheck rejection and dynamic retention."""
from sources112 import *
import collections
REFNAME='grpo-g4-grpo-s95002-retry-retention'
CROOT=X/'checks/training-labels'/digest(Path(__file__))[:10]
def go():
    torch.set_num_threads(1)
    layout,rec=bundle(LAYOUT,'A')
    both=[bundle(LABELS,s)for s in ('A','B')]
    require(both[0]==both[1],'labels')
    labels,meta=both[0]
    older=F/'greedy-retry/candidates.json'
    ref=read(older)['labels']
    spec=read(X/'resolved.json')['registrations'][REFNAME]
    cfg=blocks(spec)[0]
    require(len(labels)==len(ref)==720 and list(labels)==list(ref),'comparable population')
    tag=pin(CROOT,dict(layout=rec['raw'],proof=meta,reference=digest(older),registration=cfg,archive=digest(A/'seal.json'),
          rule='replay pre-recorded 720 greedy + 16 per non-success at 0.25/0.5. All 45 batches, exact rewards and positive and negative outcomes.'),
          [*RETRY_CODE,X/'materials112.py',Path(__file__),X/'sources112.py',F/'retention_course.py',F/'retry_course.py'])
    ds=LABELS/'A/batches'
    details=read(ds/'labels.json')
    require(digest(ds/'labels.json')==meta['detail']['batch'] and dict(details['labels'])==labels and len(details['batches'])==45,'batch manifest')
    q,rows=configure(cfg,layout,labels)
    starts=[];n=Counter();mat=Counter();bands=defaultdict(Counter)
    for i,h in enumerate(details['batches']):
        f=f'batch-{i:02}.z'
        a=ds/f
        require(digest(a)==digest(LABELS/'B/batches'/f)==h,'paired rows')
        records=json.loads(zlib.decompress(a.read_bytes()))
        require(len(records)==16,'batch')
        for d in records:
            k=d['id'];r=rows[k]
            require(r['name']==d['name'] and 'train' in r['name'],'map')
            attempts=[d['greedy']]
            if d['greedy']['success']:
                require('0.25'not in d and '0.5' not in d,'no added winners')
                code='greedy_success'
            else:
                require(len(d['0.25'])==len(d['0.5'])==8,'temperatures')
                attempts.extend(d['0.25']+d['0.5'])
                code='sample_025' if any(r['success']for r in d['0.25']) else 'only_050' if any(r['success']for r in d['0.5']) else 'no_sampled_finish'
            require(labels[k]==code,'calibration')
            for obs in attempts:
                ride=course.CourseRide(r)
                for j,a0 in enumerate(obs['commands']):
                    require(ride.step(int(a0))[1]==(obs['steps']==j+1),'terminal')
                require(ride.record()==obs,'observed state '+d['name'])
                n.update(episodes=1,success=obs['success'],commands=obs['steps'])
            starts.append(k);mat[ref[k]+'->'+code]+=1
            by=bands[d['band']]
            by.update(cards=1,new=int(code=='greedy_success'),old=int(ref[k]=='greedy_success'),both=int(code==ref[k]=='greedy_success'),eligible=int(code in ('sample_025','only_050')))
        if not i%10:print(utc(),i,n,flush=True)
    require(starts==list(labels),'data order')
    initial=selections(labels,rows,[],None)
    choose(q,cfg,initial)
    require(len(initial['old'])==meta['detail']['counts']['greedy_success'] and not initial['lost'],'new wins')
    ns=dict(Schedule=Schedule,random=random,defaultdict=defaultdict,OUT=F/'greedy-retry',read=lambda p:dict(labels=labels))
    registered('retry_course.py','RetrySchedule',ns)
    ns['retry']=SimpleNamespace(OUT=ns['OUT'],RetrySchedule=ns['RetrySchedule'])
    registered('retention_course.py','RetentionSchedule',ns)
    try:ns['RetentionSchedule'](layout['base']|layout['family'],95002)
    except AssertionError:legacy_reject=True
    else:legacy_reject=False
    require(legacy_reject==(len(initial['old'])!=469),'legacy')
    selected=[]
    for i in range(1000):
        k,kind=q.next()
        if kind in ('retained-review','lost-review'):require(k in initial['old'],'review')
        if kind=='targeted':require(k in initial['eligible'],'target')
        selected.append([k,kind])
        if i%3:q.weak.add(k)
    output=dict(registration=tag,historical_rejected=legacy_reject,transition=mat,bands=bands,actual=n,
                selections=initial,simulation='weak whenever i % 3 != 0. Diagnostic only.',draws=save(CROOT/'draws.json',selected))
    save(CROOT/'verified.json',output)
    print(name(CROOT),n,dict(bands))
if __name__=='__main__':go()
