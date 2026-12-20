"""H-19. Test coverage at fixed budgets. Only if insufficient, a separate same-stream experiment to minimal full coverage."""
from replay112 import *
import stream112,copy
R2=FAM+'-r2'
LAST=720896
EDGE='last-missing'
EXTRA_H19=X/'extra-coverage'
PATH_COV=X/'checks/coverage'/digest(Path(__file__))[:10]
CODE_COV=[*PKG,Path(__file__),X/'fastfit112.py',X/'drive_sources112.py']
def exposure(tape,native):
    first={};by_kind=Counter()
    for group in tape:
        task=group['task'];i=group['group']
        if task in native and task not in first:
            first[task]=i;by_kind[group['kind']]+=1
    return dict(count=len(first),order=list(first),first=first,missing=sorted(set(native)-set(first)),kind=dict(by_kind),
                finished=max(first.values()) if len(first)==960 else None)
def trace(tape,keys):
    i=exposure(tape,keys)
    return dict(**i,groups=len(tape),commands=tape[-1]['commands'],updates=tape[-1]['updates'],
      schedule=sha(pack([(g['group'],g['kind'],g['task']) for g in tape if g['kind']!='retry'])))
def audit(last):
    torch.set_num_threads(1)
    raw,t=bundle(LAYOUT,'A')
    ids=native_input(raw['family']['native'])
    require(len(ids)==960,'native')
    historical=F/'runs'/R2/'groups.jsonl'
    budgets=[x['budget']for x in read(HEAD/'registration.json')['spec']['programs'][R2]]
    require(budgets==list(range(65536,LAST+1,65536)) and last in budgets,'thresholds')
    key=pin(PATH_COV,dict(fixed=LAST,original=R2,budgets=budgets,maps=t['raw'],oldfile=digest(historical),
             supplement='Only on verified gap. Continue A/B to next last uncovered first quartet; new data only for missing goals.'),
             CODE_COV+[HEAD/'registration.json',LAYOUT/'verified.json',historical])
    with historical.open('rb') as f:
        archive=[]
        for line in f:
            g=json.loads(line);archive.append(g)
            if g['commands']>=LAST:break
    old=trace(archive,ids)
    require(old['finished']==4555 and archive[4554]['commands']==711491,'historic boundary')
    prior=b'';previous=early_source('A')[0];allcuts={}
    for n in budgets:
        if n>last:break
        p=PATH_COV/(str(n)+'.json')
        a,b=[verified_end(HEAD,s,R2,n)for s in ('A','B')]
        m,state,tape,info=a
        require(m==b[0] or receipt(m)==receipt(b[0]),'paired receipt')
        require(fingerprint(state)==fingerprint(b[1]) and tape==b[2] and info==b[3],'paired state')
        require(m['identity']['parent']==previous and tape.startswith(prior) and m['identity']['prefix']==sha(prior),'continuous')
        actual=[json.loads(line)for line in tape.splitlines()]
        j=next(i+1 for i,g in enumerate(archive)if g['commands']>=n)
        same=min(len(actual),len(archive))
        ref=trace(archive[:j],ids);fresh=trace(actual,ids)
        change=next((i+1 for i,(l,r) in enumerate(zip(archive,actual))
                     if l['kind']!=r['kind'] or (l['kind']!='retry' and l['task']!=r['task'])),None)
        body=dict(registration=key,threshold=n,verified=receipt(m),parent=previous,original=ref,actual=fresh,
                shared=same,first_changed_slot_or_nonretry=change,positions=[i+1 for i,(l,r) in enumerate(zip(archive,actual))
                                if l['kind']==r['kind']=='retry' and l['task']!=r['task']],
                same_first_order=old['order'][:fresh['count']]==fresh['order'],
                shared_first_hits=sum(old['first'][u]==idx for u,idx in fresh['first'].items()))
        allcuts[str(n)]=save(p,body)
        previous=m['semantic'];prior=tape
        print(n,ref['count'],fresh['count'],ref['groups'],fresh['groups'],change,body['shared_first_hits'],flush=True)
    if last==LAST:
        status='complete' if fresh['count']==960 else 'rejected at fixed budget'
        save(PATH_COV/'verified.json',dict(registration=key,thresholds=allcuts,actual=fresh,source=receipt(m),
                status=status,required_supplement=bool(fresh['missing'])))
        print(name(PATH_COV),status)
def predict(q,first,ids):
    # A retry cannot discover a new native map. The weak set is consumed by at most one slot out of ten.
    proxy=copy.deepcopy(q);have=set(first)
    schedule=[]
    while len(have)<len(ids):
        if proxy.i%10==9:require(proxy.weak,'cannot certify future retry slot')
        tid,kind=proxy.next()
        schedule.append([kind,None if kind=='retry' else tid])
        if tid in ids:have.add(tid)
        require(len(schedule)<=9600,'unexpected schedule')
    require(schedule[-1][0]=='native','last uncovered')
    return schedule
def sign_extra():
    proof=read(PATH_COV/'verified.json')
    require(proof['registration']==digest(PATH_COV/'registration.json') and proof['required_supplement'],'do not extend a complete stream')
    src=proof['source']
    require(all(read(HEAD/'sync'/s/(tag(R2,LAST)+'.json'))==src for s in 'AB'),'source')
    cfg=read(HEAD/'registration.json')['spec']['programs'][R2][-1]
    require(cfg['budget']==LAST and cfg['origin']=='grpo' and cfg['course']=='family-fixed' and cfg.get('starts_per_batch',1)==1,'settings')
    spec=dict(origin=R2,nominal=LAST,proof=digest(PATH_COV/'verified.json'),source=src,settings=cfg,
         goal='diagnostic. First newly observed quartet on final missing map. Same full state and deck. No cutoff or selection by evaluation.',
         recipients='A26 achieved first quartet only. W28 and decision, service, other consumers keep nominal tapes.',
         maps=read(LAYOUT/'verified.json')['raw'])
    return paired_register(EXTRA_H19,spec,CODE_COV+raw_inputs())
def extend(arm):
    setup();reg,spec=registered_spec(EXTRA_H19)
    folder=EXTRA_H19/arm
    files=[*raw_inputs(),*layout_files(arm),*parent_files(HEAD,arm,tag(R2,LAST)),*peer_inputs(EXTRA_H19,[EDGE,'complete'])]
    opened=own_input(EXTRA_H19,arm,files)
    m,st,tape,info=verified_end(HEAD,arm,R2,LAST)
    require(receipt(m)==spec['source'],'wrong verified start')
    cfg=spec['settings']
    layout,rec=bundle(LAYOUT,arm)
    require(spec['maps']==rec['raw'],'layout')
    ids=native_input(layout['family']['native'])
    old=[json.loads(line)for line in tape.splitlines()]
    before=exposure(old,ids)
    require(before['count']<960 and len(ids)==960,'scope')
    q,rows=configure(cfg,layout,None)
    l=new_learner(st['net'],cfg)
    h=install(l,q,st)
    expected=predict(q,before['first'],ids)
    limit=q.i+len(expected)
    initial=fingerprint(full(l,q,h))
    require(initial==fingerprint(st) and h==st['history'],'state handoff')
    order=save(folder/'expect.json',dict(begin=q.i,expected=expected,cut=limit,old_tape=sha(tape),origin=m['semantic']))
    fit=fast(l,cfg) or fitter(cfg,st['net'])
    collect=collector(l,cfg)
    hook=temperature(l,cfg)
    try:extra,probe=sample_groups(l,q,h,cfg,rows,collect=collect,fit=fit,limit=limit,halt=EXTRA_H19/'STOP',verbose=True)
    finally:
        if hook:hook.remove()
    require([[g['kind'],None if g['kind']=='retry' else g['task']]for g in extra]==expected,'schedule')
    after=exposure(old+extra,ids)
    require(after['finished']==limit and not after['missing'] and len(old)+len(extra)==limit,'first complete prefix')
    require(all(after['first'][k]==n for k,n in before['first'].items()),'first changed')
    more=tape+tape_text(extra)
    ident=dict(registration=reg,branch=EDGE,parent=m['semantic'],unit='groups',seed=cfg['seed'],budget=l.commands,width=cfg['group'],
       codec='zlib',before=initial,tasks=sha(pack(rows)),prefix=sha(tape),config=cfg,options=dict(cut=limit,rule=order,source=LAST))
    path=folder/EDGE
    out=obtain(path,ident,False)
    if not out:out=commit(path,ident,full(l,q,h),more,dict(probe=probe,stats=stats_of(extra)))
    require(out[2]==more and fingerprint(out[1])==fingerprint(full(l,q,h)),'state')
    wait_peer(EXTRA_H19,arm,EDGE,receipt(out[0]))
    save(folder/'reads.json',sorted(opened))
    detail=dict(proof=receipt(out[0]),threshold=l.commands,groups=limit,base=LAST,initial=m['end']['commands'],added=len(extra),
                cost=l.commands-m['end']['commands'],before=before['count'],new=after['count'],prior=m['semantic'],tape=sha(more))
    close(EXTRA_H19,arm,reg,dict(source=detail,exposure=after),detail)
def extra_files(arm):
    return [*layout_files(arm,EXTRA_H19),*parent_files(EXTRA_H19,arm,EDGE)]
def full_data(arm):
    x,v=bundle(EXTRA_H19,arm)
    m,st,tape,info=fetch(EXTRA_H19,arm,EDGE,'groups',x['source']['threshold'])
    require(receipt(m)==x['source']['proof'] and x['source']==v['detail'] and x['source']['tape']==sha(tape),'coverage receipt')
    return x,tape
if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='audit':audit(int(sys.argv[2]))
    elif arg=='extend':sign_extra();run_pair(Path(__file__),EXTRA_H19,[])
    else:require(arg in ('A','B'),'mode');extend(arg)
