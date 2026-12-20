"""Reconstruct the native interventions with R34. Eligibility is recalculated, never copied."""
from stock112 import *
from maze.grid import destination
from policy_impl import MOVES
REV=X/'reversal'
RCODE=FRESH_CODE+[Path(__file__),X/'stock112.py',*[F/(k+'.py') for k in ('observed_reversals','second_observed_reversal','observed_eight_actions')]]
def reverse_ref():return X/'checks/reversal'/digest(Path(__file__))[:10]
def reverse_api():
    reverse={i:next(j for j,n in enumerate(MOVES) if n.value==(-m.value[0],-m.value[1])) for i,m in enumerate(MOVES)}
    ns=dict(torch=torch,course=course,MOVES=MOVES,INVERSE=reverse,destination=destination,choose_many=pair_env().choose_many,
            random=random,defaultdict=defaultdict,Counter=Counter)
    for k,s in [('observed_reversals','select forks'),('second_observed_reversal','candidates sample try_map'),
                ('observed_eight_actions','measure_missing summarize')]:
        history112.extract(F/(k+'.py'),s.split(),ns)
    return SimpleNamespace(**ns)
def r34point():return verified_transfer(ON/'A11',R34,65536)
def role_setup(root,arm,extra=None):
    if arm=='hist':
        cpu_only()
        base=CONTROL/'first/hist'
        require(digest(base/'result.json')==read(base.parent/'verified.json')['result'],'control teacher')
        return native_input(read(CASES)['native']),base,mknet(archival('R34')),None,None,set()
    setup();reg,spec=registered_spec(root)
    files=[*packed_parent(r34point(),arm),*layout_files(arm),*teacher_files(PAIRS/'first',arm),*peer_inputs(root,['complete']),*(extra or [])]
    opened=own_input(root,arm,files)
    m,st=source_receipt(r34point(),arm)[:2]
    base,y=own_teacher('first',arm)
    require(spec['actor']==receipt(m) and spec['teacher']==y['result'],'reversal actor')
    return native_input(bundle(LAYOUT,arm)[0]['family']['native']),base,mknet(st['net']),reg,spec,opened
def reverse_plan(hist):
    earlier=CONTROL/'first' if hist else PAIRS/'first'
    spec=dict(actor=digest(checked_index()['R34']) if hist else pair_input(r34point()),teacher=read(earlier/'verified.json')['result'],
           phase='up to four public views per bin; interventions on failed first attempts and all actions on 120, then conditional 840',
           pilot_seed='E103-six-more-native/',first=[30,5,30],pilot=[[6,3],[25,3]],seed=95002)
    if hist:pin(reverse_ref(),spec,RCODE)
    else:paired_register(REV,spec,[*RCODE,reverse_ref()/'verified.json'])
def tape_first(t,base,files):
    p=base/'tasks'/(t+'.json')
    require(digest(p)==files[t],'R34 task')
    return read(p)['base']['new']['greedy']
def round_one(root,t,api,net,row,b):
    f=root/'initial'/(t+'.json')
    if f.is_file():return read(f)
    pts=api.select(row,b)
    out=api.forks(net,row,b,pts)
    save(f,out);return out
def reverse_work(arm):
    hist=arm=='hist'
    root=reverse_ref() if hist else REV
    native,base,net,reg,spec,opened=role_setup(root,arm)
    files=read(base/'result.json')['files'];api=reverse_api()
    totals=Counter();by=defaultdict(list);families=Counter();proof={};winners={};baseline={};trials=Counter()
    for i,(t,row) in enumerate(native.items(),1):
        by[row['family']].append(t)
        b=tape_first(t,base,files);baseline[t]=b
        first=round_one(root/arm,t,api,net,row,b)
        if hist:require(first==read(F/'observed-reversals/cases'/(t+'.json'))['forks'],'first '+t)
        labels=Counter(r['label'] for r in first)
        totals.update(maps=1,selected=len(first),baseline_wins=b['success'],reverse_maps=labels['reverse']>0,
            straight_maps=labels['straight']>0,alternative_steps=sum(r['ride']['steps'] for r in first),**labels)
        families[row['family']]+=labels['reverse']>0
        successes=[('first',x['ride']) for x in first if x['ride']['success']]
        if b['success']:successes.append(('greedy',b))
        h=[sha(pack(first))]
        if not successes:
            p=root/arm/'second'/(t+'.json')
            if not p.exists():save(p,api.try_map(net,row,b,first))
            case=read(p);h.append(digest(p))
            if hist:require(case==read(F/'second-observed-reversal/cases'/(t+'.json')),'second '+t)
            require(case['task']==t,'identity')
            for phase in ('single','double'):
                a=case[phase]
                successes.extend((phase,r['ride']) for r in a if r['ride']['success'])
                trials.update({phase:len(a),phase+'_commands':sum(r['ride']['steps'] for r in a)})
        if successes:
            label,r=min(successes,key=lambda p:(p[1]['steps'],p[1]['commands']))
            winners[t]=dict(source=label,record=r)
        proof[t]=h
        if i%50==0:print(utc(),arm,i,len(winners),flush=True)
    require(totals['baseline_wins']+totals['reverse_maps']==sum(len(h)==1 for h in proof.values()),'dynamic denominator')
    ok=totals['reverse_maps']>=30 and sum(v>0 for v in families.values())>=5 and totals['straight_maps']>=30
    save(root/arm/'first.json',dict(totals=totals,families=families,gate=ok,proof=proof))
    require(ok,'reverse gate')
    pilot=sorted(t for f,ts in sorted(by.items()) for t in random.Random('E103-six-more-native/'+f).sample(sorted(ts),12))
    extra={};families=defaultdict(Counter);stats=Counter();calls={}
    for phase,ids in [('pilot',pilot),('further',sorted(native.keys()-set(pilot)))]:
        if phase=='further' and not extend:break
        for t in ids:
            row=native[t];b=baseline[t]
            first=read(root/arm/'initial'/(t+'.json'));require(sha(pack(first))==proof[t][0],'roots')
            p=root/arm/'six'/(t+'.json')
            if not p.exists():save(p,api.measure_missing(net,row,b,first))
            missing=read(p);calls[t]=digest(p)
            if hist:require(missing==read(F/'observed-eight-actions/cases'/(t+'.json'))['missing'],'six actions '+t)
            count,r=api.summarize(b,first,missing)
            stats.update(count);families[row['family']].update(count)
            if r:extra[t]=r
        if phase=='pilot':
            mf=sum(c['added_maps']>0 for c in families.values())
            rf=sum(c['new_signal_roots']>0 for c in families.values())
            extend=(stats['added_maps']>=6 and mf>=3) or (stats['new_signal_roots']>=25 and rf>=3)
            save(root/arm/'pilot.json',dict(eligible=extend,mf=mf,rf=rf,stats=stats,ids=pilot))
    require(stats['maps']==len(calls) and len(extra)==stats['all_eight_coverage'] and stats['new_trials']==6*stats['roots'],'eight actions')
    if extend:require(stats['roots']==totals['selected'] and stats['reverse_coverage']==totals['baseline_wins']+totals['reverse_maps'],'coverage')
    detail=dict(first=totals,trials=trials,more=stats,extended=extend,counts=[len(winners),len(extra)])
    banks={AUXILIARY[0]:winners,AUXILIARY[1]:extra}
    payload=dict(banks=banks,first=digest(root/arm/'first.json'),pilot=digest(root/arm/'pilot.json'),calls=calls)
    if hist:
        require(totals==read(F/'observed-reversals/result.json')['totals'],'reverse totals')
        for k,r in banks.items():require(r==read(F/k)['best'],k)
        require(stats==read(F/AUXILIARY[1])['totals'],'support')
        save(root/'verified.json',dict(registration=digest(root/'registration.json'),detail=detail,hash=sha(pack(payload))))
    else:
        save(root/arm/'read-set.json',sorted(opened));close(root,arm,reg,payload,detail)
    print(name(root),detail)
if __name__=='__main__':
    if sys.argv[1]=='control':reverse_plan(True);reverse_work('hist')
    elif sys.argv[1]=='run':reverse_plan(False);run_pair(Path(__file__),REV,[])
    else:reverse_work(sys.argv[1])
