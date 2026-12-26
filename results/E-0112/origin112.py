"""M-09. Same W48, slots, U46 and budgets. Independently collect the two continuation panels. No feedback to A/B."""
from end112 import *
import online112 as metrics
M09BASE=X/'checks/returns-origin'/digest(Path(__file__))[:10]
CHAIN=('N49','RN49','E50','M1')
def prefix_data():
    rows=[];total=Counter()
    left,right=[train_arrays('N49','hist',own=own) for own in (False,True)]
    old,new=[canonical(k,'hist')[1] for k in ('W48','continuations')]
    a0,b0=[np.where(x[0]['step'].numpy()==0)[0] for x in (left,right)]
    a1,b1=[np.r_[a[1:],len(y[0]['action'])] for a,y in zip((a0,b0),(left,right))]
    for i,(l,r) in enumerate(zip(old,new,strict=True)):
        require(l['name']==r['name'],'map')
        delta=next((j+1 for j,(a,b) in enumerate(zip(l['commands'],r['commands'])) if a!=b),None)
        require(delta or l==r,'unchanged commands but changed result')
        n=min(a1[i]-a0[i],b1[i]-b0[i])
        if delta:
            require(delta<=n,'prefix in observed positions')
            n=delta
        u,v=slice(a0[i],a0[i]+n),slice(b0[i],b0[i]+n)
        al,bl=left[0]['action'][u],right[0]['action'][v]
        require(int((al!=bl).sum())==int(bool(delta)),'common prefixes')
        m1,m2=left[1]['mask'][u],right[1]['mask'][v]
        both=m1&m2
        diff=(left[1]['raw'][u]!=right[1]['raw'][v])&both
        stats=dict(shared=int(n),chosen_changed=int(bool(delta)),start_changed=int(delta==1),
           measured_both=int(both.sum()),measured_left_only=int((m1&~m2).sum()),measured_right_only=int((m2&~m1).sum()),
           changed_return=int(diff.sum()),changed_win=int(((left[1]['raw'][u]>0)^(right[1]['raw'][v]>0))[both].sum()),
           win_both=int(l['success'] and r['success']),gained=int(r['success'] and not l['success']),lost=int(l['success'] and not r['success']))
        rows.append(dict(map=l['name'],step=delta,stats=stats));total.update(stats)
    return dict(maps=rows,summary=total)
def evaluate(root,k,res):
    m,s=res[:2];before=fingerprint(s);dest=root/k
    with torch.random.fork_rng(devices=[0]):
        dev=action_dev(act.cuda_policy(s['net']),dest)
    require(before==fingerprint(s) and dev['weights']==m['weights'],'frozen')
    rides=read(dest/'dev.json')
    return dict(receipt=receipt(m),end=m['end'],dev=dev),rides
def registration():
    setup()
    rule={k:schedule()[k] for k in CHAIN}
    opts=dict(source=['R48','W48'],stage='M-09',slots=late_config()['T46']['units'],seed=95002,
        parents={k:history_parent(k)[0] for k in ('U46','W48')},layout=read(LAYOUT/'verified.json')['raw'],
        device=profile(torch),cut=rule,archive=digest(A/'seal.json'),data=digest(CASES),east=end_settings(),
        evaluation='fixed checkpoints E-0018. All shared prefixes. No selection. Do not feed into A/B.')
    files=[*END_CODE,Path(__file__),X/'cont112.py',*plan_input(),*tail_inputs(),LAYOUT/'verified.json']
    for k in ('W48','continuations'):
        files.extend([fn(k,True)/'verified.json' for fn in (encroot,profile_base,fork_root)])
    files.append(X/'checks/shapes'/digest(Path(shape112.__file__))[:10]/'N49/verified.json')
    return pin(M09BASE,opts,files),opts
def experiment(side,reg,opts):
    setup()
    root=M09BASE/side
    src=history_parent('W48')
    layout,rec=bundle(LAYOUT,'A')
    require(rec['raw']==opts['layout'] and src[0]==opts['parents']['W48'],'source')
    units=opts['slots']
    rules=opts['cut']
    own=side=='W48'
    mat=train_arrays('N49','hist',own=own)
    with context_fit():res,rep=shape112.carry_shape(root,'hist','N49',reg,src,mat,rules['N49'],units,side='W48' if own else 'native')
    if not own:
        orig,_=strict_ref('N49',16)
        require(initial_weights(orig['net'])==res[0]['weights'] and all(fingerprint(orig[k])==fingerprint(res[1][k])for k in ('adam','learned')),'strict N49 reference')
    else:require(res[3]['summary']['mismatch']==0,'own continuation mismatch')
    values={};rides={}
    for k in CHAIN:
        if k in ('RN49','M1'):
            res,rep=prepared_online(root,'hist',k,reg,res,layout,rules[k])
        if k=='E50':
            teacher=history_parent('U46')
            require(teacher[0]==opts['parents']['U46'],'teacher')
            panel,stats=act.live_panel(res[1]['net'],read(CASES)['native'],root/'hist'/'RN49-panel')
            res,rep=transition_east(root,'hist',reg,res,teacher,panel,stats,units,opts['east'])
        meta,rides[k]=evaluate(root,k,res)
        meta.update(track=rep,training=sha(res[2]))
        values[k]=meta
        print(utc(),side,k,meta['dev']['wins'],meta['end'],flush=True)
    save(root/'verified.json',dict(registration=reg,data=values))
    return values,rides
def go():
    reg,opts=registration()
    prefix=prefix_data()
    entry=save(M09BASE/'common.json',prefix)
    print('prefix',prefix['summary'],flush=True)
    (x,a),(y,b)=[experiment(side,reg,opts) for side in opts['source']]
    reports={}
    for k in CHAIN:
        pair=metrics.compare(a[k],b[k])
        sums={key:value for key,value in pair.items() if key!='maps'}
        reports[k]=dict(comparison=save(M09BASE/(k+'.json'),pair),equal_weights=x[k]['receipt']['weights']==y[k]['receipt']['weights'],
             left_wins=x[k]['dev']['wins'],right_wins=y[k]['dev']['wins'],**sums)
        print(k,sums['common'],len(sums['gained']),len(sums['lost']))
    heads=[v['N49']['track']['16'] for v in (x,y)]
    tapes=[]
    for src in opts['source']:
        p=M09BASE/src/'hist/N49-16'
        _,_,t,_=read_fit(p,read(p/'contract.json'))
        tapes.append([json.loads(r)for r in t.splitlines()])
    require(len(tapes[0])==len(tapes[1])==16,'updates')
    deltas={field:next((u['step']for u,v in zip(*tapes) if u[field]!=v[field]),None)
            for field in ('loss','norm','learned','moments')}
    metrics_hash=save(M09BASE/'trace.json',dict(zip(opts['source'],tapes)))
    probe=dict(first_gradient=[h['probe']['gradient'] for h in heads],rows=[h['rows'] for h in heads],
       moments=[h['probe']['adam'] for h in heads],steps=16,first_change=deltas,trace=metrics_hash)
    save(M09BASE/'verified.json',dict(registration=reg,shared=entry,probe=probe,paired=reports))
if __name__=='__main__':go()
