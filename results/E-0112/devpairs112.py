"""Independent accounting and paired comparisons for the controlled transfers.
Only predeclared dev E-0018 measurements. No policy execution.
"""
from scope112 import *
import collections,math,ast,devproof112 as dev,courses112 as decks
C=collections.Counter
HERE=Path(__file__)
OUT=X/'checks/paired-transfers'/digest(HERE)[:10]
EQ=X/'checks/equal-r34'/digest(X/'equal112.py')[:10]
def compare_fn(panel):
    n=next(n for n in ast.parse((X/'online112.py').read_bytes()).body if getattr(n,'name',None)=='compare')
    scope=dict(require=require,dev_group=lambda:{k:g.skill for k,g in panel.items()},Counter=C)
    exec(compile(ast.Module(body=[n],type_ignores=[]),'online112.compare','exec'),scope)
    return scope['compare']
def point(arena,root,key):
    # Both sides must independently have read the requested budget.
    require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'sealed')
    results=dev.one(root.relative_to(X).as_posix(),key,arena)
    receipt,m,_=decks.paired_read(root,key)
    require(results['receipt']==receipt['key']and results['report']['weights']==receipt['weights'],'outcome identity')
    f=root/'A'/key/'dev.json'
    return dict(path=name(f),tape=digest(f),parent=m['identity']['parent'],key=receipt['key'],
                weights=receipt['weights'],end=m['end'],scores=results['by_skill'],stats=results['observed']),read(f)
def pairing(panel,old,new,compare):
    l,r=old[1],new[1];m=compare(l,r)
    d=[x for x in m['maps']if x['skill']=='detour']
    require(len(d)==8 and C(a['skill']for a in m['maps'])=={'on_path':77,'detour':8,'optional':15},'labels')
    require(m['common']+len(m['gained'])==sum(new[0]['scores'].values()) and
            m['common']+len(m['lost'])==sum(old[0]['scores'].values()),'accounting')
    a,b=[{q['name']:q for q in z}for z in (l,r)]
    for j in m['maps']:
        idx=j['id'];u,v=a[idx]['commands'],b[idx]['commands'];t=j['first']
        if t is None:require(a[idx]==b[idx],'same moves, different outcome')
        else:
            require(1<=t<=min(len(u),len(v)) and u[:t-1]==v[:t-1] and u[t-1]!=v[t-1],'bad first command')
            j['moves']=[int(u[t-1]),int(v[t-1])]
    m.update(sources=[k[0]for k in (old,new)],transitions=C(q['statuses'][0]+' -> '+q['statuses'][1]for q in m['maps']))
    return m
def book(root,equal,atlas,minima):
    s=read(root/'registration.json')['spec']
    require(read(root/'verified.json')['registration']==digest(root/'registration.json'),'not closed')
    tag='r34-384' if equal else s['name']+'-65536'
    levels=[tag]if equal else [s['name']+'-'+str(x['budget'])for x in s['budgets'] if x['budget']<=65536]
    sig=s['actor' if equal else 'ancestor']
    require(levels[-1]==tag,'point')
    cursor=sig['key'];prev=b'';seen=[];checks={};totals=C();tasks=[];last=0;allzero=0
    for target in levels:
        id_,m,raw_=decks.paired_read(root,target);t=m['identity']
        require(t['parent']==cursor and raw_.startswith(prev) and t['width']==4 and t['config']['seed']==95002,'wrong upstream')
        if equal:require(t['observed_only'] and t['fixed_groups']==384==s['limit'] and s['updates']==768,'count contract')
        else:require(t['budget']==int(target.split('-')[-1]),'threshold')
        rows=atlas[t['tasks']];block=[];stats=C();prior=0
        data=[json.loads(line)for line in raw_[len(prev):].splitlines()]
        require(data,'missing interval')
        for i,g in enumerate(data):
            prior=last
            g0=dev.rules.Arena(rows[g['task']])
            require(g['accepted'] and len(g['rides'])==4 and g['group']==1+len(seen),'group')
            for v in g['rides']:stats.update(dev.rules.audit(g0,v,minima[g['task']]))
            y=[v['actual_return']for v in g['rides']];avg=sum(y)/4
            stdev=math.sqrt(sum((a-avg)**2 for a in y)/4)
            require(g['adv']==[(a-avg)/(stdev+1e-4) for a in y],'adv')
            allzero+=int(not any(g['adv']));stats['zero_norms']+=sum(v==0 for v in g['norms'])
            block.append(g)
            flush=len(block)==16 or i+1==len(data)
            if flush:
                require(g['applied']==2*len(block) and not g['pending'] and (not equal or len(block)==16),'pool')
                stats['pools']+=1;stats['partial']+=int(len(block)!=16);block=[]
            else:require(not g['applied'] and g['pending']==4*len(block),'unexpected update')
            require(len(g['norms'])==g['applied'],'norms')
            last+=sum(v['steps']for v in g['rides'])
            require(g['commands']==last,'count')
            seen.append(g);tasks.append((g['task'],g['kind']))
        require(not block and prior<t['budget']<=last and m['end']['commands']==last and m['end']['updates']==len(seen)*2,'end')
        checks[target]=dict(steps=stats,commands_before_last=prior,commands=last,threshold=t['budget'] if not equal else None,
            over=last-t['budget']if not equal else None,groups=len(seen),updates=m['end']['updates'],receipt=id_['key'],
            last_group=[{k:v[k]for k in ('steps','w','h','status','bumps','refuels','repairs','services')}for v in seen[-1]['rides']])
        cursor=id_['key'];prev=raw_;totals.update(stats)
    if equal:
        require(len(seen)==384 and len(tasks)==s['limit']and sha(pack(tasks))==s['expected']['layout'] and
                id_['parts']['queue']==s['expected']['queue'] and totals['pools']==24 and not totals['partial'],'fixed schedule')
    info=dict(registration=digest(root/'registration.json'),boundaries=checks,summary=totals,zero_advantage=allzero,assignment=sha(pack(tasks)))
    return info,tasks
def locate(label,phase):
    if phase=='fixed':return EQ/label
    head=(X/'nominal-effect'/('offline' if phase=='fit' else 'online'))if label.endswith('P')else (X/('cross'if phase=='fit'else'online'))
    return head/label
def run(mode):
    plans={'old':['W0','A00','A01','A0P'],'fixed':['A00','A01'],'new':['W1','A10','A11','A1P'],
           'factorial':['W0','W1','A00','A01','A10','A11']}
    labels=plans[mode];equal=mode=='fixed'
    panel=dev.panel();atlas,minima=dev.rules.materials();f=compare_fn(panel)
    dest=OUT/mode
    results={};summaries={};paired={};bindings={};ledgers={};orders={}
    def add(k,p,tag):
        if k not in results:
            results[k]=point(panel,p,tag)
            bindings[k]=results[k][0]
    def pair(a,b):
        if (a,b)in paired:return
        x=pairing(panel,results[a],results[b],f)
        fn=dest/(a+'--'+b+'.json')
        h=save(fn,x)
        summaries[a+'--'+b]=dict(file=h,identical=x['identical'],common=x['common'],gained=len(x['gained']),lost=len(x['lost']),skills=[x['left'],x['right']])
        paired[a,b]=h
    for label in labels:
        fit=locate(label,'fit');t=read(fit/'registration.json')['spec']
        run=locate(label,'fixed'if equal else'online')
        result,tasks=book(run,equal,atlas,minima);ledgers[label]=result;orders[label]=tasks
        for n in t['dev']:add(label+'-'+str(n),fit,label+'-'+str(n))
        endpoint=label+'-'+str(8192 if label.startswith('W')else 24576)
        tag='r34-384'if equal else read(run/'registration.json')['spec']['name']+'-65536'
        add(label,run,tag)
        source=read(run/'registration.json')['spec']['actor'if equal else 'ancestor']
        require(bindings[endpoint]['key']==source['key']and bindings[endpoint]['weights']==source['weights'],'prescribed donor')
        pair(endpoint,label)
        if equal:
            normal=locate(label,'online')
            add('orig-'+label,normal,read(normal/'registration.json')['spec']['name']+'-65536')
            pair('orig-'+label,label)
    sampling={}
    for i,a in enumerate(labels):
        for b in labels[i+1:]:
            if a[0]!=b[0]:continue
            for n in read(locate(a,'fit')/'registration.json')['spec']['dev']:pair(a+'-'+str(n),b+'-'+str(n))
            pair(a,b)
            dif=[j for j,(u,v)in enumerate(zip(orders[a],orders[b]),1)if u!=v]
            sampling[a+'--'+b]=dict(compared_positions=min(len(orders[a]),len(orders[b])),different_positions=len(dif),
                                     first=dif[0]if dif else None,counts=[len(orders[a]),len(orders[b])])
            if equal:require(orders[a]==orders[b],'not paired')
    rep=dict(check=digest(HERE),dependencies=[digest(X/n)for n in ('online112.py','devproof112.py','walkproof112.py','reissue112.py')],
        labels=digest(dev.OUT/'panel.json'),endpoints=bindings,spent=ledgers,pairs=summaries,sampling=sampling)
    save(dest/'verified.json',rep)
    print(name(dest),sampling)
    print({k:(v['common'],v['gained'],v['lost'],v['identical'])for k,v in summaries.items()if '-'not in k.replace('--','')})
if __name__=='__main__':run(sys.argv[1])
