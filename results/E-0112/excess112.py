"""M-19. First crossing of each registered threshold on complete group tapes.
Never add intermediate overshoots to an end-of-branch exposure total.
"""
from scope112 import *
import collections,math,reissue112 as taps
C=collections.Counter
HERE=Path(__file__)
OUT=X/'checks/overshoot'/digest(HERE)[:10]
BASE=X/'checks/issued-census'/digest(X/'census112.py')[:10]
def one(a,p,expected):
    location=X/p['folder']
    tags=[]
    if p['folder']=='supply/peak':
        settings=read(location/'registration.json')['spec']
        seq={v['reference']:v['budget']for v in settings['active'][a]}
    else:seq={n:n for n in p['calls']}
    require(list(seq)==p['calls']and list(seq.values())==sorted(set(seq.values())),'budget order')
    tape=b'';prev=None;steps=0;g=0;u=0;cases={};counts=C()
    for ref,budget in seq.items():
        key=a+'-'+str(budget)
        sig,m,d=taps.paired_read(location,key)
        meta=m['identity']
        require(meta['budget']==budget and meta['prefix']==sha(tape)and d.startswith(tape)and steps<budget,'prefix')
        require(not prev or meta['parent']==prev,'ancestor')
        if expected:require(expected['cuts'][str(ref)]['key']==sig['key'],'census')
        cap=0;last=0;lengths=[];modes=C();by_status=C();width=meta['width']
        for line in d[len(tape):].splitlines():
            item=json.loads(line);v=item['rides'];last=steps;g+=1
            require(len(v)==width and item['group']==g and steps<budget,'second crossing')
            lengths=[];cap=0;modes=C();by_status=C()
            for r in v:
                b=r['steps'];limit=8*r['w']*r['h']
                require(len(r['commands'])==b>0 and b<=limit,'route')
                require(r['status']!='LIMIT'or b==limit,'missing time')
                lengths.append(b);cap+=limit;steps+=b;by_status[r['status']]+=b
                modes.update({r['status']:1})
                counts.update(rides=1,steps=b,exhausted=int(r['status']=='LIMIT'),limited=b if r['status']=='LIMIT'else 0)
            u+=len(item['norms'])
            require(steps==item['commands']and item['updates']==u,'counter')
        require(lengths and last<budget<=steps<budget+cap and steps-last==sum(lengths)and
            (m['end']['commands'],m['end']['groups'],m['end']['updates'])==(steps,g,u),'end')
        cases[str(ref)]=dict(key=sig['key'],previous=last,registered=budget,actual=steps,commands_over=steps-budget,
            fraction=(steps-budget)/budget,last_lengths=lengths,limit_sum=cap,ending=modes,commands_by_cause=by_status,
            group=g,updates=u,entry=m['identity']['parent'])
        prev=sig['key'];tape=d
    end=cases[str(p['budget'])]
    require(counts['steps']==steps,'cumulative')
    return dict(folder=p['folder'],cuts=cases,end=end,exposure=counts)
def run(mode):
    p=read(BASE/'scope.json')
    if mode=='all':
        audit=read(BASE/'verified.json')
        require(set(p['candidates'])==set(audit['reports']),'scope')
    else:require(mode=='partial','mode')
    stats=C();summ=C();by_width=collections.defaultdict(C);ordered=[];allpoints=[];runs={}
    for title,entry in p['candidates'].items():
        folder=X/entry['folder'];prior=None
        if mode=='partial':
            if not (folder/'verified.json').is_file():
                if entry['folder']!='first'or not all((folder/s/'reads'/(title+'.json')).is_file()for s in 'AB'):continue
        else:
            report=BASE/'branches'/(title+'.json')
            require(digest(report)==audit['reports'][title],'report')
            prior=read(report)
        body=one(title,entry,prior);finish=body['end']
        runs[title]=save(OUT/'records'/(title+'.json'),body)
        stats.update(body['exposure'])
        stats.update(sources=1,reference=entry['budget'],actual_budget=finish['registered'],over=finish['commands_over'],
             groups=finish['group'],updates=finish['updates'],last_limit=int(bool(finish['ending']['LIMIT'])))
        ordered.append((finish['fraction'],title,finish['commands_over']))
        for point,d in body['cuts'].items():
            attrs=dict(cuts=1,excess_01=d['fraction']>=.01,excess_05=d['fraction']>=.05,excess_10=d['fraction']>=.1,
                       last_with_limit=int(bool(d['ending']['LIMIT'])),at_limit=d['ending']['LIMIT'])
            summ.update(attrs);by_width[len(d['last_lengths'])].update(attrs)
            allpoints.append((d['fraction'],title,point,d['commands_over']))
    require(stats['steps']==stats['over']+stats['actual_budget'],'do not count intermediate residue')
    if mode=='all':
        require(stats['sources']==161 and summ['cuts']==345 and stats['reference']==p['budgets'],'completeness')
        require(all(audit['actual'][k]==stats[k]for k in ('groups','updates'))and audit['actual']['commands']==stats['steps'],'physical totals')
    results=dict(scope=digest(BASE/'scope.json'),files=runs,code=digest(HERE),dependency=digest(Path(taps.__file__)),mode=mode,
        final_totals=stats,points=summ,point_counts_by_width=by_width,largest_final_fractions=sorted(ordered,reverse=True)[:12],
        largest_point_fractions=sorted(allpoints,reverse=True)[:12],caveat='Only terminal excess per branch contributes to the total. Counted commands are the physical record of training exposure, not policy forwards or updates.')
    dest=OUT/('verified.json'if mode=='all'else 'partial-'+sha(pack(runs))[:12]+'.json')
    save(dest,results);print(name(dest),dict(stats),dict(summ),sorted(ordered,reverse=True)[:2])
if __name__=='__main__':run(sys.argv[1])
