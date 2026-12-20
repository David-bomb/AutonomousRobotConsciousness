"""M-34. Recover authors of 'previous' from three disjoint train-only stores, without altering tensors."""
from scope112 import *
import cutlist112
import collections,zlib,copy
ENTRY=Path(__file__);BASE=X/'checks/route-authors'/digest(ENTRY)[:10]
INDEX=X/'checks/issued-census'/digest(X/'census112.py')[:10]
DRAWS=X/'checks/draw-attribution/c20643a44b'
STU=X/'checks/student-draws'/digest(X/'studentproof112.py')[:10]
SIDE=X/'checks/side-attribution'/digest(X/'sideorigin112.py')[:10]/'live'
CHANGE=X/'checks/llds-ppo-use/0e940de27c/after/verified.json'
SOURCE=('source_branch','source_group','source_ride')
def training(what):
    home=X/what
    proof=read(home/'verified.json')
    require(proof['registration']==digest(home/'registration.json'),'registration '+what)
    for arm in 'AB':
        require(read(home/arm/'done.json')==proof==read(home/'sync'/arm/'complete.json'),'receipt')
        f=home/arm/'data.z'
        require(digest(f)==proof['encoded'],'material')
        raw=zlib.decompress(f.read_bytes())
        require(sha(raw)==proof['raw'],'contents')
        if what=='experience':
            f=home/arm/'selected.z'
            require(digest(f)==proof['detail']['data'],'selected')
            raw=zlib.decompress(f.read_bytes())
    return json.loads(raw)
def signatures(core,extra,more):
    book={}
    for t,v in core.items():
        rec={k:x for k,x in v.items()if k not in SOURCE}
        book[t]=dict(origin='W1',author=v['source_branch'],pointer=[v['source_group'],v['source_ride']],route=sha(pack(rec)),record=rec)
    for source,items in [('expansion',extra),('reexplore',more)]:
        for t,v in items.items():
            require(t not in book,'duplicate origin')
            rec=v['native']
            field='entry'if source=='expansion'else'trial'
            require(set(v)&{'entry','trial'}=={field},'which locator')
            book[t]=dict(origin=source,author=source+'/'+v['arm'],pointer=[v['source'],v['phase'],field,v[field]],route=sha(pack(rec)),record=rec)
    return book
def recover(t,row,book):
    r=row['record']
    require(r['success'] and r['steps']==len(r['commands']),'not a terminal route')
    if row['source']=='previous':
        require(t in book and book[t]['record']==r and book[t]['route']==sha(pack(r)),'wrong route')
        return {k:x for k,x in book[t].items()if k!='record'}
    require(row['source']!='original680','collapsed role')
    author=row['locator'][0] if row['source']=='online'else row['source']
    return dict(origin=row['source'],author=author,pointer=row.get('locator'),route=sha(pack(r)))
def verify(book,rows,assignments):
    require(set(rows)==set(assignments),'assigned IDs')
    for t,v in rows.items():require(recover(t,v,book)==assignments[t],'author')
def controls(book,pool,attrs):
    q=[t for t,v in pool.items()if v['source']=='previous'];neg={}
    for kind in ('W1','expansion','reexplore'):
        t=next(t for t in q if attrs[t]['origin']==kind)
        for key in ('map','route','author','index','drop'):
            a={t:copy.deepcopy(pool[t])};b={t:copy.deepcopy(attrs[t])}
            if key=='map':a[t]=pool[next(k for k in q if k!=t)]
            if key=='route':
                r=a[t]['record'];r['commands']=str((int(r['commands'][0])+1)%8)+r['commands'][1:]
            if key=='author':b[t]['author']+='-modified'
            if key=='index':b[t]['pointer']=[-1]
            if key=='drop':del b[t]
            try:verify(book,a,b)
            except ValueError as ex:neg[kind+'/'+key]=str(ex)
            else:raise ValueError('invalid attribution accepted')
    return neg
def usage(core,live):
    signals={};records={}
    for k in ['W1','A11']:
        f=DRAWS/(k+'.json');v=read(f);records[name(f)]=digest(f)
        require(core.keys()==v['selected'].keys(),'draw ID')
        for t,r in core.items():
            p=v['selected'][t]
            require([r[c]for c in SOURCE]==[p['branch'],p['group'],p['member']] and r['steps']==p['steps'],'draw locator')
        signals[k]={t:sum(r['draws'])for t,r in v['selected'].items()}
        require(sum(signals[k].values())==v['native']==786432,'native totals')
    for k in ['S37','H29','prior','chosen']+(['S38']if live else[]):
        f=STU/(k+'-addresses.json');r=STU/(k+'.json')
        payload=read(f);report=read(r)
        require(report['evidence']==digest(f)and report['check']==digest(X/'studentproof112.py'),'student proof')
        records.update({name(f):digest(f),name(r):digest(r)})
        counts=payload['native'];require(not counts.keys()-core.keys()and sum(counts.values())==report['native'],'native labels')
        signals[k]=counts
    return signals,records
def stage(mode):
    require(mode in ('initial','inventory','live'),'stage')
    notes=read(CHANGE)['comparison'];require(notes['old']==sha(pack(training('experience')['native'])),'fixed bank')
    core=training('experience')['native'];large=training('expansion')['wins'];later=training('reexplore')['wins']
    book=signatures(core,large,later);first=training('refresh')['best'];live=mode=='live'
    pool=first if mode=='initial' else training('inventory')['best']
    metrics=['W1','expansion','reexplore']
    routes={t:recover(t,v,book)for t,v in pool.items()};verify(book,pool,routes)
    for t,v in routes.items():
        if v['origin'] in metrics:require(pool[t]==first[t],'retained path not in first selection')
    if mode=='initial':require(len(routes)==600,'initial pool')
    else:require(read(BASE/'initial/verified.json')['code']==digest(ENTRY),'initial')
    tests=controls(book,pool,routes)
    draw,artifacts=usage(core,live)
    sources={k for k in read(INDEX/'scope.json')['candidates']if k.startswith('llds-')or '-ppo-'in k or '-retry-anchor-'in k}
    require(len(sources)==18,'audit source roles')
    labels={}
    if live:
        proof=read(SIDE/'verified.json');p=SIDE/'issued.json'
        require(proof['by_task']==digest(p)and proof['inventory']==sha(pack(pool))and proof['signed_student']==digest(STU/'S38.json'),'joined S38')
        payload=read(STU/'S38-addresses.json')
        for t,v in read(p).items():
            ref=routes[t]
            require(v['hits']==payload['side'].get(t,0)and v['journey']==ref['route']and
                    v['source']==('previous'if ref['origin'] in metrics else ref['author']),'side record')
            labels[t]=v['hits']
        require(sum(labels.values())==49152,'side issues')
        for p in (p,SIDE/'verified.json'):artifacts[name(p)]=digest(p)
    buckets=collections.Counter();hits=collections.Counter()
    for t,v in routes.items():
        buckets[v['origin']]+=1;hits[v['origin']]+=labels.get(t,0)
    by={}
    for z in sorted(sources):
        ids=[t for t,r in core.items()if r['source_branch']==z]
        allkeys=sorted(t for t,v in routes.items()if v['author']==z)
        by[z]=dict(winners=ids,issued={k:sum(c.get(t,0)for t in ids)for k,c in draw.items()},pool=allkeys,
                decisions=[t for t in allkeys if t in labels],side=sum(labels.get(t,0) for t in allkeys)if live else None)
    affected={}
    for t,(a,b)in notes['impact'].items():
        require(core[t]==a and a['commands']!=b['commands'] and t in pool,'route identifiers')
        affected[t]=dict(name=a['name'],orders={k:m.get(t,0)for k,m in draw.items()},match_old=a['commands']==pool[t]['record']['commands'],
            match_new=b['commands']==pool[t]['record']['commands'],author=routes[t]['author'],decision=t in labels if live else None,
            side=labels.get(t,0)if live else None)
    dest=BASE/mode
    take=['experience','expansion','reexplore','refresh']+([] if mode=='initial'else['inventory'])
    for p in [INDEX/'scope.json',CHANGE,ENTRY,Path(cutlist112.__file__),*[X/k/'verified.json'for k in take]]:artifacts[name(p)]=digest(p)
    result=dict(code=digest(ENTRY),evidence=artifacts,mode=mode,negative=tests,sources=by,affected=affected,totals=buckets,
        hits=hits if live else None,pool=sha(pack(pool)),metadata=save(dest/'rows.json',routes),
        definition='W1/expansion/reexplore are disjoint origins of previous. Native issues and S38 side-label issues are separate. No per-draw causal inference.')
    print(name(dest),save(dest/'verified.json',result),dict(buckets),dict(hits),len(tests),flush=True)
if __name__=='__main__':stage(sys.argv[1])
