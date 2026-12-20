"""M-14, M-18, M-21. Reconcile active advantage inputs, whole fit calls and reported gradient norms.
One authenticated terminal tape per supplier, all earlier physical boundaries retained.
"""
from scope112 import *
import reissue112 as taps
import collections,math,zlib
HERE=Path(__file__)
OUT=X/'checks/fit-groups'/digest(HERE)[:10]
INDEX=X/'checks/issued-census'/digest(X/'census112.py')[:10]
EXACT=X/'checks/choice-loss'/digest(X/'decisioncheck112.py')[:10]
RETENTION=X/'checks/preservation'/digest(X/'preserve112.py')[:10]
C=collections.Counter
def batch():
    return dict(signal=0,n=0,wins=0,runs=0)
def branch(key,source,book):
    route=X/source['folder']
    end=book['cuts'][str(source['budget'])]
    require(book['branch']==key and route==D/book['folder'] and digest(route/'registration.json')==book['registration'],'entry')
    token=end['source'];mark,m,raw=taps.paired_read(route,token)
    require(sha(raw)==end['raw'] and mark['key']==book['receipt']==end['key'],'evidence')
    cfg=m['identity']['config'];method=cfg['method'];width=cfg['group'];starts=cfg.get('starts_per_batch',1)
    special=source['folder']=='roads/decision'
    if special:
        d=read(EXACT/(token+'.json'))
        require(d['key']==mark['key'] and d['effective']==digest(EXACT/(token+'.z')),'choice proof')
        observed=json.loads(zlib.decompress((EXACT/(token+'.z')).read_bytes()))
    boundaries={v['actual']:v for v in book['cuts'].values()}
    require(len(boundaries)==len(source['calls']),'cut order')
    count=C();mom=batch();stream=hashlib.sha256();seen=set();pending=[];examples={};steps=0
    for i,line in enumerate(raw.splitlines(keepends=True),1):
        stream.update(line)
        g=json.loads(line);adv=g['adv'];r=g['rides'];grad=g['norms']
        require(i==g['group'] and len(adv)==width*int(g['accepted']) and len(r)==width,'group')
        if special:
            w=[v['decision']['weight']for v in r]
            exact=[v['decision']['advantage']for v in r]
            o=observed[i-1]
            require(o['index']==i and o['task']==g['task'] and o['effective']==sha(pack(exact)) and
                    o['generic']==sha(pack(adv)) and o['weights']==w,'choice rows')
            count['different_fields']+=int(exact!=adv)
            adv=exact
        require(all(math.isfinite(a) for a in adv)and all(math.isfinite(a)and a>=0 for a in grad),'finite')
        count.update(groups=1,rides=width,accepted=g['accepted'],varying=g['varying'],wins=g['wins'],
                     effective_groups=int(any(adv)),effective_elements=sum(a!=0 for a in adv),
                     positive_updates=sum(x>0 for x in grad),updates=len(grad),attempts_without_finish=int(g['wins']==0))
        if g['accepted']:
            pending.append(i)
            mom['n']+=1;mom['signal']+=int(any(adv));mom['wins']+=g['wins'];mom['runs']+=len(adv)
        at=g['commands']in boundaries
        flush=bool(pending and (mom['n']>=starts or at))
        require(len(grad)==g['applied'] and g['updates']==count['updates'] and
                g['pending']==(0 if flush else mom['runs'])and (flush or not grad),'fit boundary')
        if flush:
            hot=any(grad);empty=not mom['signal'];final_zero=not any(adv)
            cause='earlier_groups' if hot and final_zero and not empty else 'zero_vector' if hot and empty else 'other'
            count.update(calls=1,pooled=int(len(pending)>1),with_grad=int(hot),zero_norm_calls=int(not hot),
                         zero_input_calls=int(empty),zero_input_with_grad=int(empty and hot),
                         zero_input_nonzero_updates=sum(x>0 for x in grad)if empty else 0,
                         trailing_zero_with_grad=int(final_zero and hot),earlier_groups_with_grad=int(cause=='earlier_groups'),
                         no_wins_with_grad=int(not mom['wins']and hot),partial=int(len(pending)<starts),fit_groups=len(pending))
            if cause!='other'and cause not in examples:
                examples[cause]=dict(indices=pending,signal=mom['signal'],wins=mom['wins'],updates=len(grad),positive=sum(x>0 for x in grad))
            pending=[];mom=batch()
        if at:
            require(not pending and stream.hexdigest()==boundaries[g['commands']]['raw'],'physical cutoff')
            seen.add(g['commands'])
        require(g['commands']-steps==sum(t['steps']for t in r),'steps')
        steps=g['commands']
    require(seen==set(boundaries)and not pending and count['accepted']==count['fit_groups']and
            count['trailing_zero_with_grad']==count['earlier_groups_with_grad']+count['zero_input_with_grad'],'coverage')
    other=book['actual']
    require(steps==other['commands']and all(count[k]==other[k]for k in ('groups','wins','updates','accepted','varying')) and
        count['positive_updates']==other['nonzero_updates']and count['zero_norm_calls']==other['flush_no_grad'] and count['calls']==other['flushes'],'counts')
    if special:
        require(count['different_fields']==d['different_diagnostics']and count['effective_groups']==d['totals']['weighted_nonzero'] and
                count['with_grad']==d['totals']['positive_gradient'] and len(observed)==count['groups'],'specialized loss')
    else:
        require(count['effective_groups']==other['signal_groups'] and count['effective_elements']==other['nonzero_advantages'] and
                count['trailing_zero_with_grad']==other['no_current_signal_with_batch_gradient'],'generic signal')
    return dict(branch=key,checkpoint=mark['key'],data=end['raw'],special=special,method=method,starts=starts,
                actual=count,examples=examples,steps=steps,cuts=len(seen))
def main(mode):
    require(mode in ('pilot','existing','all'),'mode')
    index=read(INDEX/'scope.json')
    if mode=='all':
        census=read(INDEX/'verified.json')
        require(census['scope']==digest(INDEX/'scope.json') and len(census['reports'])==161,'scope')
        keep=read(RETENTION/'all.json')
    total=C();by_method=collections.defaultdict(C);by_width=collections.defaultdict(C);files={};anomalies={}
    for key,entry in index['candidates'].items():
        if mode=='pilot'and entry['folder']!='roads/decision':continue
        region=INDEX/'branches'/(key+'.json')
        if mode=='existing'and not region.exists():continue
        if mode=='all':require(digest(region)==census['reports'][key],'bound census')
        summary=branch(key,entry,read(region))
        c=summary['actual'];family='decision'if summary['special']else summary['method']
        if mode=='all'and family=='llds':
            report=RETENTION/'runs'/(key+'.json')
            require(digest(report)==keep['reports'][key]and read(report)['statistics']['zero_with_gradient']==c['zero_input_with_grad'],'LLDS scope')
        if family!='llds'and c['zero_input_with_grad']:anomalies[key]=summary['examples']['zero_vector']
        total.update(c);total.update(branches=1,commands=summary['steps'],cuts=summary['cuts'])
        by_method[family].update(c);by_width[summary['starts']].update(c)
        files[key]=save(OUT/'branches'/(key+'.json'),summary)
        if len(files)%20==0:print(len(files),total['groups'],flush=True)
    if mode=='pilot':require((total['groups'],total['rides'],total['calls'])==(562,17984,73),'decision controls')
    if mode=='all':require(total['cuts']==345 and all(total[k]==census['actual'][k] for k in ('updates','groups','commands','branches')),'full')
    target=OUT/(mode+('-'+sha(pack(files))[:10]if mode=='existing'else '')+'.json')
    save(target,dict(index=digest(INDEX/'scope.json'),script=digest(HERE),reader=digest(Path(taps.__file__)),reports=files,
         scope=mode,totals=total,by_method=by_method,by_starts=by_width,other_zero_vector=anomalies,
         meaning='advantage input per accepted group. Gradients are recorded norms per optimizer batch. Earlier contributing groups do not imply causal effect on weights or actions.'))
    print(name(target),dict(total),list(anomalies)[:6])
if __name__=='__main__':main(sys.argv[1])
