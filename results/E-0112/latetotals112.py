"""H-04/H-16/M-38. Inspect terminal generations, actual rows, signal, roles and matched GRPO batches.
Only signed training tapes and existing E-0018 results. No evaluation, fitting or fallback.
"""
from scope112 import *
import cutlist112
import collections,math
from functools import lru_cache
import progressive112 as seq,reopen112 as ro,workmatched112 as work
import servicepath112 as sp
m=work.m
j=work.j
ENTRY=Path(__file__)
BASE=X/'checks/late-totals'/digest(ENTRY)[:10]
SCHEMES=('own','held','fixed','return','matched-return',*[str(i)for i in range(10)])
def summary_metric(v):
    require(all(math.isfinite(x)and x>=0 for x in v),'invalid gradient')
    return dict(count=len(v),nonzero=sum(x>0 for x in v),maximum=max(v,default=0),digest=sha(pack(v)))
def online(rows,meta):
    require(meta['groups']==len(rows),'groups')
    commands=updates=pending=0;norms=[];signature=[];calls=attention=delta=variable=0
    for i,r in enumerate(rows,1):
        require(r['group']==i and r['accepted'] and len(r['rides'])==len(r['adv'])==4,'group alignment')
        require(all(len(y['commands'])==y['steps']for y in r['rides']),'physical lengths')
        commands+=sum(y['steps']for y in r['rides'])
        pending+=1
        if r['applied']:
            require(r['applied']==2*pending,'minibatch')
            pending=0;calls+=1
        updates+=r['applied']
        require(updates==r['updates'] and len(r['norms'])==r['applied'] and r['commands']==commands and
                0<=pending<16 and r['pending']==4*pending,'cost')
        attention+=sum(v!=0 for v in r['adv'])
        variable+=int(r['varying']);delta+=int(r['kind']=='retry')
        signature.append([r['task'],r['kind'],r['applied'],r['pending']])
        norms+=r['norms']
    require(not pending and commands==meta['commands']and updates==meta['updates']==2*len(rows),'end')
    return norms,dict(groups=len(rows),tasks=len({v[0]for v in signature}),retries=delta,order=sha(pack(signature)),
                      batches=calls,advantages=attention,varying=variable)
def batches(rows,k,meta,last,previous):
    draws=0;norms=[]
    for i,r in enumerate(rows,last+1):
        require(r['step']==i and math.isfinite(r['loss']),'optimizer step')
        norms.append(r['norm'])
        if k in ('A47','S47','N49','U46'):
            require(r['range']==[0,meta['draws']//meta['updates']],'incomplete full table')
            draws+=r['range'][1]
        else:
            require(len(r['indices'])==96,'minibatch width')
            draws+=96
    require(meta['updates']==last+len(rows)and meta['draws']==previous+draws,'update ledger')
    return norms
def inspect_neurons(home,k,t,node,st,parent,teacher):
    src=t.get('inputs',{})
    if k=='T46':
        report=read(home/'activation.json')
        require(digest(home/'activation.json')==src['activation']and read(home/'T46-inputs.json')==src,'T46 inputs')
        active=report['hits'];u=src['units'];slots=src['slots']
        silent=[i for i in range(128)if all(a[i]==0 for a in active.values())]
        require(len(active)==4 and all(len(a)==128 for a in active.values())and silent==report['silent']and
            set(u)<=set(silent) and len(set(u))==len(u)==16 and len(set(slots))==7 and
            slots==j.shape112.slots(u),'inactive units and roles')
        return dict(units=u,slots=slots,inactive=len(silent),active_old=len(report['old_now_active']),rows=report['rows'])
    if k in ('A47','S47','W48','N49'):
        data=src['data'];fixed=src['source']=='fixed_labels'
        require(t['initial']==parent['weights']and 0<=data['mismatch']<=data['rows'],'panel parent')
        result=dict(positions=data['rows'],mismatch=data['mismatch'],units=src['units'],source=src['source'])
        if k=='W48':
            roles=data['choices'];chosen=[v['unit']for v in roles]
            require(data['units']==src['units'] and chosen==j.shape112.slots(src['units'])and len(chosen)==7 and
                [{'j':z['j'],'rate':z['rate']}for z in roles]==src['rule']['roles']and data['first']==960,'seven roles')
            result.update(slots=chosen,late_activation=sum(data['activation']),changed=data['changed'],thresholds=[v['shift']for v in roles])
        elif k=='N49':
            info=data['teacher']
            require(info['first']+info['later']==info['known_alternative']+info['off_mask']==data['mismatch'],'teacher scope')
            result.update(first=info['first'],wins=info['on_wins'],unmeasured=info['off_mask'],roles=j.shape112.slots(src['units']))
        elif k=='S47':require(data['kind'].startswith('rescue only on failures'),'rescue')
        if not fixed and k!='N49':require(not data['mismatch'],'native action mismatch')
        if not fixed and k=='W48':require(not result['late_activation'],'reuse of active unit')
        return result
    if k=='U46':
        a=src['usage'];labels=src['labels'];init=a['initial']
        require(src['native']['parent']==parent['weights'] and 2*a['pairs']==labels['changed']and
            a['native']+labels['rows']==a['examples']and not any(init[k]for k in ('damaged_plain','damaged_native','first_two_correct','both')),'own service masks')
        return dict(pairs=a['pairs'],steps=labels['rows'],native=a['native'],examples=a['examples'],initial=init)
    if k=='E50':
        fold=src['fold']['a'];take=fold['take'];spare=fold['spare']
        require(t['teacher']==teacher['key'] and src['panel']['parent']==parent['weights'] and
            not (fold['first']or fold['later'])and len(set(take))==16 and set(spare)<=set(take) and
            not (set(src['units'])&set(take))and fold['exclude']==src['units'],'E50 common inputs')
        return dict(unit=st['unit'],units=src['units'],positions=fold['total'],spare=spare,fit=st['fit'],swaps=st['start_after'],teacher=st['changed_by_teacher'])
    return {}

def contract_files(home,k):
    candidates=list(home.glob(k+'-*/contract.json'))
    u={}
    for path in candidates:
        cfg=read(path);b=cfg.get('nominal',cfg['budget'])
        require(b not in u and cfg['branch']==path.parent.name,'ambiguous '+name(path))
        u[b]=path
    require(sorted(u)==j.schedule()[k]['thresholds'],'missing generation '+name(home)+' '+k)
    return [u[b]for b in sorted(u)]
@lru_cache(maxsize=256)
def ledger(home,k,prior,net,teacher,expected):
    rule=j.schedule()[k];keys=[];last=draws=0;metric=[];prev=None;clock={};bounds=[]
    original=prior
    for path in contract_files(home,k):
        cfg=read(path);step=cfg.get('nominal',cfg['budget'])
        require(cfg['parent']==prior and cfg['seed']==rule['seed'] and
                (prev is None or prev==cfg['registration']),'initial contract '+name(path))
        prev=cfg['registration'];output=j.obtain(path.parent,cfg)
        point,state,tape,ext=output
        require(point['identity']==cfg and point['end']==state['counters'] and j.initial_weights(state['net'])==point['weights'],'generation')
        keys.append(dict(locus=name(path),sha=digest(path),receipt=j.receipt(point)))
        rows=[json.loads(line)for line in tape.splitlines()]
        end=point['end'];prior=point['semantic']
        if 'settings'in rule:
            require(cfg['config']['initial']==net,'online donor')
            metric,clock=online(rows,end)
            bounds.append([step,len(rows),clock['order']])
        elif k in ('W48','E50'):
            require(step==end['updates']==0 and len(rows)==1,'synthesis')
        else:
            metric.extend(batches(rows,k,end,last,draws))
            require(end['updates']==step,'training point')
            last,draws=step,end['draws']
    require(prior==expected,'release')
    meta=inspect_neurons(home,k,cfg,point,ext,dict(weights=net),dict(key=teacher))
    if k=='R46':meta['units']=cfg.get('options',cfg)['units']
    summary=summary_metric(metric)
    require(summary['count']==end['updates'],'number of optimizer steps')
    return dict(stage=k,role=meta,parent=original,points=keys,cost=end,clock=clock,ordering=bounds,gradient=summary)
def primary(k):
    return j.WAY/k/'A',m.live_dev(k),read(j.WAY/k/'verified.json')['proof']
def paired(k,root,expected):
    p=root/k;v=read(p/'verified.json')
    require(digest(p/'verified.json')==expected and digest(p/'dev.json')==v['receipt']['dev']['tape'] and
            digest(p/'freeze.json')==v['freeze'],'record')
    return p,read(p/'dev.json'),v['receipt']['receipt']
def locate(s,k):
    if s=='own' or k=='R39':return primary(k)
    if s=='held':
        return m.OLD/k,m.original_dev('joint',k),read(m.OLD/'verified.json')['stages'][k]['proof']['receipt']
    if s=='fixed':
        d=j.RECHECK/k;t=read(d/'verified.json')['fixed']
        require(digest(d/'fixed/dev.json')==t['dev']['tape'],'fixed scores')
        return d/'fixed',read(d/'fixed/dev.json'),t['receipt']
    if s in ('return','matched-return'):
        if k not in m.alt.TAGS:return primary(k)
        if s=='matched-return':
            alt=work.BASE/'return';tab=read(alt/'verified.json')
            if k in tab['replayed']:return paired(k,alt,tab['records'][k])
        return m.alt.RUN/'A'/'assessment'/k,m.original_dev('return',k),read(m.alt.RUN/'verified.json')['endpoints'][k]['signature']
    return seq.proof(int(s),k)
def place(k,d):
    if d==j.WAY/k/'A':return d
    if d==m.alt.RUN/'A'/'assessment'/k:return m.alt.RUN/'A'
    if d.name=='fixed':return d.parent/('control' if k=='T46'else'hist')
    if 'settings' in j.schedule()[k] and d!=m.OLD/k:return d/'matched'
    return d/('joint' if k=='T46'else'hist')
def measure(s):
    require(s in SCHEMES,'selection')
    ref=primary('R39')[2];actors={'R39':ref};report={};totals=collections.Counter()
    if s in ('held','fixed'):
        control=read(ro.BASE/('joint.json' if s=='held' else 'fixed.json'))
        require(len(control['actors'])==(20 if s=='held'else 9),'read-only evidence')
    own=s=='own'
    if not own:
        base=read(BASE/'own.json')['stages']
        units=base['T46']['role']['units']
    for k in (seq.SOURCES if s=='fixed'else seq.STAGES):
        d,dev,cert=locate(s,k);path=place(k,d)
        if s=='fixed':parent=primary(j.PREV[k])[2]
        else:parent=actors[j.PREV[k]]
        teacher=actors.get('U46',{}).get('key','') if k=='E50'else''
        v=ledger(path,k,parent['key'],parent['weights'],teacher,cert['key'])
        require(v['points'][-1]['receipt']==cert,'receipt '+s+'/'+k)
        if k=='T46'and s!='fixed':units=v['role']['units']
        if k in ('T46','R46','A47','S47','W48','N49','E50'):require(v['role']['units']==units,'role continuity')
        actors[k]=cert
        grade=work.confirm_dev(dev)
        categories=collections.Counter()
        for row in dev:
            view,_=sp.inspect(row,work.arena()[row['name']]);categories[view['skill']+'/'+view['category']]+=1
        comparisons=j.online112.compare(dev,m.live_dev(k))
        changes={q:comparisons[q]for q in ('left','right','common','identical','gained','lost')}
        if own:require(comparisons['identical']==100,'primary')
        elif s!='held'and s!='return':
            require(base[k]['ordering']==v['ordering'] and base[k]['cost']['updates']==v['cost']['updates'],'batch order '+s+'/'+k)
        report[k]=dict(v,delta=changes,by_class=dict(categories),wins=grade.get('success',0),moves=grade['steps'],dev=sha(pack(dev)))
        for c in ('commands','groups','updates','draws'):totals[c]+=v['cost'].get(c,0)
        totals['gradient']+=v['gradient']['nonzero'];totals['markers']+=len(v['points'])
        totals['retries']+=v['clock'].get('retries',0)
    if s!='fixed':require(set(actors)==set(j.NET_ORDER),'missing phase')
    doc=dict(code=digest(ENTRY),protocol=s,initial=ref,stages=report,totals=dict(totals))
    print(s,name(BASE),save(BASE/(s+'.json'),doc),dict(totals),flush=True)
if __name__=='__main__':
    j.cpu_only()
    with ro.no_training():
        for label in sys.argv[1:]:measure(label)
