from align110 import *
import csv
COMPARISONS=Z/'paired'
bankdev=F/'service-diagnosis-dev-20261215'
labels=bankdev/'required-dev.csv'
checked=read(bankdev/'breakdown.json')
check(checked['dev']==digest(DEV) and checked['csv']==digest(labels),'dev labels')
names={r['name']for r in lines(DEV)}
required={r['Карта dev']:r['Условие']for r in csv.DictReader(labels.read_text('utf-8-sig').splitlines(),delimiter=';') if r['Модель']=='M1'}
detour={k for k,v in required.items()if v=='detour'}
check(len(names)==100 and set(required)<=names and len(required)==85 and len(detour)==8,'dev groups')
@lru_cache(maxsize=240)
def outcomes(folder):
    panel=read(folder/'dev/rides.json')
    x={z['name']:z for z in panel}
    check(len(panel)==100 and set(x)==names,'E-0018 only')
    return x
def wins(x):return {n for n in x if x[n]['success']}
def diff(x,y):
    a=wins(x)
    b=wins(y)
    return dict(a=len(a),b=len(b),both=len(a&b),lost=sorted(a-b),gained=sorted(b-a),same_actions=sum(x[k]['commands']==y[k]['commands']for k in x),
        changed={k:[x[k]['status'],y[k]['status']]for k in sorted(x) if x[k]['status']!=y[k]['status']})
def numbers(folder):
    x=outcomes(folder)
    w=wins(x)
    return dict(score=len(w),detour=len(w&detour),on_path=len((w&set(required))-detour),other=len(w-set(required)),
        detour_ids=sorted(w&detour),wins=sorted(w),status=dict(Counter(v['status']for v in x.values())),commands=sum(v['steps']for v in x.values()),rides=digest(folder/'dev/rides.json'))
def tensor_delta(l,r):
    a=frozen(l)['state']
    b=frozen(r)['state']
    delta={k:int((v!=b[k]).sum()) for k,v in a.items()}
    return dict(count=sum(delta.values()),by_tensor={k:v for k,v in delta.items() if v},max_abs=max(float((v-b[k]).abs().max())for k,v in a.items()))
def arm_path(k,a,b=None):
    if a=='archive':return orig(k,b)if b is not None else d(k)
    if k=='S38':return d(k)if a=='hist' else chosen(k,a).parent
    return output(k,reuse(k,a),b)
def record_point(k,a,b):
    parent=W[k]['parent']
    folder=arm_path(k,a,b)
    result=numbers(folder)
    metrics=arm_path(parent,a if a!='hist' else 'archive')
    if a=='archive':
        old=read(oldfile(folder/'summary.json'))
        result.update(weights=digest(oldfile(folder/'weights.pt')),weight_path=name(folder/'weights.pt'),updates=old.get('updates',old.get('step')),groups=old.get('groups'),
            train_commands=old.get('commands'),score_saved=old['dev'],loss=old.get('mean_loss'),parent_sha=W[parent]['sha256'])
    else:
        label=k+'-'+reuse(k,a)
        home=BR/label
        end=read(home/'closed.json')
        reg=read(filesame(home/'registration.json',end['registration']))
        p=end['points'][str(b)]
        receipt=read(Z/'verified'/(label+'.json'))
        check(receipt['end']==digest(home/'closed.json') and receipt['driver']==digest(Z/'verify_all110.py'),label)
        n=receipt['points'][str(b)]
        result.update(weights=digest(filesame(folder/'weights.pt',p['weights'])),weight_path=name(folder/'weights.pt'),net=n['net'],updates=n['updates'],groups=n.get('groups'),
            train_commands=n.get('commands'),examples=n.get('examples'),draws=n.get('draws'),score_saved=p['dev'],loss=p.get('loss'),parent_sha=digest(metrics/'weights.pt'),
            parts=p['parts'],receipt=p['key'],registration=end['registration'],label=label)
        if online(k):
            check(result['updates']==2*result['groups'],label)
            result['training']=n['counters']
        else:result['data']=reg['data']
    check(result['score_saved']==result['score'],(k,a,b))
    result['from_parent']=diff(outcomes(metrics),outcomes(folder))
    result['update_delta']=tensor_delta(metrics/'weights.pt',folder/'weights.pt')
    if k not in ('R39','L38','R40'):
        check(all(f.startswith('head.') for f in result['update_delta']['by_tensor']),k)
    return result
def training(k,a):
    if a=='archive':return lines(oldfile(d(k).parent/'groups.jsonl'))[:read(Z/'history.json')[k]['groups']]
    p=BR/(k+'-'+reuse(k,a))/'generations'
    return [r for f in sorted(p.glob('*/groups.jsonl'))for r in lines(f)]
def prefix(x,y):
    return next((i for i,(a,b)in enumerate(zip(x,y))if a!=b),min(len(x),len(y)))
def tape_diff(x,y):
    n=min(len(x),len(y))
    tasks=[[r['task']for r in t] for t in (x,y)]
    commands=[['|'.join(q['commands'] for q in r['rides'])for r in t] for t in (x,y)]
    return dict(common_length=n,same_tasks=sum(i==j for i,j in zip(*tasks)),task_prefix=prefix(*tasks),same_command_groups=sum(i==j for i,j in zip(*commands)),command_prefix=prefix(*commands),
          retry=[[r['task']for r in t if r['kind']=='retry'] for t in (x,y)])
def compare(k,extra):
    arms=['archive','hist','old','new']+(list(EXTRA) if extra else [])
    pairs=[('archive','hist'),('old','new'),('archive','old'),('archive','new')]
    if extra:pairs+=[('oldg','newg'),('old','oldg'),('new','newg')]
    points={}
    tapes={a:training(k,a) for a in arms} if online(k) else {}
    for b in thresholds(k):
        records={a:record_point(k,a,b) for a in arms}
        comp={}
        for l,r in pairs:
            s,v=records[l],records[r]
            if l!='archive' and not online(k):check(s['draws']==v['draws'] and s['updates']==v['updates']==b,(k,b,'draws'))
            if (l,r)==EXTRA:check(s['updates']==v['updates'] and s['groups']==v['groups'],(k,b,'budget'))
            x,y=[arm_path(k,f,b) for f in (l,r)]
            result=diff(outcomes(x),outcomes(y))
            result['tensors']=tensor_delta(x/'weights.pt',y/'weights.pt')
            if online(k):result['tapes']=tape_diff(tapes[l][:s['groups']],tapes[r][:v['groups']])
            comp[l+'_'+r]=result
        points[str(b)]=dict(records=records,changes=comp)
    home=COMPARISONS/('aligned' if extra else 'threshold')
    bind(home/(k+'.json'),dict(points=points,consumed=thresholds(k)[-1],history=read(Z/'history.json')[k],parent=W[k]['parent'],code=digest(Z/'compare_all110.py'),labels=digest(labels)))
    print(k,[records[a]['score']for a in arms],[(f,comp[f]['same_actions'],comp[f]['tensors']['count'])for f in ['archive_hist','old_new']],flush=True)
if __name__=='__main__':
    setup()
    extra='extra' in sys.argv
    for k in nodes:
        if not all((Z/'verified'/(k+'-'+reuse(k,a)+'.json')).exists()for a in (*ARMS,*(EXTRA if extra else ()) )):break
        compare(k,extra)
