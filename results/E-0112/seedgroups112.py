"""M-46. Compare just the last GRPO calibration on one common order across all seeds.
An extra diagnostic. Only the ordered training task identifiers and group boundaries are imposed.
"""
from scope112 import *
import cutlist112
import seedguard112 as sg,seedledger112 as ledger,seedbudget112 as cost
import claim112 as lock,matchedlate112 as order,latetotals112 as audit
import collections,math
ENTRY=Path(__file__);BASE=X/'checks/dispersion-order'/digest(ENTRY)[:10]
OLD=cost.ROOT;S=sg.s;J=order.j
SEEDS=list(range(96001,96021));ARMS=('archive','rebuilt')
RACE=X/'checks/concurrent-intent/3fac816620/verified.json'
PRIOR=ledger.BASE/'local.json'
COST=cost.BASE/'verified.json'
def verify_prior():
    require(digest(PRIOR)=='f61b7c769e8d28831303cb7622913e1df9cd818dcdf367513d3b67a5aa0de34f' and
        digest(COST)=='3f0a3b3111fff8ccfea6443eaa87517ac5b893605c418616ec87e0b4f373cbca','cohort')
    require(read(COST)['frozen']==digest(OLD/'frozen.json') and read(PRIOR)['guard']==digest(sg.BASE/'local.json') and
            read(RACE)['files'][name(lock.ENTRY)]==digest(lock.ENTRY),'prerequisites')
    require(read(sg.BASE/'local.json')['master']['cohort']==sg.master(),'M04 proof')
    t=read(OLD/'registration.json');require(t['spec']['seeds']==SEEDS and sorted(t['spec']['actor'])==list(ARMS),'actors')
    return t
def target():
    r=order.lineup(order.primary('M1'),'M1')
    require(r['ends']==[17] and len(set(k for k,v in r['order']))==16 and
       [i for i,(_,a)in enumerate(r['order'],1)if a=='retry']==[10],'reference order')
    return r
def other_paths():
    a=read(ledger.INDEX)
    for k in ('E50','M1'):
        f=D/a['stages'][k]['source']
        require(a['stages'][k]['seal']==digest(f),'lineage')
        yield f
        for arm in ('historical','current'):
            d=read(f)[arm];p=D/d['source']
            if arm=='historical':require(p==S.online.checked_index()[k].parent/'dev/rides.json','permitted historical dev only')
            else:require(p==X/'late'/k/'A/dev.json','permitted current dev only')
            require(digest(p)==d['tape'],'prior dev')
            yield p
def assets():
    t=verify_prior();items={}
    for root in (OLD,X/'layout/A',X/'late/E50/A',X/'late/M1/A'):order.disk.files(root,items)
    names=[ENTRY,COST,PRIOR,cost.ENTRY,sg.ENTRY,ledger.ENTRY,ledger.INDEX,audit.ENTRY,lock.ENTRY,RACE,
        sg.BASE/'local.json',sg.BASE/'registration.json',X/'checks/dispersion-safety/5192d8ef34/plan.json',
        X/'dependencies.json',X/'layout/registration.json',X/'late/E50/registration.json',X/'late/M1/registration.json',
        X/'late/M1/durable.json',order.disk.BASE/'M1.json',X/'archive-v1/seal.json',
        *[p for p in order.CODE if p.suffix=='.py'],*other_paths()]
    extra={S.online.checked_index()['E50'],F/'service-diagnosis-dev-20261215/required-dev.csv',
           *(S.online.checked_index()[k].parent/'dev/rides.json'for k in ('E50','M1'))}
    for path in [*names,*[D/f for f in (sg.checks()|t['source'])]]:
        if path in extra:
            require(permitted(path)and not cutlist112.forbidden(path)and path.resolve()==path and path.is_file(),'archive filter')
            items[path]=dict(sha256=digest(path),bytes=path.stat().st_size)
        else:order.disk.add(path,items)
    for n,h in (sg.checks()|t['source']).items():require(items[D/n]['sha256']==h,'locked asset '+n)
    return items
def design(spec):
    require(spec['seeds']==SEEDS and spec['reference']==95002 and spec['order']==json.loads(pack(target())),'fixed issuance')
    t=verify_prior()['spec']
    require(spec['device']==S.early.profile(S.torch)==t['device'] and spec['actor']==t['actor'] and
            spec['config']==t['rule_m1'] and spec['maps']==t['maps'],'same experiment')
    require(spec['config']['cols']==[623] and spec['config']['thresholds']==[1024]and spec['config']['settings']['group']==4,'action')
def validate():
    t=read(BASE/'registration.json');design(t['spec']);z=read(BASE/'before.json')
    require(digest(BASE/'before.json')==t['before'] and z['entries']==len(z['files']) and t['driver']==digest(ENTRY),'release')
    for f,info in z['files'].items():
        src=D/f;dest=BASE/'files'/info['sha256']
        require(not os.path.samefile(src,dest)and digest(src)==digest(dest)==info['sha256']and src.stat().st_size==info['bytes'],'backup '+f)
    return t['spec'],digest(BASE/'registration.json')
def register():
    S.early.setup();info=verify_prior()['spec'];items=assets();files={}
    for p,r in sorted(items.items()):
        h=r['sha256'];b=BASE/'files'/h
        if not b.exists():save(b,p.read_bytes())
        require(h==digest(b) and not os.path.samefile(p,b),'backup')
        files[name(p)]=r
    body=dict(entries=len(items),unique=len({v['sha256']for v in files.values()}),bytes=sum(v['bytes']for v in files.values()),
        files=files,local_states=len(list(OLD.glob('*/*/independent/M1-1024/gen-*/state.pt'))))
    require(body['local_states']==42,'complete cohort')
    before=save(BASE/'before.json',body)
    spec=dict(reference=95002,seeds=SEEDS,order=json.loads(pack(target())),actor=info['actor'],config=info['rule_m1'],maps=info['maps'],
        device=info['device'],scope='E-0018 dev. Fixed E50 and own seed. Replace adaptive issuance and stopping only by 17 groups on 16 tasks; 34 updates.',
        outcomes='Freeze 40 before greedy evaluation, reuse signed identical weights; earliest maximum E50 then M1, no selection.')
    design(spec)
    faults=[]
    for field in ('reference','seeds','actor','config','device','maps','order'):
        try:design(dict(spec,**{field:None}))
        except ValueError:faults.append(field)
        else:raise ValueError('accepted '+field)
    require(len(faults)==7,'rejections')
    save(BASE/'registration.json',dict(before=before,spec=spec,driver=digest(ENTRY),rejected=faults))
    print(name(BASE),validate()[1],before,body['entries'],body['bytes'],flush=True)
def place(arm,seed):return BASE/arm/str(seed)
def prepared(arm,seed,reg,spec):
    folder=place(arm,seed)
    require((seed in SEEDS and arm in ARMS)or(arm=='rebuilt'and seed==95002),'arm')
    S.early.setup()
    origin=S.parent(arm)
    require(origin[0]==spec['actor'][arm],'parent')
    initial=order.learn.fingerprint(origin[1])
    layout,proof=J.bundle(J.LAYOUT,'A')
    require(proof['raw']==spec['maps'],'layout')
    rule=dict(spec['config'],seed=seed)
    clock=dict(ends=spec['order']['ends'],order=[tuple(x)for x in spec['order']['order']])
    out,track=order.aligned(folder,reg,'M1',origin,layout,rule,None,clock)
    meta,state,tape,details=out
    require(initial==order.learn.fingerprint(origin[1]) and meta['identity']['registration']==reg and
             meta['identity']['config']['initial']==origin[0]['weights'] and meta['identity']['config']['seed']==seed and
             meta['identity']['allowed']==[623] and meta['end']['groups']==17 and meta['end']['updates']==34,'conditions')
    rows=[json.loads(line)for line in tape.splitlines()]
    norms,clock2=audit.online(rows,meta['end'])
    require([[z['task'],z['kind']]for z in rows]==spec['order']['order'] and
            [r['applied']for r in rows]==[0]*15+[32,2],'task identity')
    p=folder/'matched/M1-g17/contract.json';old=OLD/arm/str(seed)/'independent/M1-1024'
    other=order.learn.obtain(old,read(old/'contract.json'))
    require(other[0]['identity']['config']==dict(meta['identity']['config'],budget=meta['identity']['nominal']) and
            meta['identity']['nominal']==1024 and meta['identity']['budget']==meta['end']['commands'] and
            other[0]['identity']['before']==meta['identity']['before'] and
            J.receipt(other[0])==read(OLD/arm/str(seed)/'receipt.json'),'initial state')
    oldrows=[json.loads(line)for line in other[2].splitlines()]
    prefix=0
    for i,(l,r)in enumerate(zip(oldrows,rows)):
        if (l['task'],l['kind'])!=(r['task'],r['kind']):break
        require(l['rides']==r['rides'],'common prefix actions')
        prefix+=1
    if seed==95002:
        require(out[2]==other[2]and meta['parts']==other[0]['parts'] and meta['end']==other[0]['end'] and
           not details['policy_substitutions']and order.learn.fingerprint(state)==order.learn.fingerprint(other[1]),'control changed')
    rec=dict(seed=seed,arm=arm,contract=digest(p),proof=J.receipt(meta),initial=meta['identity']['before'],clock=clock2,signal=audit.summary_metric(norms),
           end=meta['end'],common=prefix,overrides=details['policy_substitutions'],differences=track['1024']['delta'])
    print(arm,seed,meta['end']['commands'],len(rec['overrides']),prefix,meta['weights'][:12],flush=True)
    return save(folder/'frozen.json',rec)
def train():
    S.early.setup();spec,reg=validate();snap={}
    with sg.loaders.install():
        control=prepared('rebuilt',95002,reg,spec)
        for seed in SEEDS:
            for arm in ARMS:snap[arm+'/'+str(seed)]=prepared(arm,seed,reg,spec)
    require(len(snap)==40 and reg==validate()[1],'grid')
    print(name(BASE),save(BASE/'frozen.json',dict(master=reg,proof=snap,control=control)))
def endpoint(arm,seed,signed):
    dest=place(arm,seed);folder=dest/'matched/M1-g17';cfg=folder/'contract.json'
    require(digest(dest/'frozen.json')==signed['proof'][arm+'/'+str(seed)],'frozen')
    rec=read(dest/'frozen.json');c=read(cfg)
    require(rec['contract']==digest(cfg) and c['registration']==signed['master'] and c['seed']==seed and
            c['parent']==verify_prior()['spec']['actor'][arm]['semantic'],'frozen binding')
    res=order.learn.obtain(folder,c)
    require(rec['proof']==J.receipt(res[0]),'deployment')
    return rec,res
if __name__=='__main__':{'register':register,'train':train}[sys.argv[1]]()
