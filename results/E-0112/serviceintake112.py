"""M-28. Which of the previously unreached native tasks depended on sampled X32?
Only signed attempts. The omission comparison keeps the preceding gate, policies and task set fixed.
"""
from scope112 import *
import walkproof112 as motion
import random,zlib,collections
HERE=Path(__file__);BASE=X/'checks/sampled-donor'/digest(HERE)[:10]
TRAIN=X/'checks/service-donors'/digest(X/'donor112.py')[:10]
PANEL=X/'checks/panels'/digest(X/'panels112.py')[:10]
ORIGINAL=X/'checks/unseen'/digest(X/'unseen112.py')[:10]
ROLES=['ancestor','broad','service']
def root(mode):
    require(mode in ('archive','live'),'mode')
    return ORIGINAL if mode=='archive'else X/'unseen'
def checked(path):
    d=[(path/s/'data.z').read_bytes()for s in 'AB']
    raw=zlib.decompress(d[0]);v=read(path/'verified.json')
    require(d[0]==d[1] and sha(raw)==v['raw'] and sha(d[0])==v['encoded'] and v['registration']==digest(path/'registration.json'),'late')
    return json.loads(raw),v
def evidence(mode):
    p=root(mode);hist=mode=='archive';spec=read(p/'registration.json')['spec']
    require(spec['streams']==32 and spec['order']==ROLES and spec['pilot_limit']==8 and spec['attempts']==[16,32],'design')
    A=PANEL if hist else X/'policies'
    donor=read(A/'registration.json')['spec']['parents']['candidate2']
    require(spec['policies']['service']==donor and read(TRAIN/'verified.json')['archive'if hist else'current']['evidence']==digest(A/'verified.json'),'teacher')
    if hist:
        cert=read(p/'verified.json')
        require(cert['registration']==digest(p/'registration.json')and cert['data']==digest(p/'hist/result.json'),'earlier')
        data=read(p/'hist/result.json');sides=['hist'];remaining=sorted(set(data['best'])|set(data['missing']))
        require(sha(pack(remaining))==spec['base']and len(remaining)==257,'old tasks')
    else:
        data,cert=checked(p);first,record=checked(X/'pool-before-remaining')
        require(record['raw']==spec['base'],'start')
        remaining=first['missing'];sides=['A','B']
    require(len(set(remaining))==len(remaining) and set(data['files'])==set(remaining) and
        set(remaining)==set(data['best'])|set(data['missing'])and set(data['best']).isdisjoint(data['missing']),'support')
    return p,cert,data,sides,remaining
def gate(a,b,rows):
    def fam(e):return len({rows[t]['family']for t in e})
    return dict(union=len(a),early=len(b),late=len(a-b),families=fam(a),late_families=fam(a-b),
        expand=len(a)>=4 and fam(a)>=3 or len(a-b)>=3 and fam(a-b)>=3)
def review(mode):
    p,report,data,sides,left=evidence(mode)
    rows={r['task_id']:r for r in motion.curriculum()['family']['native']}
    _,lengths=motion.materials();bands=collections.defaultdict(list)
    for t in left:bands[rows[t]['family']].append(t)
    pilot=sorted(t for k,items in bands.items()for t in random.Random('E103-unreached-native/'+k).sample(sorted(items),min(8,len(items))))
    require(all(digest(p/s/'pilot.json')==data['gate']for s in sides),'pilot hash')
    plan=read(p/sides[0]/'pilot.json');require(plan['ids']==pilot,'pilot')
    pool=set(pilot)
    correct={};remove={};early=set();earlier=set();winners={};gross=collections.Counter();costs=collections.defaultdict(collections.Counter)
    for t in sorted(left):
        paths=[p/s/'tasks'/(t+'.json')for s in sides]
        require(all(digest(f)==data['files'][t]for f in paths),'task')
        series=read(paths[0]);require(set(series)==set(ROLES),'actors')
        hits=[];alternate=[];arena=motion.Arena(rows[t])
        for k,r in series.items():
            require(len(r)==32,'trial length')
            for j,x in enumerate(r):
                z=motion.audit(arena,x,lengths[t])
                costs[k].update(z)
                if x['success']:
                    row=(x['steps'],x['commands'],k,j)
                    hits.append(row)
                    if k!='service':alternate.append(row)
                    if j<16:
                        early.add(t)
                        if k!='service':earlier.add(t)
        if hits:
            best=min(hits);key,j=best[2:];correct[t]=best
            require(data['best'][t]['locator']==[key,j]and data['best'][t]['record']==series[key][j],'tie')
            other=min(alternate)if alternate else None
            if other:remove[t]=other
            flag='other'
            if key=='service':
                flag='same'if other and best[:2]==other[:2] else 'route'if other else'only'
            winners[t]=dict(by=key,replicate=j,without=other,source=best,status=flag,pilot=t in pool)
            gross[flag]+=1
    observed=gate(set(correct)&pool,early&pool,rows);ablate=gate(set(remove)&pool,earlier&pool,rows)
    require(set(correct)==set(data['best'])and set(plan['wins'])==set(correct)&pool and set(plan['first'])==early&pool,'pilot confirmation')
    require(report['detail']['gate']==plan['gate']==observed['expand'] and report['detail']['accepted']==len(winners),'gate')
    for k,v in costs.items():
        sample=report['detail']['exposure'][k+'32']
        require([sample['commands'],sample['attempts'],sample['wins']]==[v['steps'],v['rides'],v['success']],'work')
    def eligible(d):return len(d)>=12 and len({rows[t]['family']for t in d})>=4
    require(eligible(correct)==report['detail']['eligible'],'threshold')
    root_=BASE/mode
    evidence_=dict(code=digest(HERE),source=digest(p/'verified.json'),choices=save(root_/'choices.json',winners),selected=gross,
        observed=observed,without_donor=ablate,actual=costs,proposals=len(left),covered=len(correct),without_count=len(remove),
        passes=eligible(correct),without_qualifies=bool(ablate['expand']and eligible(remove)),
        limit='Count after removal conditions on every recorded attempt. If pilot would refuse, later comparisons only measure support on a fixed set, not the output of the changed procedure. Does not credit stochastic wins to standalone greedy inference.')
    save(root_/'verified.json',evidence_)
    print(name(root_),len(left),len(correct),len(remove),observed,ablate,dict(gross))
def attribution(mode):
    p=root(mode);path=BASE/mode;record=read(path/'verified.json')
    require(digest(path/'choices.json')==record['choices']and record['source']==digest(p/'verified.json'),'bank')
    choices=read(path/'choices.json')
    source=X/'checks/side-attribution'/digest(X/'sideorigin112.py')[:10]/mode
    expected=read(source/'verified.json')
    require(expected['by_task']==digest(source/'issued.json'),'issue table')
    issued=read(source/'issued.json')
    usage={};hits=collections.Counter()
    for t,v in issued.items():
        if v['source']!='add22':continue
        item=choices[t]
        require(v['locator']==[item['by'],item['replicate']]and v['commands']==sha(item['source'][1].encode()),'proof link')
        hits[item['status']]+=v['hits'];usage[t]=dict(issue=v['hits'],method=item['status'],locator=v['locator'])
    require(sum(hits.values())==expected['hits'].get('add22',0),'all draws')
    save(path/'issued.json',dict(details=usage,exposures=hits,source=digest(source/'verified.json'),proof=digest(path/'verified.json')))
    print(name(path),len(usage),dict(hits))
if __name__=='__main__':
    review(sys.argv[1])
    if sys.argv[-1]=='join':attribution(sys.argv[1])
