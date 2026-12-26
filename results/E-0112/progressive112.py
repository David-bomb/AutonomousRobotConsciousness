"""H-04. Isolate nine successive changes of label source on a fixed GRPO schedule.
Starts from verified local contrasts. Only the unfinished suffix is computed.
"""
from scope112 import *
import cutlist112
import workmatched112 as work
import freshcopy112 as disk
import collections
m=work.m;j=work.j
ENTRY=Path(__file__);BASE=X/'checks/successive-inputs'/digest(ENTRY)[:10]
SOURCES=list(j.REPLACED)
STAGES=j.NET_ORDER[1:]
STARTS=SOURCES[1:]
CODES=[ENTRY,*work.CODE,work.ENTRY]
def get(i):
    require(0<=i<=9,'case')
    return BASE/('input-'+str(i))
def rule(i):
    require(0<=i<=9,'case')
    first=SOURCES[i] if i<9 else None
    suffix=STAGES[STAGES.index(first)+1:] if first else []
    if first in ('W48','N49'):suffix.remove('U46')
    return dict(case=i,live=SOURCES[:i],held=SOURCES[i:],anchor=first,remaining=suffix)
def check():
    work.sources()
    require(len(SOURCES)==len(set(SOURCES))==9 and sorted(SOURCES,key=STAGES.index)==SOURCES,'names')
    for i,k in enumerate(SOURCES):
        a,b=rule(i),rule(i+1)
        require(a['live']+[k]==b['live']and [k]+b['held']==a['held'],'extra intervention')
        require(('U46'in a['remaining'])==(STAGES.index(k)<STAGES.index('R48')),'teacher source')
        require(a['remaining'][-1]=='M1'and len(a['remaining'])==len(set(a['remaining'])),'terminal')
        require(j.PREV[k]in j.NET_ORDER and j.PREV['E50']=='RN49','parents')
    require(j.PREV['U46']=='R48'and j.PREV['W48']=='R48','sibling')
    print(name(BASE),[len(rule(n)['remaining'])for n in range(10)],flush=True)

def local(k):
    root=j.RECHECK/k;doc=read(root/'verified.json')
    require(doc['registration']==digest(root/'registration.json')and doc['key']==k and
            digest(root/'pair.json')==doc['paired'],'local experiment')
    spec=read(root/'registration.json')['spec']
    require(spec['ancestor']==j.receipt(m.primary(j.PREV[k])[0])and spec['target']==j.receipt(m.primary(k)[0]),'same input')
    arm='control'if k=='T46'else'hist'
    path=root/arm/m.key(k)
    output=j.obtain(path,read(path/'contract.json'))
    require(j.receipt(output[0])==doc['fixed']['receipt'] and output[0]['identity']['registration']==doc['registration'],'same material')
    return output,doc,root,arm

def anchor_report(k):
    result,doc,root,arm=local(k);f=root/'fixed/dev.json'
    require(digest(f)==doc['fixed']['dev']['tape'] and doc['fixed']['dev']['weights']==result[0]['weights'],'wrong local tape')
    x=read(f);physical=work.confirm_dev(x)
    cost=work.units.compare(k,m.primary(k),result,doc['fixed']['measurements'],root,arm)
    return dict(key=k,point=j.receipt(result[0]),parent=j.receipt(m.primary(j.PREV[k])[0]),physical=physical,cost=cost,data=name(f),tape=digest(f))

def identical_output(a,b):
    fields={'weights','parts','tape','extra'}
    return set(a)==set(b)==fields|{'key'} and all(a[k]==b[k]for k in fields)

def ordered():
    root=work.BASE/'joint';v=read(root/'verified.json')
    require(v['registration']==digest(root/'registration.json') and read(work.BASE/'self/verified.json')['identical'],'matched runs first')
    require(read(root/'registration.json')['spec']['orders']==digest(root/'orders.json'),'signed order')
    return root,v

def begin():
    """Only before the nine-way attribution. Copy signed supporting states to a new, disjoint destination."""
    check();j.setup()
    root,prior=ordered();inputs={}
    for path in [j.RECHECK/k for k in SOURCES]:disk.files(path,inputs)
    for k in prior['replayed']:disk.files(root/k,inputs)
    for p in (root/'verified.json',root/'orders.json',root/'registration.json',root/'before.json',disk.BASE/'M1.json',
              m.OLD/'verified.json',work.BASE/'self/verified.json',*CODES):disk.add(p,inputs)
    for f,row in inputs.items():
        key=row['sha256'];dest=BASE/'files'/key
        if not dest.is_file():save(dest,f.read_bytes())
        require(digest(f)==digest(dest)==key and not os.path.samefile(f,dest),'archived '+name(f))
    save(BASE/'before.json',dict(main=digest(disk.BASE/'M1.json'),held=digest(root/'before.json'),
                   files={name(k):v for k,v in sorted(inputs.items())},objects=len({z['sha256']for z in inputs.values()})))
    # The first held measurement begins at the same R39 as the fully held control.
    a=local('L38')[0];b=m.substitute('L38','joint')
    local_first=j.receipt(a[0]);combined_first=j.receipt(b[0])
    require(identical_output(local_first,combined_first) and a[2]==b[2] and
       a[0]['identity']['registration']==digest(j.RECHECK/'L38/registration.json') and
       b[0]['identity']['registration']==digest(m.OLD/'registration.json'),'fresh R39 with held data')
    require(read(j.RECHECK/'L38/fixed/dev.json')==m.original_dev('joint','L38'),'base dev')
    reg=j.pin(BASE,dict(order=SOURCES,plan=[rule(i) for i in range(10)],common='R39',cuda=j.profile(j.torch),
        first_release=dict(local=local_first,combined=combined_first),
        condition='Fixed primary GRPO commands of the sampler: ordered task IDs, kinds, updates and boundaries only. Own rewards.',
        outcomes='All ten arms, successive differences at the intervention and M1, no selection.',
        mapset='E-0018 dev. No model selection or generalization claim.',settings=j.schedule()),
        [BASE/'before.json',*CODES,root/'orders.json',root/'verified.json'])
    for k in SOURCES:save(BASE/'anchors'/(k+'.json'),anchor_report(k))
    print(name(BASE),reg,len(inputs),'archive and nine immediate effects',flush=True)

def master():
    info=read(BASE/'registration.json')
    require(info['spec']['plan']==[rule(i)for i in range(10)] and info['spec']['cuda']==j.profile(j.torch)and
            info['spec']['settings']==j.schedule(),'design')
    for f,h in info['source'].items():require(digest(D/f)==h,'registration '+f)
    return digest(BASE/'registration.json')

def run(i):
    j.setup();require(1<=i<=8,'only intermediate inputs')
    master_hash=master();root=get(i);spec=rule(i);first=spec['anchor'];ancestor,_,path,arm=local(first)
    stored=BASE/'anchors'/(first+'.json')
    require(read(stored)==anchor_report(first),'starting freeze')
    reg=j.pin(root,dict(master=master_hash,plan=spec,donor=j.receipt(ancestor[0])),[ENTRY,stored,BASE/'registration.json'])
    layout=j.bundle(j.LAYOUT,'A')[0];rules=j.schedule()
    clocks={k:m.lineup(m.primary(k),k) for k in spec['remaining'] if 'settings'in rules[k]}
    require(all(json.loads(pack(v))==read(work.BASE/'joint/orders.json')[k]for k,v in clocks.items()),'aligned schedule')
    prior={first:ancestor}
    def point(label):
        if label in prior:return prior[label]
        require(label not in spec['remaining'],'missing predecessor '+label)
        return m.primary(label)
    chosen=None
    if first=='T46':chosen=read(path/arm/'T46-inputs.json')['units']
    elif STAGES.index(first)>STAGES.index('T46'):chosen=j.own_units('A')
    index={}
    for k in spec['remaining']:
        parent=point(j.PREV[k]);folder=root/k
        res,track,chosen=work.train(folder,k,reg,parent,point,layout,rules[k],chosen,clocks)
        prior[k]=res
        index[k]=work.assess(folder,reg,k,res,parent,track,dict(primary=m.live_dev(k)))
    require(index and list(index)[-1]=='M1','incomplete')
    print(name(root),save(root/'verified.json',dict(registration=reg,rows=index,source=digest(stored))),flush=True)

def proof(i,k):
    """Distinguish a copied observation, a resumed experiment and the main endpoint."""
    if i==0:
        root,prior=ordered()
        if k not in prior['replayed']:
            t=m.original_dev('joint',k)
            return m.OLD/k,t,read(m.OLD/'verified.json')['stages'][k]['proof']['receipt']
        want=prior['records'][k]
    elif i==9 or (k not in rule(i)['remaining']and k!=rule(i)['anchor']):
        return j.WAY/k/'A',m.live_dev(k),read(j.WAY/k/'verified.json')['proof']
    elif k==rule(i)['anchor']:
        d=read(BASE/'anchors'/(k+'.json'));f=D/d['data']
        require(digest(f)==d['tape'],'anchor tape')
        return f.parent,read(f),d['point']
    else:
        root=get(i);s=read(root/'verified.json')
        require(s['registration']==digest(root/'registration.json')and
                s['source']==digest(BASE/'anchors'/(rule(i)['anchor']+'.json')),'case')
        want=s['rows'][k]
    p=root/k;v=read(p/'verified.json')
    require(digest(p/'verified.json')==want and digest(p/'freeze.json')==v['freeze']and
            digest(p/'dev.json')==v['receipt']['dev']['tape']and digest(p/'budgets.json')==v['budget'],'end point')
    return p,read(p/'dev.json'),v['receipt']['receipt']

def summary():
    j.setup();reg=master();root,prior=ordered()
    arms=[];comparisons={};official=m.live_dev('M1')
    for i in range(10):
        p,t,pt=proof(i,'M1')
        stats=work.confirm_dev(t)
        arms.append(dict(index=i,phase=rule(i)['anchor'],wins=stats.get('success',0),moves=stats['steps'],
             weights=pt['weights'],dev=name(p/'dev.json'),sha256=digest(p/'dev.json'),versus_main=j.online112.compare(t,official)))
        print(i,rule(i)['anchor'],arms[-1]['wins'],flush=True)
        if i==0:continue
        k=SOURCES[i-1]
        comparisons[k]={}
        for phase in STAGES[STAGES.index(k):]:
            a,held,key=proof(i-1,phase)
            b,new,ref=proof(i,phase)
            vs=j.online112.compare(held,new)
            if phase==k:
                first=read(j.RECHECK/k/'pair.json')['fixed_to_own']
                direct=read(BASE/'anchors'/(k+'.json'))['point']
                if k=='L38':
                    binding=read(BASE/'registration.json')['spec']['first_release']
                    require(identical_output(key,direct) and direct==binding['local'] and key==binding['combined'],'L38 registrations')
                else:require(key==direct,'changed immediate release '+k)
                require(vs==first and
                        ref==read(j.WAY/k/'verified.json')['proof'],'single intervention '+k)
            comparisons[k][phase]=dict(left=name(a/'dev.json'),right=name(b/'dev.json'),
                        before=key['weights'],after=ref['weights'],change=vs)
        last=comparisons[k]['M1']['change']
        require(len(last['gained'])-len(last['lost'])==arms[-1]['wins']-arms[-2]['wins'],'net')
        print('single',k,len(last['gained']),len(last['lost']),last['identical'],flush=True)
    require(sum(len(x['M1']['change']['gained'])-len(x['M1']['change']['lost'])for x in comparisons.values())==
            arms[-1]['wins']-arms[0]['wins'],'successive changes')
    prev=read(BASE/'before.json')
    for f,r in prev['files'].items():require(digest(D/f)==digest(BASE/'files'/r['sha256'])==r['sha256'],'archive '+f)
    print(name(BASE),save(BASE/'verified.json',dict(registration=reg,trials=arms,comparisons=save(BASE/'effects.json',comparisons),
         copied=len(prev['files']),scope='Order-dependent single transitions along the specified path. No inference about unmeasured permutations.')))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='dry':check()
    elif mode=='begin':begin()
    elif mode=='summary':summary()
    elif mode=='run':run(int(sys.argv[2]))
    else:raise ValueError('mode')
