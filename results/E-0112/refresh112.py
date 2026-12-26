"""Rebuild the first stock from 134 independently collected prefixes and both fresh teachers."""
from providers112 import *
import matched112 as mt
import drive_roads112 as rd
REFRESH=mt.REFRESH
BOUND=F/'through-leader-family-verification.json'
FIRST_STOCK=F/'native-archive-256/result.json'
FRESH_CODE=P_CODE+[Path(__file__),Path(mt.__file__),Path(rd.__file__),X/'roads112.py',F/'refresh_native_inventory.py']
def inventory_proof():return X/'checks'/('stock-'+digest(Path(__file__))[:10]+'.json')
def roots():
    j=read(X/'resolved.json')['registrations']
    d={}
    def add(target,names):
        for a in names:
            require(a not in d and a in j,'unique source '+a)
            d[a]=target
    for target,lst in grouping(j).items():add(target,lst)
    add(ON/'W1',[R28]);add(ON/'A11',[R34])
    for key,a in ONLINE_KEYS.items():add(LEARN/key,[a])
    for key in ('rates','peak','suffix','leaders','rollouts'):add(FEED/key,series(key))
    for key in ('decision','parent','endpoint'):add(rd.roads_tag(key),rd.program(key))
    for key in ('long','service','detour'):add(mt.MATCH/key,mt.schedules(key))
    for a,v in last().items():add(PROVIDERS/v[0]['origin'],[a])
    require(set(d)==set(j) and len(d)==161,'complete branches')
    return d,j
def boundaries():
    b=read(BOUND)['results'];require(len(b)==256,'first selection')
    high={}
    for row in b:high[row['branch']]=max(row['budget'],high.get(row['branch'],0))
    require(len(high)==134,'prefix count')
    return high
def points(cut,legacy):
    d,j=roots()
    out={}
    for a,b in sorted(cut.items()):
        r=d[a]
        require(b in [s[0] for s in j[a]['contracts']],'missing cutoff '+a)
        if not legacy and r==FEED/'peak':
            c=read(r/'registration.json')['spec']['active'][a]
            b=next(s['budget'] for s in c if s['reference']==b)
        row=dict(root=name(r),branch=a,budget=b)
        if not legacy:
            st=verified_transfer(r,a,b)
            row['receipt']=pair_input(st)
        out[a]=row
    return out
def data_sources(spec,arm):
    for a,r in spec.items():
        p=verified_transfer(D/r['root'],a,r['budget'])
        if arm=='hist':yield a,None,p
        else:
            m,_,tape,_=source_receipt(p,arm)
            require(receipt(m)==r['receipt'],'origin changed')
            yield a,tape,p
def materials(spec,arm):
    return [p for a,r in spec.items() for p in packed_parent(verified_transfer(D/r['root'],a,r['budget']),arm)]
def prior_maps(arm):
    if arm=='hist':
        core=unpack_controls(OLD)['native']
        large=read(OREF/'expansion-result.json')['new_native_wins']
        followup=read(LREF/'complete.json')['additional_native']
        env=native_input(read(CASES)['native'])
        base=CONTROL/'first/hist'
        require(digest(base/'result.json')==read(CONTROL/'first/verified.json')['result'],'control first teachers')
    else:
        core=small_bank(arm)['native']
        large,followup=[bundle(r,arm)[0]['wins'] for r in (EXPAND,REPEAT)]
        env=native_input(bundle(LAYOUT,arm)[0]['family']['native'])
        base=own_teacher('first',arm)[0]
    prior=dict(core)
    for add in (large,followup):
        require(not prior.keys()&add.keys(),'acquisition overlap')
        prior.update({k:v['native'] for k,v in add.items()})
    require(len(env)==960 and prior.keys()<=env.keys(),'physical training rows')
    return prior,env,base,[len(core),len(large),len(followup)]
def verify_physical(task,r):
    env=course.CourseRide(task)
    require(r['success'] and r['steps']==len(r['commands'])>0,'unusable')
    for i,c in enumerate(r['commands'],1):
        require(env.step(int(c))[1]==(i==r['steps']),'bad terminal')
    y=env.record()
    require(y['success'] and all(r[k]==v for k,v in y.items()),'physical replay')
    return y
def intake(best,native,attempts,tid,r,src,loc):
    require(r['name']==native[tid]['name'] and r['shortest']==native[tid]['feasible_length'],'resource mismatch')
    attempts[src].update(trips=1,wins=r['success'],commands=r['steps'])
    if not r['success']:return
    require(r['status']=='SUCCESS' and r['steps']==len(r['commands']) and .85-1e-8<=r['actual_return']<=1,'terminal')
    if tid not in best or (r['steps'],r['commands'])<(best[tid]['record']['steps'],best[tid]['record']['commands']):
        best[tid]=dict(record=r,source=src,locator=loc)
def consume(spec,arm,best,native,attempts,expected=None,used=None):
    prefixes={}
    for a,tape,p in data_sources(spec,arm):
        start=used.get(a) if used else None
        begin=start['groups'] if start else 0
        with ((F/'runs'/a/'groups.jsonl').open('rb') if arm=='hist' else io.BytesIO(tape)) as f:
            h=hashlib.sha256();i=0
            for line in f:
                h.update(line)
                i+=1
                if i==begin:require(h.hexdigest()==start['prefix'],'prefix revision '+a)
                r=json.loads(line)
                require(r['group']==i,'group order')
                if i>begin and r['task'] in native:
                    for j,ride in enumerate(r['rides']):intake(best,native,attempts,r['task'],ride,'online',[a,i,j])
                if r['commands']>=p[-1]:break
            require(i>=max(begin,1) and r['commands']>=p[-1],'incomplete '+a)
            if arm!='hist':require(not f.read(1),'beyond selected budget')
            v=dict(prefix=h.hexdigest(),groups=i,commands=r['commands'])
            if expected:require(v==expected[a],a)
            prefixes[a]=v
    return prefixes
def refresh(spec,arm):
    prev,native,base,sizes=prior_maps(arm)
    best={tid:dict(source='previous',record=r) for tid,r in prev.items()}
    counters=defaultdict(Counter)
    old=read(FIRST_STOCK) if arm=='hist' else None
    pref=consume(spec,arm,best,native,counters,old['prefixes'] if old else None)
    files=read(base/'result.json')['files']
    for tid in sorted(native):
        p=base/'tasks'/(tid+'.json')
        require(digest(p)==files[tid],'case')
        case=read(p);new=case['base']['new']
        for j,r in enumerate([new['greedy'],*new['sampled']]):intake(best,native,counters,tid,r,'sampled34',j)
        for k in ('old','new'):
            for j,r in enumerate(case['case'][k]):intake(best,native,counters,tid,r['record'],'switched',[k,j])
    additions=[];improved=[];stats=defaultdict(Counter)
    for t,b in sorted(best.items()):
        true=verify_physical(native[t],b['record']);b['record']=true
        new=t not in prev
        saved=0 if new else prev[t]['steps']-true['steps']
        shorter=not new and saved>=2 and 10*saved>=prev[t]['steps']
        if new:additions.append(t)
        if shorter:improved.append(t)
        for k in ('all',native[t]['family']):stats[k].update(maps=1,new=new,shortened=saved>0,
            substantially_shortened=shorter,commands_saved=saved,replayed_commands=true['steps'])
    diverse=lambda ids:len({native[t]['family'] for t in ids})>=4
    result=dict(prefixes=pref,stats=stats,sources=counters,new=additions,shortened=improved,
                expansion_eligible=len(additions)>=25 and diverse(additions),shorter_eligible=len(improved)>=60 and diverse(improved),best=best)
    if old:
        for k in result:
            if k=='best':
                bad=[t for t,v in best.items() if old[k].get(t)!=v]
                require(old[k]==best,('stock',len(best),len(bad),bad[:3]))
            else:require(result[k]==old[k],k)
    info=dict(sizes=sizes,results=stats['all'],trials=counters,expanded=result['expansion_eligible'],shortened=result['shorter_eligible'],best=sha(pack(best)),prefixes=sha(pack(pref)))
    print(arm,info,flush=True)
    return result,info
def stock_test():
    cpu_only();spec=points(boundaries(),True);result,info=refresh(spec,'hist')
    save(inventory_proof(),dict(original=digest(FIRST_STOCK),cut=digest(BOUND),points=spec,details=info))
def fresh_reg():
    require(read(inventory_proof())['cut']==digest(BOUND),'control')
    spec=dict(sources=points(boundaries(),False),banks={name(r):read(r/'verified.json')['raw'] for r in (LAYOUT,PACKED,EXPAND,REPEAT)},
         teacher=read(PAIRS/'first/verified.json')['result'],tie='steps, commands, existing first',scope='960 train, physical native only')
    paired_register(REFRESH,spec,[*FRESH_CODE,X/'resolved.json',inventory_proof(),BOUND])
def fresh_arm(arm):
    setup();reg,spec=registered_spec(REFRESH)
    files=materials(spec['sources'],arm)+teacher_files(PAIRS/'first',arm)+decision_files(arm)
    opened=own_input(REFRESH,arm,[*files,*[p for r in (LAYOUT,EXPAND,REPEAT) for p in layout_files(arm,r)],*peer_inputs(REFRESH,['complete'])])
    require(spec['banks']=={name(r):bundle(r,arm)[1]['raw'] for r in (LAYOUT,PACKED,EXPAND,REPEAT)},'earlier banks')
    require(own_teacher('first',arm)[1]['result']==spec['teacher'],'first')
    result,info=refresh(spec['sources'],arm)
    save(REFRESH/arm/'read-set.json',sorted(opened))
    close(REFRESH,arm,reg,result,info)
if __name__=='__main__':
    if sys.argv[1]=='control':stock_test()
    elif sys.argv[1]=='run':fresh_reg();run_pair(Path(__file__),REFRESH,[])
    else:fresh_arm(sys.argv[1])
