"""H-11, M-08, M-28. Independent admission and routing check including signed refusals."""
from scope112 import *
import cutlist112
import collections,zlib,random
import walkproof112 as motion
import reverseproof112 as backward
ENTRY=Path(__file__);BASE=X/'checks/supplement-gates'/digest(ENTRY)[:10]
START=X/'pool-before-remaining'
def paired_payload(path):
    d=read(path/'A/done.json')
    require(d['registration']==digest(path/'registration.json'),'registration')
    for s in 'AB':
        require(read(path/s/'done.json')==d==read(path/'sync'/s/'complete.json'),'no paired agreement')
        p=path/s/'data.z'
        require(d['encoded']==digest(p),'payload consistency')
        b=zlib.decompress(p.read_bytes());require(sha(b)==d['raw'],'decoded data')
    return json.loads(b),d
def ordinary(path):
    x,d=paired_payload(path)
    require(not (path/'STOP').exists() and d==read(path/'verified.json'),'admitted input')
    return x,d
def source(step):
    if step=='unseen':return START
    require(step=='returning','supplement')
    gate=verified('unseen');return X/'unseen'if gate['allow']else START
def verified(step):
    p=BASE/step/'verified.json';r=read(p)
    require(r['code']==digest(ENTRY)and r['folder']==name(X/step),'scope')
    for n,h in r['binding'].items():require(digest(D/n)==h,'changed report')
    return r
def conditions(rows,wins,initial,far,reverse):
    families=lambda ids:sorted({rows[k]['family']for k in ids})
    more=wins-initial
    expand=(len(wins)>=3 or (len(far)>=10 and len(families(far))>=3))if reverse else (
        len(wins)>=4 and len(families(wins))>=3 or len(more)>=3 and len(families(more))>=3)
    return dict(expand=expand,ids=sorted(wins),families=families(wins),first=sorted(initial),late=sorted(more),
           late_families=families(more),outward=sorted(far),outward_families=families(far))
def assess(step):
    reverse=step=='returning'
    path=X/step;prior=source(step)
    before,receipt=ordinary(prior)
    data,report=paired_payload(path);cfg=read(path/'registration.json')['spec']
    require(receipt['raw']==cfg['base']and cfg['streams']==32 and cfg['seed']==95002,'base')
    tasks={r['task_id']:r for r in motion.curriculum()['family']['native']};_,known=motion.materials()
    left=set(before['missing']);require(len(tasks)==960 and left<=tasks.keys(),'subset')
    ordered=collections.defaultdict(list)
    for t in left:ordered[tasks[t]['family']].append(t)
    seed='E103-native-inverse/' if reverse else 'E103-unreached-native/'
    width=6 if reverse else 8
    pilot={t for family,ids in ordered.items()for t in random.Random(seed+family).sample(sorted(ids),min(width,len(ids)))}
    trials=read(path/'A/pilot.json')
    for arm in 'AB':
        require(data['gate']==digest(path/arm/'pilot.json')and trials['ids']==sorted(pilot),'pilot')
    population=set(data['files']);require(pilot<=population<=left and cfg['pilot_limit']==width,'checked set')
    count=collections.Counter();costs=collections.defaultdict(collections.Counter)
    best={};won=set();fwd=set();rev=set();early=set();other=set();earlier=set();far=set();diff={};roles=collections.Counter()
    if reverse:
        import unseen112 as aux
        ops=aux.reverse_functions()
        historic=backward.BASE/'historical/verified.json'
        require(read(historic)['code']==digest(Path(backward.__file__)) and
            digest(Path(motion.__file__))==backward.MOTION,'independent reversal control')
    for i,t in enumerate(sorted(population),1):
        row=tasks[t];home=motion.Arena(row)
        f=path/'A/tasks'/(t+'.json')
        require(digest(f)==digest(path/'B/tasks'/f.name)==data['files'][t],'task proof')
        d=read(f)
        if not reverse:
            require(set(d)==set(cfg['order'])=={'service','ancestor','broad'}and all(len(r)==32 for r in d.values()),'actors')
            hits=[]
            for actor,records in d.items():
                for j,r in enumerate(records):
                    stats=motion.audit(home,r,known[t])
                    for k in ([16,32]if j<16 else[32]):costs[actor+str(k)].update(stats)
                    if r['success']:
                        hits.append((r['steps'],r['commands'],actor,j))
                        if j<16:early.add(t)
                        if actor!='service':
                            other.add(t)
                            if j<16:earlier.add(t)
            if hits:
                _,_,k,n=min(hits);won.add(t);roles[k]+=1
                best[t]=dict(record=d[k][n],source='add22',locator=[k,n])
        else:
            require(d['parent']==t and all(len(d[v])==33 for v in ('forward','back','inverse')),'bidirectional')
            inverted=ops.reversed_row(row)
            dest,backlen,radii=backward.make(row)
            require(dest.row['grid']==inverted['grid'] and backlen==(inverted['shortest'],inverted['feasible_length']) and
                    d['reverse_feasible']==(backlen[1]is not None),'inverted geometry and minimum')
            dist={p:d0 for p,d0,_ in aux.wave(row['grid'],[aux.course.locate(row['grid'],'B')])}
            for r in d['forward']:costs['forward'].update(motion.audit(home,r,known[t]))
            for r,z in zip(d['back'],d['inverse'],strict=True):
                costs['back'].update(backward.backaudit(dest,r,backlen))
                backward.inverse(dest,radii,r,z)
                a,b=ops.backtrack(row,inverted,r,dist)
                require(a==z['outward']and b==z['native'],'reversal')
                if b is not None:count.update(motion.audit(home,b,known[t]))
                if a>=24:far.add(t)
            plain=[v for v in d['forward']if v['success']]
            inverse=[v['native']for v in d['inverse']if v['native']and v['native']['success']]
            if plain or inverse:
                rank=lambda r:(len(r['commands']),r['commands'])
                win=min(plain or inverse,key=rank);short=min(plain+inverse,key=rank)
                won.add(t);(fwd if plain else rev).add(t)
                best[t]=dict(record=win,source='add46')
                if win!=short:diff[t]=dict(selected=win,other=short)
        if i%50==0:print(step,i,len(won),flush=True)
    require(best==data['best'] and data['missing']==sorted(left-won)and data['differences']==diff,'winning trajectories')
    a=conditions(tasks,won&pilot,early&pilot,far&pilot,reverse)
    require(trials['gate']==a['expand']==report['detail']['gate']and a['ids']==trials['wins']and
        trials['first']==a['first']and trials['outward']==a['outward']and population==(left if a['expand']else pilot),'rule')
    for k,c in costs.items():
        expect=report['detail']['exposure'][k]
        require((c['rides'],c['steps'],c['success'])==(expect['attempts'],expect['commands'],expect['wins']),'costs '+k)
    fam=lambda ids:sorted({tasks[t]['family']for t in ids})
    use=rev if reverse else won
    eligible=len(use)>=(20 if reverse else 12)and len(fam(use))>=4
    require(eligible==report['detail']['eligible']and len(won)==report['detail']['accepted']and
       len(population)==report['detail']['checked']and len(left-won)==report['detail']['remaining']and
       (len(fwd),len(rev))==(report['detail']['direct'],report['detail']['inverse']),'admission')
    ok=eligible and a['expand']
    paths=[ENTRY,Path(cutlist112.__file__),X/'unseen112.py',Path(motion.__file__),prior/'verified.json',path/'registration.json',
       *[p for arm in 'AB' for p in (path/arm/'done.json',path/arm/'pilot.json',path/arm/'data.z',path/'sync'/arm/'complete.json')]]
    paths.extend([Path(backward.__file__),X/'lengths112.py'])
    if reverse:paths.append(historic)
    if ok:
        require(not (path/'STOP').exists()and report==read(path/'verified.json'),'admitted')
        paths.append(path/'verified.json')
    else:
        require(not (path/'verified.json').exists()and read(path/'STOP')['returncode']!=0,'refusal')
        paths.append(path/'STOP')
        for s in 'AB':
            logs=[p for p in path.glob(s+'-*.log')if 'supplementary population differs, inspect contract'in p.read_text('utf-8',errors='replace')]
            require(logs,'no documented refusal')
            paths+=logs
    if not reverse:
        ablation=dict(observed=conditions(tasks,other&pilot,earlier&pilot,set(),False),total=len(other),
                eligible=len(other)>=12 and len(fam(other))>=4,service_only=sorted(won-other),won_by=roles)
    else:ablation=None
    obj=dict(code=digest(ENTRY),folder=name(path),binding={name(p):digest(p)for p in paths},
        inputs=len(left),tested=len(population),pilot=len(pilot),trial=a,allow=ok,eligible=eligible,available=len(won),
        use=len(use),families=fam(use),added=len(won)if ok else 0,actual=costs,reversal=count,alternate=ablation,
        differences=diff,roles=roles,accepted_hash=sha(pack(best))if ok else None,
        statement='Outcomes by direction and policy, no use of refused observations by subsequent teaching.')
    print(name(BASE),save(BASE/step/'verified.json',obj),step,ok,len(won),len(use),len(population),a['expand'],flush=True)
if __name__=='__main__':assess(sys.argv[1])
