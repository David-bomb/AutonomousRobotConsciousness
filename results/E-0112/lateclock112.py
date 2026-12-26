"""H-14, L-02, M-03. Independent late online issue, including old vs regenerated static maps.
Genuine prefix only. After the first change the old simulation stops, no fabricated counterfactual reward.
"""
from scope112 import *
import clockproof112 as classes,courses112 as schedule,walkproof112 as physics
import collections,zlib,math
HERE=Path(__file__)
BASE=X/'checks/late-issue'/digest(HERE)[:10]
ORDER='R39 R40 R43 R44 R45 R46 R47 R48 RN49 M1'.split()
HIST=X/'checks/late-online'/digest(X/'latebase112.py')[:10]
CONFIG=X/'checks/late-config'/digest(X/'latewire112.py')[:10]
def archived(root,token):
    d=root/'hist'/token;t=read(d/'contract.json')
    require(t['branch']==token and t['registration']==digest(root/'registration.json'),'control')
    valid=[]
    for c in d.glob('gen-*/COMMIT'):
        p=c.parent
        if digest(p/'receipt.json')!=c.read_text('ascii'):continue
        record=read(p/'receipt.json')
        require(record['identity']==t and record['semantic']==sha(pack({k:v for k,v in record.items()if k not in ('state','semantic')})),'contract')
        require(all(digest(p/f)==record[z]for f,z in [('tape.bin','tape'),('extra.json','extra'),('state.pt','state')]),'generation')
        valid.append((dict(key=record['semantic'],weights=record['weights'],parts=record['parts']),record,zlib.decompress((p/'tape.bin').read_bytes())))
    require(len(valid)==1,'ambiguous')
    return valid[0]
def build(maps,c):
    q=schedule.Independent(maps,dict.fromkeys(t for _,t in maps['retry']),dict(c,course='retry-16-groups'))
    # Only the constructor uses retry-16-groups. set_retry switches to the actual transfer variant.
    q.begin(c,None)
    q.decision=c['selection_sha']
    return q
def one(k,mode,maps,old,atlas,lengths,rule):
    root=(CONFIG if k=='R45'else HIST)/k if mode=='control'else X/'late'/k
    cert=read(root/'verified.json')
    if mode=='live':require(cert['registration']==digest(root/'registration.json'),'stage')
    cfg=dict(rule['settings'],seed=rule['seed'])
    require(cfg['seed']==(95007 if k=='R45'else 95002)and cfg['group']==4 and cfg['starts_per_batch']==16 and
        cfg['selection_sha']==digest(F/'greedy-retry/decisions/uniform-diagnostic.json'),'program')
    q=build(maps,cfg);oldq=build(old,cfg);seen=collections.Counter();counts=collections.Counter();points={}
    history=[];parent=None;divergence=None;prior=b'';donor=None;full=[];updates=0
    oldrows={r['task_id']:r for section in ('base','family')for ls in old[section].values()for r in ls}
    for budget in rule['thresholds']:
        token=k+'-'+str(budget)
        sig,m,data=(archived if mode=='control'else schedule.paired_read)(root,token)
        t=m['identity'];c=t['config'];details=t['options']
        if parent is None:donor=parent=t['parent']
        require(t['parent']==parent and t['prefix']==sha(prior)and data.startswith(prior)and len(data)>len(prior),'parent')
        require(details['parent']==donor and t['tasks']in atlas and t['seed']==cfg['seed'] and c==dict(cfg,budget=budget,initial=c['initial']),'config')
        rows=atlas[t['tasks']]
        group=[]
        for line in data[len(prior):].splitlines():
            r=json.loads(line);classes.feed(q,r,0)
            tid=r['task'];kind=r['kind'];seen[kind]+=1
            if divergence is None:
                pick,category=oldq.take()
                if (pick,category)!=(tid,kind) or oldrows[pick]!=rows[tid]:
                    divergence=dict(group=q.i,past=[pick,category],current=[tid,kind])
                elif r['wins']!=4:oldq.weak.add(tid)
            trips=r['rides']
            require(r['accepted']and len(trips)==4 and r['wins']==sum(v['success']for v in trips)and
                   r['varying']==(len({v['actual_return']for v in trips})>1),'objective')
            require(counts['steps']<budget,'late stop')
            g=physics.Arena(rows[tid])
            for a in trips:counts.update(physics.audit(g,a,lengths[tid]))
            require(r['commands']==counts['steps'],'time')
            history.append((kind,tid));group.append(r)
            flush=len(group)==16 or r['commands']>=budget
            require(r['pending']==(0 if flush else 4*len(group)) and r['applied']==(2*len(group)if flush else 0)
                    and len(r['norms'])==r['applied'] and all(math.isfinite(v) for v in r['norms']),'batch')
            updates+=r['applied']
            require(r['updates']==updates and len(r['adv'])==4,'totals')
            if flush:
                informative=sum(any(v['adv'])for v in group)
                steps=sum(float(v)!=0 for v in r['norms'])
                require(informative or not steps,'unexplained gradient')
                full.append(dict(end=q.i,n=len(group),varying=sum(v['varying'] for v in group),with_advantage=informative,
                                nonzero_steps=steps,pooled=bool(steps and not any(r['adv'])),end_commands=r['commands']))
                group=[]
        require(not group and counts['steps']>=budget and m['end']['commands']==counts['steps']and
                m['end']['groups']==q.i and m['end']['updates']==updates==2*q.i,'threshold')
        require(sig['parts']['queue']==q.digest(),'scheduler '+token)
        oldstate=None if divergence else oldq.digest()
        if not divergence:
            keys=oldq.keys;oldq.keys=q.keys
            require(q.digest()==oldq.digest(),'moving state mismatch')
            oldq.keys=keys
        points[token]=dict(groups=q.i,updates=updates,commands=counts['steps'],receipt=sig['key'],queue=q.digest(),
            alternate_keys=oldstate,course=sha(pack(history)),delta=divergence,initial=c['initial'])
        prior=data;parent=sig['key']
    if mode=='live':require(cert['proof']==sig and cert['end']==m['end'],'consumer')
    report=dict(input=digest(root/'verified.json'),registration=digest(root/'registration.json'),parent=donor,thresholds=points,
           issued=seen,order=sha(pack(history)),groups=q.i,updates=updates,stats=counts,first_prior_difference=divergence,
           batches=full,nonzero_steps=sum(v['nonzero_steps']for v in full),credit=sum(v['pooled']for v in full))
    return report
def run(mode):
    require(mode in ('live','control'),'mode')
    maps=physics.curriculum();p=F/'train-pools.json'
    require(digest(p)==read(A/'manifest.json')['files'][name(p)]['sha256'],'old pool')
    old=dict(maps,base=read(p));atlas,lengths=physics.materials()
    rules=read(X/'late-plan/schedule.json')
    require(set(ORDER)=={k for k,r in rules.items()if 'settings'in r},'scope')
    cfg=save(BASE/mode/'registration.json',dict(code={name(f):digest(f)for f in [HERE,Path(classes.__file__),Path(schedule.__file__),
        Path(physics.__file__)]},schedule=sha(pack(rules)),old=digest(p),layout=digest(X/'layout/verified.json'),phase=mode,
        rule='Historical keys only in isolated shadow. Replay through the first different task. Never supply these inputs to a learner.'))
    n=collections.Counter();cert={}
    for s in ORDER:
        a=one(s,mode,maps,old,atlas,lengths,rules[s])
        n.update(a['stats']);n.update(groups=a['groups'],updates=a['updates'],nonzero=a['nonzero_steps'],pooled=a['credit'])
        cert[s]=save(BASE/mode/(s+'.json'),a)
        print(s,a['stats']['steps'],a['updates'],a['first_prior_difference'],flush=True)
    save(BASE/mode/'verified.json',dict(registration=cfg,traces=cert,counts=n))
    print(name(BASE),dict(n))
if __name__=='__main__':run(sys.argv[1])
