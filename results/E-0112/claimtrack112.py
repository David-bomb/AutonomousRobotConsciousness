"""M-45. Verify every expected claim against the signed, already completed results without running policies."""
from scope112 import *
import cutlist112
import exclusive112 as runner
import collections
ENTRY=Path(__file__);BASE=X/'checks/issued-intents'/digest(ENTRY)[:10]
def root(folder,prog):
    return X/'checks'/folder/digest(X/(prog+'112.py'))[:10]
START=root('dispersion-safety','seedguard')
ROOTS=root('dispersion','spread')/'roots'
PAIR=root('live-return-source','liveorigin')/'alternative'
TAIL=root('terminal-controls','tailcontrast')
def expected(mode):
    lbl=None;db=[]
    if mode=='tail':
        lbl='tailcontrast112-train'
        for k in ('budget','repeat','expanded','same_all','fit_all'):
            db.append(TAIL/k/'M1')
            if k.endswith('_all'):db.append(TAIL/k/'E50')
    elif mode=='pair':
        lbl='liveorigin112-run'
        db=[PAIR/s/'assessment'/k for s in 'AB'for k in ('N49','RN49','E50','M1')]
    elif mode in ('local','roots','cut'):
        lbl='seedguard112-measure-'+mode
        db=[D/k for k in read(START/(mode+'.json'))['measurements']]
    elif mode in ('joint','return'):
        lbl='workmatched112-'+mode
        r=root('controlled-groups','workmatched')/mode
        db=[r/k for k in read(r/'verified.json')['replayed']]
    else:
        require(mode in list(map(str,range(1,9))),'phase')
        lbl='progressive112-run-'+mode
        r=root('successive-inputs','progressive')/('input-'+mode)
        db=[r/k for k in read(r/'verified.json')['rows']]
    token='dev-start.json' if mode in ('local','roots','cut') else 'evaluation-start.json'
    require(len(db)==len(set(db)),'duplicate destination')
    return lbl,{name(p/token)for p in db}
def candidates(mode,lbl):
    attempts=runner.BASE/'attempts'
    commands=[lbl];logs=[]
    if mode=='roots':
        commands+=['seedguard112-branch-roots'];logs=[*ROOTS.glob('96101-*.log'),*ROOTS.glob('96102-*.log')]
    if mode=='pair':logs=[*PAIR.glob('A-*.log'),*PAIR.glob('B-*.log')]
    for k in commands:
        paths=sorted(attempts.glob(k+'-*.json'))
        require(paths,'missing launch '+k)
        for p in paths:
            rec=read(p)
            require(rec['key']==k and rec['started']<=rec['completed'],'attempt')
            yield p,rec
    for log in sorted(logs):
        for line in log.read_text('utf-8-sig').splitlines():
            if line.startswith('INTENTS45 '):
                d=json.loads(line[10:])
                require(d['key']in ('seedguard112-one-roots-96101','seedguard112-one-roots-96102') if mode=='roots'
                        else d['key'] in ('liveorigin112-A','liveorigin112-B'),'worker')
                yield log,d
def publication(file,h):
    p=D/file;r=p.parent
    require(h==digest(p),'different request')
    q=read(p);score=read(r/'score.json');w=q['weights']
    require(score['weights']==w and score['tape']==digest(r/'dev.json'),'different evaluation')
    if p.name=='dev-start.json':
        c=r/'dev-capsule.json';m=r/'dev-published.json'
        require(read(m)==dict(start=h,capsule=digest(c),score=digest(r/'score.json'),ledger=score['tape']) and
           read(c)['body']['binding']==h and q['folder']==name(r),'early')
    else:
        c=r/'evaluation.bin';m=r/'evaluation-proof.json'
        require(q['seal']==digest(r/'freeze.json')==read(r/'freeze-proof.json')['digest'] and
                read(m)==dict(seal=q['seal'],score=digest(r/'score.json'),capsule=digest(c)),'late')
    dev=read(r/'dev.json')
    require(len(dev)==len({t['name']for t in dev})==100 and all(t['name'].startswith('e18-dev-')for t in dev) and
       score['wins']==sum(t['success']for t in dev) and score['steps']==sum(len(t['commands'])for t in dev),'results')
    return dict(marker=h,release=digest(m),actor=w,tape=score['tape'])
def verify(mode):
    reg=runner.validate()
    lbl,spec=expected(mode)
    calls={};sources={}
    for path,q in candidates(mode,lbl):
        require(q['authority']==reg and not(set(q['claims'])-spec),'unknown target')
        sources[name(path)]=digest(path)
        for k,h in q['claims'].items():
            require(k not in calls,'duplicate claim')
            calls[k]=publication(k,h)
    require(set(calls)==spec,'missing targets '+mode+str(sorted(spec-set(calls))[:3]))
    obj=dict(name=mode,sources=sources,registration=reg,script=digest(ENTRY),count=len(calls),claims=calls)
    print(mode,len(calls),save(BASE/(mode+'.json'),obj),flush=True)
    return obj
def all_checks():
    stages=['tail','local','roots','cut','pair','joint','return',*map(str,range(1,9))]
    seen=set();networks=collections.Counter();records={}
    for mode in stages:
        t=verify(mode);claims=t['claims']
        require(not seen.intersection(claims),'shared destination')
        seen.update(claims)
        networks.update(q['actor']for q in claims.values())
        records[mode]=dict(count=len(claims),file=digest(BASE/(mode+'.json')))
    print(name(BASE),save(BASE/'verified.json',dict(records=records,overall=len(seen),networks=len(networks),
        note='One exclusive creation per new evaluation destination. Distinct signed arms can share weights. No retrospective inference.')),len(seen),len(networks))
if __name__=='__main__':
    for selection in sys.argv[1:]:
        if selection=='all':all_checks()
        else:verify(selection)
