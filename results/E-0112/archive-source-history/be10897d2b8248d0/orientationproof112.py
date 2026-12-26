"""Independent train-only replay of orientation lotteries and complete pilot/collection receipts.
Map all paths back to the original arena, including failures. No neural or training code.
"""
from walkproof112 import *
import random,collections as co
import lengths112,walkproof112
HERE=Path(__file__)
OUT=X/'checks/orientation-physics'/digest(HERE)[:10]
def signed(p):
    v=read(p/'verified.json')
    require(digest(p/'registration.json')==v['registration'],'registration')
    return v
def bundle(p):
    d=signed(p);a,b=[(p/s/'data.z').read_bytes() for s in 'AB']
    require(a==b and sha(a)==d['encoded'],'paired output')
    d0=zlib.decompress(a)
    require(sha(d0)==d['raw'],'payload')
    return json.loads(d0)
def remap(r,k,base,g):
    shift=k%4;reflect=k//4
    title=g.row['name']
    dims=[g.w,g.h];expected=title if base else title+f'-rotation{shift}-mirror{reflect}'
    require(r['name']==expected and [r['w'],r['h']]==(dims[::-1] if shift%2 else dims),'variant name and extent')
    lut=[]
    for i in range(8):
        direction=(i-shift)%4
        if reflect:direction=((3 if i>=4 else 0)-direction)%4
        lut.append(str(direction+(4 if i>=4 else 0)))
    require(len(set(lut))==8 and not set(r['commands'])-set('01234567'),'actions')
    return dict(r,name=title,w=g.w,h=g.h,commands=''.join(lut[int(i)]for i in r['commands']))
def replay(root,sec,reg,t,g,pair):
    d=root/'A/traces'/(t+'.z');b=root/'B/traces'/d.name
    ix=d.with_suffix('.json')
    receipt=dict(reg=reg,id=t,hash=digest(d))
    require(digest(b)==receipt['hash'] and read(ix)==read(b.with_suffix('.json'))==receipt,'identity')
    data=json.loads(zlib.decompress(d.read_bytes()))
    arms=['old25','online28'] if sec else ['control','oriented']
    require(set(data)==set(arms),'teachers')
    report=Counter(maps=1);scores=[];solved=set();physical=Counter()
    for a in arms:
        rides=data[a]['rides'];require(len(rides)==32,'full group')
        hits=[]
        for j,r in enumerate(rides):
            k=j//4 if a!='control' else 0
            shared=not sec and a=='oriented' and j<4
            if shared:require(r==data['control']['rides'][j],'reused trial')
            rec=remap(r,k,a=='control' or shared,g)
            m=audit(g,rec,pair)
            if not shared:physical.update(m)
            report[a+'_commands']+=r['steps']
            if m['success']:
                solved.add(a)
                scores.append((rec['steps'],rec['commands'],a,j if a=='control' else len(hits),rec))
                hits.append(dict(orientation=k,trial=j%4,native=rec))
        if a!='control':require(hits==data[a]['certified'],'inverse winners')
        report[a+'_solved']+=int(bool(hits));report[a+'_wins']+=len(hits)
    report.update(union=int(bool(solved)),first_only=int(solved=={arms[0]}),second_only=int(solved=={arms[1]}),both=int(len(solved)==2))
    if not sec:report['shared_commands']=sum(r['steps']for r in data['control']['rides'][:4])
    return report,physical,digest(ix),min(scores,key=lambda e:e[:4])if scores else None
def review(which,scope):
    require(which in ('initial','later') and scope in ('pilot','complete'),'mode')
    sec=which=='later';root=X/('reexplore' if sec else 'expansion')
    reg=digest(root/'registration.json');cf=read(root/'registration.json')['spec']
    require(not cf['historical'] and cf['second']==sec and cf['layout']==signed(X/'layout')['raw'],'mode or arena')
    rows={r['task_id']:r for r in curriculum()['family']['native']};require(len(rows)==960,'native')
    chosen=X/'experience';p=chosen/'A/selected.z'
    require(digest(p)==cf['native']==signed(chosen)['detail']['data']==digest(chosen/'B/selected.z'),'base bank')
    seen=set(json.loads(zlib.decompress(p.read_bytes()))['native'])
    if sec:
        earlier=bundle(X/'expansion')['wins']
        require(cf['previous']==signed(X/'expansion')['raw'] and set(earlier).isdisjoint(seen),'prior exposure')
        seen.update(earlier)
    candidates=sorted(rows.keys()-seen);buckets=co.defaultdict(list)
    for t in candidates:buckets[rows[t]['family']].append(t)
    pilot=[]
    for k in sorted(buckets):
        v=buckets[k]
        pilot.extend(random.Random(('E103-leader-reexplore/'if sec else'E103-orientation-explore/')+k).sample(v,min(8,len(v))if sec else 8))
    other=[t for t in candidates if t not in set(pilot)]
    _,lengths=materials()
    ix={};wins={};stats={};physical=Counter()
    for phase,ids in [('pilot',pilot),('remaining'if sec else'confirmation',other)]:
        cnt=Counter()
        for t in ids:
            a,b,h,pick=replay(root,sec,reg,t,Arena(rows[t]),lengths[t])
            cnt.update(a);physical.update(b);ix[t]=h
            if pick:
                _,_,source,number,native=pick
                wins[t]=dict(family=rows[t]['family'],phase=phase,source=h,arm=source,native=native,
                    **{('trial'if sec else'entry'):number})
        stats[phase]=dict(cnt)
        if phase=='pilot':
            gate=(cnt['second_only']>=2 and cnt['union']>=5)if sec else(cnt['second_only']>=4 and cnt['second_only']>cnt['first_only'])
            ref=dict(registration=reg,gate=gate,pilot=pilot,stats=dict(cnt),traces=sha(pack(ix)),wins=sha(pack(wins)))
            require(read(root/'A/pilot.json')==read(root/'B/pilot.json')==ref,'gate proof')
            if scope=='pilot':break
    if scope=='complete':
        data=bundle(root)
        require(data['traces']==ix and data['stats']==stats and data['initial']==len(seen) and data['wins']==wins,'collection')
        order=sorted(wins)
        if not sec:
            decks=[]
            for fam in sorted({v['family'] for v in wins.values()}):
                own=[t for t in order if rows[t]['family']==fam]
                decks.append(random.Random('E103-expanded/'+fam).sample(own,len(own))[::-1])
            order=[c[i]for i in range(max(map(len,decks),default=0))for c in decks if len(c)>i]
        require(order==data['order'],'entry order')
    result=dict(script=digest(HERE),dependencies={name(Path(p.__file__)):digest(Path(p.__file__))for p in (lengths112,walkproof112)},
        registration=reg,base=len(seen),issues=len(ix),distinct_wins=len(wins),gate=gate,stats=stats,sources=sha(pack(ix)),
        selected=sha(pack(wins)),physical=physical,limit='validates observed commands and order, not logits')
    save(OUT/which/(scope+'.json'),result)
    print(name(OUT),which,scope,gate,len(ix),len(wins),physical,flush=True)
if __name__=='__main__':review(*sys.argv[1:])
