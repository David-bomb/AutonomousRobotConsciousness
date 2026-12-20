"""Audit issued trips independently. Narrow scope: arenas signed by lengths112. Does not use production dynamics."""
from lengths112 import *
import reissue112
DEST=X/'checks/training-trips'/digest(Path(__file__))[:10]
def grade(n,d):
    require(d and n>=d,'faster than physical minimum')
    x=2*(n-d)/max(4,d)
    scale=0.15/(math.log(2)+1+(math.exp(3)-1)/2)
    if x>=6:return .15
    if x>3:return scale*(math.log(2)+1+(math.exp(x-3)-1)/2)
    if x>1:return scale*(math.log(2)+(x-1)/2)
    return scale*math.log(1+x)
def audit(g,r,lengths):
    direct,real=lengths
    row=g.row
    pos=g.a;fuel=g.fuel;health=g.health;area=g.mask(pos)
    last=0;bumps=0;refuels=repairs=0;sites='';arm=None
    course=row['name'];stem,flag,rad=course.rpartition('-short')
    moved=bool(flag and rad.isdecimal()and row.get('parent')==stem)
    cross=row.get('junction')if not moved else None
    junc=(cross[1]+1)*g.p+cross[0]+1 if cross else None
    commands=r['commands'];status='RUNNING'
    for n,key in enumerate(commands,1):
        a=ord(key)-48
        if status!='RUNNING'or not 0<=a<8:raise ValueError(('out of time',n))
        dest=g.moves(pos)[a]
        health-=1-n%2;fuel-=1
        if pos==dest:bumps+=1
        else:
            if pos==junc and arm is None:
                dx=dest%g.p-pos%g.p;dy=dest//g.p-pos//g.p
                ax,ay=row['arm_delta']
                if ax*dx+ay*dy:arm=(dx,dy)==(ax,ay)
            pos=dest
            cell=g.map[pos]
            if cell=='F':
                fuel=100;refuels+=1
                if 'F'not in sites:sites+='F'
            elif cell=='R':
                health=100;repairs+=1
                if 'R'not in sites:sites+='R'
            added=g.mask(pos)
            if added&~area:area|=added;last=n
        if pos==g.b:status='SUCCESS'
        elif not fuel:status='EMPTY'
        elif not health:status='BROKEN'
        elif n==g.limit:status='LIMIT'
    steps=len(commands);won=int(status=='SUCCESS')
    require(steps and status!='RUNNING','premature end')
    stage=row.get('stage')if not moved else None
    qualified=bool(won)
    if not moved:
        if row.get('tier')==1:qualified=bool(won and steps==1)
        elif stage==1:qualified=bool(won and steps<=direct+1)
        elif stage==2 and cross:qualified=bool(won and arm)
        elif stage in (4,5):
            need=row['required']
            actual=sites if row['group']>=2 else ''.join(c for c in sites if c in need)
            qualified=bool(won and actual==need)
    cost=grade(steps,real)if won else 0.
    model=dict(name=course,family=row['family'],status=status,w=g.w,h=g.h,steps=steps,success=won,bonus=won,
               bumps=bumps,refuels=refuels,repairs=repairs,stale=steps-last,reward='log-linear-exp',services=sites,
               first_arm=arm,qualified=qualified,stage=stage,shortest=real,group=row.get('group')if not moved else None,
               geometry=row.get('geometry')if not moved else None)
    if moved:model['exercise']='short_navigation'
    if 'bypass_direction'in row and not moved:model['bypass_direction']=row['bypass_direction']
    floating=dict(actual_return=won-cost,penalty=cost,coverage=area.bit_count()/g.n,length=steps/(g.w+g.h))
    bad={k:(r.get(k,'absent'),v)for k,v in model.items()if k not in r or r[k]!=v}
    for k,v in floating.items():
        if k not in r or not math.isclose(r[k],v,rel_tol=0,abs_tol=1e-14):bad[k]=(r.get(k),v)
    if bad:raise ValueError(('physical delta',course,commands[:60],bad))
    return dict(rides=1,steps=steps,bumps=bumps,refuels=refuels,repairs=repairs,success=won,qualified=qualified,short=moved,
              paid=bool(cost),detour=real>direct,optimal_detour=bool(won and real>direct and not cost),**{status:1})
def materials():
    d=read(CHECK/'verified.json')
    require(d['delta']==0 and d['identity']==digest(CHECK/'ids.json')and d['lengths']==digest(CHECK/'lengths.json'),'minimum census')
    rows=tables(curriculum());costs=read(CHECK/'lengths.json')
    ids={t:costs[k]for t,k in read(CHECK/'ids.json').items()}
    def cat(*k):return {r['task_id']:r for x in k for group in rows[x].values()for r in group}
    p=cat('base','family')
    variants=[cat('base'),p,cat('base','obstacle-bridge'),cat('base','service-bridge'),cat('rotations')|p,cat('family')]
    atlas={sha(pack(v)):v for v in variants}
    return atlas,ids
def work(args):
    arch=read(X/'resolved.json')['registrations']
    atlas,ids=materials();results={};total=Counter()
    for word in args:
        partial=word.endswith('+');folder=word.rstrip('+')
        require(re.fullmatch(r'[A-Za-z0-9_/-]+',folder)and not folder.startswith('/'),'folder')
        w=X/folder;spec=read(w/'registration.json')['spec']
        cfg=spec.get('programs',spec.get('program'))
        require(cfg,'unnamed sources')
        if not partial:require(read(w/'verified.json')['registration']==digest(w/'registration.json'),'end')
        for title,stages in cfg.items():
            n=stages[-1]['budget']
            require(arch[title]['cutoff']==n,'final')
            tag=title+'-'+str(n)
            dest=DEST/folder/(title+'.json')
            if partial and not all((w/'sync'/arm/(tag+'.json')).is_file()for arm in 'AB'):continue
            sig,m,raw=reissue112.paired_read(w,tag)
            if not dest.is_file():
                tab=m['identity']['tasks'];require(tab in atlas,'unverified task space '+title+' '+tab)
                tasks=atlas[tab];stats=Counter();seen=set();areas=collections.OrderedDict()
                for b in raw.splitlines():
                    row=json.loads(b);tid=row['task']
                    if tid not in areas:
                        if len(areas)>=96:areas.popitem(last=False)
                        require(geometry(tasks[tid])==read_id[tid],'identity')
                        areas[tid]=Arena(tasks[tid])
                    seen.add(tid)
                    for rec in row['rides']:stats.update(audit(areas[tid],rec,ids[tid]))
                result=dict(state=sig['key'],tape=sha(raw),cards=len(seen),groups=m['end']['groups'],actual=stats,
                     table=tab,distances=digest(CHECK/'verified.json'))
                require(stats['steps']==m['end']['commands']and stats['rides']==result['groups']*m['identity']['width'],'lengths')
                save(dest,result)
            result=read(dest)
            require(result['state']==sig['key']and result['tape']==sha(raw)and result['distances']==digest(CHECK/'verified.json'),'result binding')
            results[title]=digest(dest);total.update(result['actual'])
        print(word,len(results),total['steps'],flush=True)
    require(results,'nothing checked')
    book=dict(sources=args,measurements=results,confirmed=total,validator=digest(Path(__file__)),dependencies={n:digest(X/n)for n in ('reissue112.py','lengths112.py')})
    out=DEST/('report-'+sha(pack(book))[:12]+'.json')
    save(out,book)
    print(name(out),total,flush=True)
if __name__=='__main__':
    read_id=read(CHECK/'ids.json')
    work(sys.argv[1:])
