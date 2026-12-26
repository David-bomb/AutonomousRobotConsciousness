"""M-02, M-11. Independent classification from frozen commands and feasible distances.
No simulator actions, new policy decisions or changes to any map. The 3x3 observations refer to decisions before an action.
"""
from scope112 import *
import devproof112 as dev,retro112 as retro,behavior112 as beh
import csv,collections
HERE=Path(__file__);BASE=X/'checks/service-paths'/digest(HERE)[:10]
def demands(g):
    f='F' if g.real>g.fuel else ''
    h='R' if g.real>2*g.health else ''
    return f+h
def inspect(r,g):
    t=g.a;u={};v={};w={};last={};counts=collections.Counter();bumps=0
    required=demands(g);status='RUNNING'
    maxf=g.fuel;maxh=2*g.health
    for n,a in enumerate(r['commands'],1):
        require(status=='RUNNING','overrun')
        for i in (-g.p,0,g.p):
            for j in (-1,0,1):
                site=g.map[t+i+j]
                if site in 'FR':u.setdefault(site,n)
        choices=g.moves(t)
        for i in choices:
            if t!=i and g.map[i]in'FR':v.setdefault(g.map[i],n)
        z=choices[int(a)]
        if z==t:bumps+=1
        elif g.map[z]in'FR':
            site=g.map[z];w.setdefault(site,n);last[site]=n;counts[site]+=1
            if site=='F':maxf=n+100
            else:maxh=n+200-(n%2)
        t=z
        if t==g.b:status='SUCCESS'
        elif n>=maxf:status='EMPTY'
        elif n>=maxh:status='BROKEN'
        elif n>=g.limit:status='LIMIT'
    require((status,bumps,n,counts['F'],counts['R'])==(r['status'],r['bumps'],r['steps'],r['refuels'],r['repairs']),'physical counts')
    require(all(u[x]<=v[x]<=w[x] for x in w) and ''.join(w)==r['services'],'arrival')
    missing=''.join(x for x in required if x not in w)
    if status=='SUCCESS':grade='success';require(not missing,'service omission')
    elif not required:grade='optional_failure'
    elif not missing:grade='D'
    elif w:grade='C'
    elif set(required)&set(u):grade='B'
    else:grade='A'
    reason={'EMPTY':'F','BROKEN':'R'}.get(status)
    subtype=None
    if status not in ('SUCCESS','LIMIT') and grade=='D':
        subtype='depleted_after_visit'if reason in w else'additional_need'
        require(reason in w or reason not in required,'missing required')
    return dict(map=g.row['name'],category=grade,skill=g.skill,visit=w,legal=v,seen=u,missing=missing,required=required,result=status),dict(
        counts=counts,last=last,expiration=[maxf,maxh],subtype=subtype,
        seen_missing=sorted(set(missing)&set(u)),enterable_missing=sorted(set(missing)&set(v)))
def controls(maps):
    labels=list(csv.DictReader(dev.OLD.read_text('utf-8-sig').splitlines(),delimiter=';'))
    t={n:demands(g) for n,g in maps.items()}
    for key in [f'M{i}'for i in range(1,6)]:
        q=[r for r in labels if r['Модель']==key]
        require(len(q)==85 and {r['Карта dev']:r['Необходимо'] for r in q}=={k:v for k,v in t.items()if v},'threshold data')
        require(all(r['Условие']==maps[r['Карта dev']].skill for r in q),'map group')
    require(len(labels)==425,'records')
    checks={}
    for k,v in maps.items():
        checks[k]=dict(required=t[k],unrestricted=v.direct,feasible=v.real,initial_limit=[v.fuel,2*v.health],skill=v.skill)
    info=dict(script=digest(HERE),labels=digest(dev.OLD),grid=digest(dev.DEV),panel=digest(dev.OUT/'panel.json'),
        counts=collections.Counter(t.values()),cases=checks)
    return save(BASE/'needs.json',info)
def run(mark):
    src=retro.BASE/(mark+'.json');ledger=read(src);maps=dev.panel();threshold=controls(maps);records={}
    require(ledger['panel']==digest(dev.OUT/'panel.json'),'panel')
    for k,x in ledger['results'].items():
        path=retro.BASE/'points'/(k+'.json')
        require(digest(path)==x['evidence'] and read(path)['check']==digest(Path(retro.__file__)),'pair')
        data=read(path);case_maps={};stats={}
        for role in ('former','rebuilt'):
            levels=collections.defaultdict(collections.Counter);effects=collections.Counter();cases={};special={}
            for row in data['pair']['maps']:
                key=row['id'];r=row[role];g=maps[key];z,more=inspect(r,g)
                cases[key]=z;special[key]=more;levels[g.skill][z['category']]+=1
                if more['subtype']:effects[more['subtype']]+=1
                if z['category']=='B':effects['B_legal'if more['enterable_missing']else'B_only_in_window']+=1
            require(len(cases)==100 and sum(group['success'] for group in levels.values())==x['scores'][int(role=='rebuilt')],'validation')
            if role=='rebuilt':
                previous=read(beh.BASE/(k+'.json'))
                require({r['map']:r for r in previous['classification']['cases']}==cases,'observations '+k)
            case_maps[role]=dict(views=cases,details=special)
            stats[role]=dict(outcomes=levels,detail=effects)
        records[k]=dict(stats=stats,data=save(BASE/'points'/(k+'.json'),dict(cases=case_maps,source=digest(path))))
    save(BASE/(mark+'.json'),dict(needs=threshold,records=records,through=digest(src),
        limit='A/B category describes local window, not initial coordinates. One visit to each required type is only a lower bound on longer routes.'))
    print(name(BASE),mark,len(records),records[mark]['stats'])
if __name__=='__main__':run(sys.argv[1])
