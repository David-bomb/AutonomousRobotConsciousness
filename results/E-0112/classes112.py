"""M-02 service outcomes on the 100 permitted development maps. Re-read routes, no live actions."""
import online112 as api
from online112 import *
import csv
CLASSES=F/'service-diagnosis-dev-20261215/required-dev.csv'
DELTAS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def routes(records,baseline=False):
    skill=dev_group()
    data={s['Карта dev']:s for s in csv.DictReader(CLASSES.read_text('utf-8-sig').splitlines(),delimiter=';') if s['Модель']=='M1'}
    cards={r['name']:r for r in course.assess_rows('dev')}
    require(set(data)==set(skill) and len(records)==len(cards)==100 and set(cards)=={r['name'] for r in records},'labels')
    cases=[];frequencies=defaultdict(Counter)
    for r in records:
        name=r['name'];c=cards[name];grid=c['grid']
        w,h=len(grid[0]),len(grid)
        def cell(x,y):return grid[y][x] if 0<=x<w and 0<=y<h else '#'
        x,y=next((x,y)for y,row in enumerate(grid) for x,v in enumerate(row)if v=='A')
        need=data[name]['Необходимо'] if name in data else ''
        seen={};legal={};visit={};counts=Counter();bumps=0
        for i,k in enumerate(r['commands'],1):
            def ok(a,b):return all(cell(u,v)!='#'for u,v in ((x+a,y+b),(x+a,y),(x,y+b)))
            for dx,dy in DELTAS:
                t=cell(x+dx,y+dy)
                if t in ('F','R'):
                    seen.setdefault(t,i)
                    if ok(dx,dy):legal.setdefault(t,i)
            dx,dy=DELTAS[int(k)]
            if not ok(dx,dy):bumps+=1;continue
            x+=dx;y+=dy
            t=cell(x,y)
            if t in ('F','R'):counts[t]+=1;visit.setdefault(t,i)
        require((bumps,counts['F'],counts['R'],len(r['commands']))==(r['bumps'],r['refuels'],r['repairs'],r['steps']),'physics')
        require(all(seen[t]<=legal[t]<=visit[t]for t in visit),'visibility')
        missing=''.join(t for t in need if t not in visit)
        if r['success']:label='success';require(not missing,'impossible success')
        elif not need:label='optional_failure'
        elif not missing:label='D'
        elif visit:label='C'
        elif any(t in seen for t in missing):label='B'
        else:label='A'
        kind=skill.get(name,'optional')
        frequencies[kind][label]+=1
        if baseline and need:require(label==data[name]['Класс'],'archived label')
        cases.append(dict(map=name,required=need,missing=missing,seen=seen,legal=legal,visit=visit,skill=kind,result=r['status'],category=label))
    return dict(cases=cases,counts=dict(frequencies),archive=digest(CLASSES))
if __name__=='__main__':
    old=checked_index()['M1'].parent/'dev/rides.json'
    stats=routes(read(old),True)
    p=X/'checks/service-types'/digest(Path(__file__))[:10]
    save(p/'verified.json',dict(records=digest(old),stats=stats,code=digest(Path(__file__))))
    print(name(p),stats['counts'])
