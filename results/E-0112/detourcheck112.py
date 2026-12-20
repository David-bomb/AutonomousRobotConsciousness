"""M-48. Small exact tests and interpretation of the stored service boundaries. Never consult a policy."""
from scope112 import *
import cutlist112
import detourtime112 as tested
from collections import Counter
ENTRY=Path(__file__);BASE=X/'checks/detour-interpretation'/digest(ENTRY)[:10]
CYCLES=X/'checks/terminal-cycles/b2ea0cc13f'
def board(*rows):
    return tested.dev.Dev(dict(name='e18-dev-diagnostic',family='fabricated',grid=rows,fuel=100,health=100))
def checks():
    point=tested.step
    g=board('AB');hit=point(g,(g.a,1,1,1),g.b);require(hit==(g.b,0,0,2),'last move')
    v=board('A.B');moves,d=tested.graph(v);reach=tested.solvers(v,moves)
    require(reach((v.a,2,1,0),True)==2 and reach((v.a,2,1,1),True)is None and
        reach((v.a,1,2,0),True)is None,'resources before goal')
    row=dict(commands='00',status='LIMIT',bumps=2,steps=2,refuels=0,repairs=0,services='',success=0)
    v.limit=2
    z=tested.trace(v,moves,d,reach,row)[0]
    require(z['reason']=='deadline'and z['first_irreversible']['step']==1 and z['first_irreversible']['slack']==[0,-1],'horizon')
    for tile in 'FR':
        g=board('A'+tile+'B')
        for p in (0,1):
            t=point(g,(g.a,1 if tile=='F'else 20,1 if tile=='R'else 20,p),g.a+1)
            require(t[1 if tile=='F'else 2]==100,'replenish')
            bumped=point(g,t,g.moves(t[0])[0])
            require(bumped==(t[0],t[1]-1,t[2]-int(p==0),t[3]+1),'standing on service')
    g=board('A#B','...')
    require(g.direct==4 and g.moves(g.a)[5]==g.a,'corner or wall cut')
    examples=[('AB',),('A.B',),('AFB',),('ARB',),('AF.RB',),('A#B','R.F'),('A##B','.F.R'),('A..','.#.','F.R','..B')]
    samples=Counter()
    for rows in examples:
        g=board(*rows);moves,d=tested.graph(g);reach=tested.solvers(g,moves)
        for pos in moves:
            for fuel in range(1,6):
                for health in range(1,4):
                    for parity in (0,1):
                        val=reach((pos,fuel,health,parity),True)
                        require(val is None or val>=d['B'][pos],'geometry')
                        samples['unreachable' if val is None else 'goal'if not val else 'feasible']+=1
    return dict(cases=samples,synthetic_boards=len(examples),ends=['fuel','health','goal','repair','refuel','no stationary refill','corner','time'])
def reason(obj):
    event=obj['first_irreversible']
    if event is None:
        require(obj['won'],'absence of boundary')
        return 'finish'
    require(not obj['won'] and event['slack'][0]>=0 and (event['slack'][1] is None or event['slack'][1]<0),'feasibility')
    if event['minimum'][1] is not None:return 'deadline'
    fuel,h=event['after'];ticks=2*h-(event['step']%2)
    d=event['distances'];b=d['B'][1]
    require(b>0,'nonterminal')
    cause=''.join(k for k,t in [('F',fuel),('R',ticks)]if min(b,d[k][1] if d[k][1] is not None else b)>t)
    return cause or 'joint'
def collect(mode):
    require(mode in ('reference','complete'),'mode')
    script=digest(tested.ENTRY);require(script.startswith('1f06861f39'),'algorithm')
    controls=checks()
    root=tested.BASE
    src=root/(mode+'.json')
    tab=read(src);require(tab['inputs'][name(tested.ENTRY)]==script,'provenance')
    if mode=='reference':require(digest(src)=='70cdd1b9ae1699907a3b8f09924441b54fdfd54b0d8313ef1dfcb5cee90ec4d8','prior')
    cyc=read(CYCLES/'verified.json');require(cyc['detail']==digest(CYCLES/'by-map.json'),'periods')
    cycles=read(CYCLES/'by-map.json')
    counts={};records={};groups={};first=Counter()
    for n,r in tab['maps'].items():
        a={}
        for key,o in r['outcomes'].items():
            category=reason(o)
            counts.setdefault(key,Counter())[category]+=1
            q=o['first_irreversible'];stage=q and q['step'];bump=bool(q and q['bump'])
            summary=dict(status=o['result'],command=stage,kind=category,wall=bump,steps=o['steps'])
            if key in ('historical','9'):
                y=cycles[n]['old'if key=='historical'else'current']
                require(y['status']==o['result'] and y['steps']==o['steps'] and y['bumps']==o['bumps'],'outcome')
                summary.update(cycle_from=y['prefix']+1 if y['period']else None,period=y['period'],
                               within_cycle=bool(y['period'] and stage is not None and stage>y['prefix']))
            a[key]=summary
        records[n]=a
        for k,event in r['pairs'].items():
            groups.setdefault(k,[])
            if event['kind'] not in ('gain','loss'):continue
            u,v=tab['pairs'][k];failed=a[u if event['kind']=='gain'else v]
            require(event['first']+event['offset']==failed['command'],'first changed command')
            groups[k].append(dict(map=n,effect=event['kind'],first=event['first'],irreversible=failed['command'],cause=failed['kind']))
            if k in tested.SOURCES:first['same'if event['on_first']else'later']+=1
    require(all(sum(c.values())==8 for c in counts.values()),'coverage')
    result=dict(source=digest(src),script=digest(ENTRY),evidence=digest(CYCLES/'verified.json'),tests=controls,counts=counts,details=records,changes=groups,first=first,
        meaning='F/R when distance to either the goal or nearest station exceeds remaining attempts. Joint if neither bound alone rules out arrival. Cycle membership is retrospective.')
    print(name(BASE),save(BASE/(mode+'.json'),result),controls,counts['9'],first,flush=True)
if __name__=='__main__':collect(sys.argv[1])
