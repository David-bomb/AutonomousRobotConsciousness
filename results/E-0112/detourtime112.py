"""H-04 / M-11. Offline diagnostics on the eight E-0018 service detours only.
No policy, model, rollout generator, fitting, action recommendations or changes to a saved ride.
Measure feasibility after an observed prefix. A search returns a distance, never a command sequence.
"""
from scope112 import *
import cutlist112
import devproof112 as dev
import servicepath112 as service
from collections import Counter,deque
from functools import lru_cache
ENTRY=Path(__file__);BASE=X/'checks/detour-deadlines'/digest(ENTRY)[:10]
LEDGER=X/'checks/stage-ledger/384469301c/M1.json'
LATE=X/'checks/late-totals/2414dfb569'
MAIN=X/'checks/successive-inputs/e299d1b4a7'
SOURCES='L38 D43 W44 W45 T46 A47 S47 W48 N49'.split()
KNOWN={'historical':'6d0673b2839179e738673b6a32abb6a385f11b9fd28f3343255c17cf303eef11',
       '0':'f07021a584d553ec080656a83206351bf1c97bba426e812097a62304db9e45b3',
       '9':'ed65fe251ec4788b2b6e001caada776970818fbbd79bca126ac7f2d09d81cc6f'}
def graph(g):
    # Compare independently enumerated, corner-safe neighbors with those used for physical replay.
    actions={};targets=[]
    for p,c in enumerate(g.map):
        if c=='#':continue
        row=[]
        for x,y in [(0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)]:
            j=p+x+g.p*y
            if '#' in (g.map[j],g.map[p+x],g.map[p+y*g.p]):j=p
            row.append(j)
        require(tuple(row)==g.moves(p),'edges')
        actions[p]=tuple(row)
        if c=='B':targets.append(p)
    require(all(i in actions[j]for i,choices in actions.items()for j in choices),'symmetry')
    def length(symbol):
        todo=deque(i for i in actions if g.map[i]==symbol);d={i:0 for i in todo}
        while todo:
            i=todo.popleft()
            for j in actions[i]:
                if j not in d:d[j]=d[i]+1;todo.append(j)
        return d
    distances={c:length(c)for c in 'BFR'}
    require(targets==[g.b] and distances['B'][g.a]==g.direct,'geometric')
    return actions,distances

def step(g,state,dest):
    pos,f,h,n=state
    require(pos!=g.b and h>0 and f>0,'past terminal')
    n+=1;h-=int(n%2==0);f-=1
    if dest!=pos:
        if g.map[dest]=='F':f=100
        if g.map[dest]=='R':h=100
    return (dest,f,h,n)

def solvers(g,moves):
    ways={i:tuple(sorted(set(v)))for i,v in moves.items()}
    @lru_cache(maxsize=None)
    def minimum(p,f,h,parity):
        # Earlier equal-parity arrivals with no less of either stock dominate later arrivals.
        if p==g.b:return 0
        if min(f,h)<=0:return None
        queue=deque([(p,f,h,parity)])
        fronts={(p,parity):[(f,h)]}
        while queue:
            s=queue.popleft()
            for target in ways[s[0]]:
                pos,u,v,t=step(g,s,target)
                if pos==g.b:return t-parity
                if min(u,v)<=0:continue
                group=fronts.setdefault((pos,t%2),[])
                if any(a>=u and b>=v for a,b in group):continue
                group.append((u,v));queue.append((pos,u,v,t))
        return None
    @lru_cache(maxsize=None)
    def exhaustive(p,f,h,parity):
        # Independent check at each reported boundary. Keep exact resource states, no dominance.
        # Health is represented by remaining commands, so its parity is the clock parity.
        if p==g.b:return 0
        if min(f,h)<=0:return None
        wave={(p,f,2*h-parity)};seen=set(wave);depth=0
        while wave:
            new=set();depth+=1
            for i,left,ticks in wave:
                for j in g.moves(i):
                    if j==g.b:return depth
                    tile=g.map[j]if j!=i else '.'
                    a=100 if tile=='F'else left-1
                    b=200-((parity+depth)%2)if tile=='R'else ticks-1
                    if a>0 and b>0 and (j,a,b) not in seen:new.add((j,a,b))
            seen.update(new);wave=new
        return None
    def remaining(s,test=False):
        pos,u,v,t=s
        key=(pos,u,v,t%2);d=minimum(*key)
        if test:require(d==exhaustive(*key),'exact reachability disagreement')
        return d
    return remaining

def trace(g,acts,d,rem,r):
    val,detail=service.inspect(r,g)
    s=(g.a,g.fuel,g.health,0);states=[s];depart=None
    for i,c in enumerate(r['commands'],1):
        p=s[0];j=acts[p][int(c)];s=step(g,s,j)
        if p!=j and d['B'][j]>=d['B'][p]and depart is None:depart=i
        states.append(s)
    end=('SUCCESS' if s[0]==g.b else 'EMPTY' if not s[1] else 'BROKEN' if not s[2] else 'LIMIT' if s[-1]==g.limit else None)
    won=end=='SUCCESS'
    require(r['status']==end and won==bool(r['success']) and r['steps']==s[3],'observed trace')
    def possible(i,check=False):
        x=rem(states[i],check)
        return x is not None and i+x<=g.limit
    require(possible(0,True) and rem(states[0])==g.real and possible(s[3],True)==won,'threshold')
    def event(i):
        before,after=states[i-1:i+1]
        a,b=[rem(t,True)for t in (before,after)]
        p=before[0];j=after[0]
        window=''.join(c for c in 'FR'if any(g.map[p+x+y*g.p]==c for y in (-1,0,1)for x in (-1,0,1)))
        reachable=''.join(c for c in 'FR'if any(k!=p and g.map[k]==c for k in acts[p]))
        return dict(step=i,command=r['commands'][i-1],before=list(before[1:3]),after=list(after[1:3]),
              distances={c:[d[c].get(p),d[c].get(j)]for c in 'BFR'},minimum=[a,b],
              slack=[g.limit-i+1-a if a is not None else None,g.limit-i-b if b is not None else None],
              adjacent=window,accessible=reachable,entry=g.map[j] if j!=p and g.map[j]in'FR'else'',bump=p==j)
    if won:loss=None;reason=None
    else:
        lo,hi=0,s[3]
        while hi-lo>1:
            mid=(lo+hi)//2
            if possible(mid):lo=mid
            else:hi=mid
        require(possible(lo,True)and not possible(hi,True)and hi==lo+1,'first irreversible transition')
        loss=event(hi)
        reason='deadline'if loss['minimum'][1] is not None else 'empty'if min(states[hi][1:3])==0 else 'route'
    return dict(result=end,won=won,steps=r['steps'],commands=sha(r['commands'].encode()),bumps=r['bumps'],
            nonprogress=depart,view=val,first_irreversible=loss,reason=reason),event

def archive():
    require(digest(LEDGER)==KNOWN['historical'],'reference')
    marker=read(LEDGER)['stages']['M1'];path=D/marker['source']
    require(path.is_relative_to(X) and digest(path)==marker['seal'],'retrospective pair')
    source=read(path)['pair']['maps'];require(len(source)==100,'archive size')
    return ({key:{row['id']:row[side]for row in source}for key,side in [('historical','former'),('9','rebuilt')]},path)
def terminal(key,comparison):
    if key=='0':home=X/'checks/controlled-groups/27c1509199/joint/M1/dev.json'
    else:
        require(str(int(key))==key and 1<=int(key)<=8,'arm')
        home=MAIN/('input-'+key)/'M1/dev.json'
    book=LATE/(key+'.json');z=read(book)
    if key=='0':require(digest(book)==KNOWN['0'],'base')
    else:require(digest(book)==comparison['inputs'][name(book)],'matched ledger')
    t=z['stages']['M1'];records=read(home)
    require(z['protocol']==key and len(records)==100 and t['dev']==sha(pack(records))==digest(home),'tape')
    return {r['name']:r for r in records}
def static():
    require(digest(MAIN/'registration.json')=='da9c7844de63e0d57c2a0f2790152c67daedb667dd90dda49f592ebaad733408' and
        read(MAIN/'registration.json')['spec']['order']==SOURCES,'ordered plan')
    require(digest(LATE/'9.json')==KNOWN['9'],'primary')
    data,f=archive();data['0']=terminal('0',None)
    inputs={name(k):digest(k)for k in (ENTRY,LEDGER,f,dev.DEV,service.HERE,dev.HERE,Path(dev.rules.__file__),
        X/'lengths112.py',LATE/'0.json',LATE/'9.json',MAIN/'registration.json')}
    return data,inputs
def compare(z,y,p,q,a,b):
    l,r=z['commands'],y['commands']
    n=next((k+1 for k,(i,j)in enumerate(zip(l,r))if i!=j),None)
    if n is None:
        require(l==r and p==q,'equal prefix')
        return dict(first=None,kind='unchanged',on_first=False)
    left,right=a(n),b(n)
    require(left['before']==right['before']and left['minimum'][0]==right['minimum'][0],'prefix')
    kind='gain'if q['won']and not p['won']else'loss'if p['won']and not q['won']else'changed'
    on_first=False;offset=None
    if kind in ('gain','loss'):
        failed=p if kind=='gain'else q
        offset=failed['first_irreversible']['step']-n
        require(offset>=0,'winning prefix')
        on_first=offset==0
    return dict(first=n,kind=kind,on_first=on_first,offset=offset,left=left,right=right)
def run(mode):
    require(mode in ('reference','complete'),'mode')
    data,inputs=static()
    pairs={'old_to_new':('historical','9'),'common_orders':('0','9')}
    if mode=='complete':
        ref=BASE/'reference.json';prev=read(ref)
        require(prev['inputs']==inputs,'prior sources')
        proof=X/'checks/label-effects/9c50c322a8/matched.json';joint=read(proof)
        require(joint['order']==SOURCES and len(joint['summary'])==10,'order')
        inputs[name(proof)]=digest(proof);inputs[name(ref)]=digest(ref)
        for i,k in enumerate(SOURCES):
            if i:data[str(i)]=terminal(str(i),joint)
            pairs[k]=(str(i),str(i+1))
    records={};summary={k:Counter()for k in pairs}
    arena=dev.panel();wanted={n:g for n,g in arena.items()if g.skill=='detour'}
    require(len(wanted)==8 and all(set(rows)==set(arena) for rows in data.values()),'census')
    for n,g in sorted(wanted.items()):
        moves,d=graph(g);rem=solvers(g,moves)
        rows={k:trace(g,moves,d,rem,v[n])for k,v in data.items()}
        outcomes={k:x[0]for k,x in rows.items()};deltas={}
        for label,(left,right)in pairs.items():
            a,f=rows[left];b,h=rows[right]
            c=compare(data[left][n],data[right][n],a,b,f,h)
            deltas[label]=c;summary[label][c['kind']]+=1
            if c['on_first']:summary[label]['decisive_first']+=1
        if mode=='complete':
            require(all(prev['maps'][n]['outcomes'][k]==outcomes[k]for k in prev['maps'][n]['outcomes']),'reference')
            require(all(prev['maps'][n]['pairs'][k]==deltas[k]for k in prev['maps'][n]['pairs']),'reference pair')
            require([int(outcomes[str(i)]['won'])for i in range(10)]==joint['paths'][n],'outcome comparison')
        records[n]=dict(direct=g.direct,minimum=g.real,limit=g.limit,requirements=service.demands(g),outcomes=outcomes,pairs=deltas)
    result=dict(inputs=inputs,pairs=pairs,summary=summary,maps=records,
        scope='Offline dev E-0018. Before each stored command. Feasibility allows any legal continuation in the known environment, no hint to any policy. The 3x3 window differs from coordinate access. No intention inferred.',
        guarantee='Every reported boundary, initial state and divergence checked with both exact-state and parity-dominance solvers.')
    print(name(BASE),save(BASE/(mode+'.json'),result),summary,flush=True)
if __name__=='__main__':run(sys.argv[1])
