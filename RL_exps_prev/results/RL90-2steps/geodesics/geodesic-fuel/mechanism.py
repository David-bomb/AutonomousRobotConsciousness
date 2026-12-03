"""Reconstruct one actually counted old walk and the shorter public route it forces."""
from functools import lru_cache
from collections import Counter
from common import HERE,read,write,restore,MOVES
from tiny import graph,dist,INF

def paths(v,prior,a,limit=120):
    mem=v.memory;h=len(mem);w=len(mem[0]);s=v.position
    old=(s[0]-v.last_move.value[0],s[1]-v.last_move.value[1]) if v.moved else s
    fs=[(x,y) for y,r in enumerate(mem) for x,c in enumerate(r) if c=='F'];rs=[(x,y) for y,r in enumerate(mem) for x,c in enumerate(r) if c=='R']
    def board(unknown):return [''.join('#' if x in (0,w-1) or y in (0,h-1) or c=='#' or c=='?' and not unknown else '.' for x,c in enumerate(r)) for y,r in enumerate(mem)]
    opt=graph(board(True));known=graph(board(False));kS=dist(known,[s]);kP=dist(known,[old]);kF=dist(known,fs);kR=dist(known,rs)
    oS=dist(opt,[s]);oF=dist(opt,fs);df=v.fuel_distance;dr=v.repair_distance;of,orr=prior
    def neighbors(p,prev,rem):
        t=df-rem
        if oF.get(p,INF)>rem or oS.get(p,INF)>t or kS.get(p,INF)<t or kF.get(p,INF)<rem:return []
        if t+kR.get(p,INF)<dr or of is not None and abs(of-rem)>kP.get(p,INF):return []
        if orr is not None and p==old and kR.get(p,INF)<orr:return []
        return [(d,j) for d,j in opt[p] if j!=prev]
    @lru_cache(None)
    def can(p,prev,rem):return p in fs if rem==0 else any(can(j,p,rem-1) for _,j in neighbors(p,prev,rem))
    first=dict(known[s])[a];assert can(first,s,df-1);results=[]
    def visit(route,rem):
        if len(results)>=limit:return
        if not rem:results.append(route);return
        p=route[-1]
        for _,j in neighbors(p,route[-2],rem):
            if can(j,p,rem-1):visit(route+[j],rem-1)
    visit([s,first],df-1)
    for route in results:
        vertices=set(route);corners=set()
        for (x,y),(xx,yy) in zip(route,route[1:]):
            if x!=xx and y!=yy:corners.update([(x,yy),(xx,y)])
        goal=(s[0]+v.dx,s[1]+v.dy);required=vertices|corners|{goal}
        def gauges(mask):
            b=[''.join('.' if (x,y) in mask or c not in '#?' else '#' for x,c in enumerate(r)) for y,r in enumerate(mem)]
            gg=graph(b);f=dist(gg,fs);r=dist(gg,rs)
            return [f.get(s,INF),r.get(s,INF),f.get(old,INF),r.get(old,INF)]
        target=[df,dr,of,orr];partial=gauges(vertices|{goal});forced=gauges(required)
        short=[i for i,(d,t) in enumerate(zip(forced,target)) if t is not None and d<t]
        duplicated=len(route)!=len(vertices);assert short or duplicated
        side_only=[i for i in short if partial[i]>=target[i]]
        yield dict(path=route,unknown_side_cells=sorted(p for p in corners-vertices if mem[p[1]][p[0]]=='?'),
            observations=target,gauges_without_sides=partial,forced_gauges=forced,shortened=short,side_dependent=side_only,repeated=duplicated)

def main():
    survey=read(HERE/'survey-first148.json');results=[];counts=Counter();archive={}
    for row in survey['rows']:
        rejected=set(row['base'])-set(row['strict'])
        if not rejected:continue
        if row['name'] not in archive:archive[row['name']]={x['step']:x for x in read(HERE/'train'/(row['name']+'.json'))['states']}
        state=archive[row['name']][row['step']];v=restore(state['view'])
        for a in sorted(rejected):
            examples=list(paths(v,tuple(state['previous']),a));best=max(examples,key=lambda z:(bool(z['side_dependent']),not z['repeated'],bool(z['shortened'])))
            counts['directions']+=1;counts['side_dependent_example']+=bool(best['side_dependent']);counts['repeated_example']+=best['repeated']
            results.append(dict(name=row['name'],geometry=row['geometry'],step=row['step'],action=a,true=row['true'],wave9=row['wave9'],example=best))
    write(HERE/'mechanism.json',dict(counts=counts,results=results));print('mechanisms',counts,flush=True)
if __name__=='__main__':main()
