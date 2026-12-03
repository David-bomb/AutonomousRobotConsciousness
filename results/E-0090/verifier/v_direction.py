"""V90-DIR-1. Equal public roots and a change of physical command towards the same F."""
from collections import Counter
from fractions import Fraction as Q
import json
from v_math import HERE,graph,ranks,bfs,path,p_start,p_goal,admission

START=(1,6)
GOAL=(11,6)
FUEL=(7,2)


def geometry(upper):
    a,j,x,b=1,5,7,11
    cells={(col,y) for col in range(a,j+1) for y in (5,7)}
    cells.update((col,6) for col in (a,j,6,x,b))
    cells.update((x,y) for y in range(2,7))
    cells.remove((3,7 if upper else 5))
    if upper:cells.update((col,7) for col in range(x,b+1))
    else:cells.update((col,6) for col in range(x,b+1))
    return cells


def seeded(adj,direct):
    d=len(direct)-1
    mass=Q(0)
    for j in range(1,d):
        length=max(Q(0),min(Q(66,100),Q(2*j+1,2*d))-max(Q(14,100),Q(2*j-1,2*d)))
        if not length:continue
        o=direct[j]
        frontier={o:Q(1)}
        accept=Q(34,100)*int(o==FUEL)
        for _ in range(5):
            step=Counter()
            for v,w in frontier.items():
                for nxt in adj[v]:
                    step[nxt]+=w/len(adj[v])
            frontier=step
            for v,w in step.items():
                placed=o if v in (START,GOAL) else v
                if placed==FUEL:accept+=Q(66,500)*w
        mass+=length/Q(52,100)*accept
    return mass


def evaluate(cells):
    adj=graph(cells);rr=ranks(adj)
    direct=path(adj,START,GOAL)
    d=len(direct)-1
    df,_=bfs(adj,FUEL)
    first=[p for p in adj[START] if df[p]==df[START]-1]
    assert len(first)==1
    intended=path(adj,START,FUEL)+path(adj,FUEL,GOAL)[1:]
    events="".join("F" if p==FUEL else "B" if p==GOAL else "." for p in intended[1:])
    ok,reason=admission(events,d,"F")
    assigned=Q(63,100)*seeded(adj,direct)
    possible=Q(37,100*(len(adj)-2))
    return dict(n=len(adj),first=first[0],distance_B=d,distance_F=df[START],A=p_start(rr,START),B=p_goal(rr[START],GOAL),
                required_F=assigned,incidental_F=possible,admitted=ok,reason=reason)


def writeable(r):
    if isinstance(r,Q):return str(r)
    if isinstance(r,dict):return {k:writeable(v) for k,v in r.items()}
    if isinstance(r,(tuple,list)):return [writeable(v) for v in r]
    return r


def compare(pair,odds):
    world_weights=[Q(1),odds]
    old=[[w*r["A"]*r["B"]*r[k] for k in ("incidental_F","required_F")] for w,r in zip(world_weights,pair,strict=True)]
    new=[[b,f*int(r["admitted"])] for (b,f),r in zip(old,pair,strict=True)]
    def norm(a):
        total=sum(sum(row) for row in a)
        return [[v/total for v in rr] for rr in a]
    old,new=norm(old),norm(new)
    old_cols=list(map(sum,zip(*old)));new_cols=list(map(sum,zip(*new)))
    fixed=[[old_cols[j]*v/new_cols[j] for j,v in enumerate(row)] for row in new]
    assert list(map(sum,zip(*fixed)))==old_cols
    return dict(prior_down_over_up=odds,address_columns_B_F=old_cols,
                old_joint=old,free_joint=new,fixed_joint=fixed,
                north_toward_F_before=old[0][1]/old_cols[1],north_toward_F_after=fixed[0][1]/old_cols[1])


if __name__=="__main__":
    cells=[geometry(v) for v in (True,False)]
    window=lambda c:[[int((START[0]+x,START[1]+y) in c) for x in (-1,0,1)] for y in (-1,0,1)]
    assert window(cells[0])==window(cells[1])
    pair=list(map(evaluate,cells));u,l=pair
    assert [r["distance_F"] for r in pair]==[12,12] and [r["distance_B"] for r in pair]==[14,12]
    assert u["admitted"] and not l["admitted"] and l["reason"]=="interval_F"
    assert [r["first"] for r in pair]==[(1,5),(1,7)]
    joint=[r["A"]*r["B"]*r["required_F"] for r in pair]
    assert min(joint)>0
    controlled=compare(pair,2*joint[0]/joint[1])
    assert controlled["north_toward_F_before"]==Q(1,3) and controlled["north_toward_F_after"]==1
    report=writeable(dict(public=dict(position=START,goal=GOAL,F=FUEL,F_distance=12,R_distance=None,window=window(cells[0])),
                          worlds=pair,equal_prior=compare(pair,Q(1)),constructed=controlled))
    with (HERE/"V90-DIR-1.json").open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2)
    print(json.dumps({k:report[k] for k in ("worlds","equal_prior","constructed")}))
