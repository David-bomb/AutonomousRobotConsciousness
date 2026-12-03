"""V90-MATH-1. Finite endpoint draws, admission tests and physically realized tape outcomes."""
from collections import Counter, deque
from fractions import Fraction as Q
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OFFSETS=((1,0),(0,1),(-1,0),(0,-1),(1,1),(1,-1),(-1,-1),(-1,1))


def graph(cells):
    return {p:[(p[0]+x,p[1]+y) for x,y in OFFSETS if (p[0]+x,p[1]+y) in cells
               and (p[0]+x,p[1]) in cells and (p[0],p[1]+y) in cells] for p in cells}


def bfs(adj,s):
    pred={s:None}
    dist={s:0}
    q=deque([s])
    while q:
        p=q.popleft()
        for nxt in adj[p]:
            if nxt not in pred:
                pred[nxt]=p
                dist[nxt]=dist[p]+1
                q.append(nxt)
    return dist,pred


def path(adj,s,b):
    _,pred=bfs(adj,s)
    result=[b]
    while result[-1]!=s:result.append(pred[result[-1]])
    return result[::-1]


def ranks(adj):
    out={}
    for p in adj:
        ds,_=bfs(adj,p)
        assert len(ds)==len(adj)
        out[p]=sorted(ds,key=lambda c:(ds[c],c))
    return out


def p_start(sorted_rows,s):
    n=len(sorted_rows)
    top=sum(s in r[n//2:] for r in sorted_rows.values())
    return Q(23,100*n)+Q(77*top,100*n*(n-n//2))


def p_goal(order,b):
    n=len(order)
    return sum(max(Q(0),min(Q(95,100),Q(i+1,n))-max(Q(62,100),Q(i,n)))/Q(33,100)/(n-i)
               for i in range(order.index(b)+1))


def endpoints(adj):
    rr=ranks(adj)
    n=len(adj)
    full=Counter()
    for order in rr.values():
        for dests,branch in ((order,Q(23,100)),(order[n//2:],Q(77,100))):
            for s in dests:full[s]+=branch/n/len(dests)
    assert sum(full.values())==1 and all(full[s]==p_start(rr,s) for s in adj)
    # Equal-sized subintervals split both endpoints of U and all discontinuities of floor(nU).
    k_counts=Counter((2*j+1)//200 for j in range(62*n,95*n))
    tested=0
    for s,order in rr.items():
        b_dist=Counter()
        for k,count in k_counts.items():
            for b in order[k:]:b_dist[b]+=Q(count,33*n*(n-k))
        assert sum(b_dist.values())==1
        for b in order:
            assert b_dist[b]==p_goal(order,b)
            tested+=1
    return dict(n=n,endpoint_pairs=tested,start_masses={str(p):str(full[p]) for p in sorted(adj)})


def pmf(lower,upper=None):
    """Mass for an unobserved, uniformly drawn slack. Empty intervals contribute zero."""
    p=Counter()
    options=[(upper,Q(1))] if upper is not None else [(min(100,lower+s),Q(1,4)) for s in (4,12,30,85)]
    for hi,weight in options:
        for stock in range(lower,hi+1):p[stock]+=weight/(hi-lower+1)
    return p


def admission(tape,d,needed):
    if "B" in tape[:-1]:return False,"early_B"
    for char,k in (("F",1),("R",2)):
        times=[t for t,item in enumerate(tape,1) if item==char]
        t0=times[0] if times else len(tape)
        lo=(t0+k-1)//k if char in needed else (len(tape)+k-1)//k
        hi=min(100,(d-1)//k) if char in needed else min(100,lo+4)
        if lo>hi:return False,"interval_"+char
        if any(b-a>=100*k for a,b in zip(times,times[1:]+[len(tape)])):return False,"gap_"+char
    return True,"admitted"


def execute(tape,f,h):
    for i,c in enumerate(tape,1):
        f-=1
        if i%2==0:h-=1
        if c=="F":f=100
        elif c=="R":h=100
        if c=="B":return "SUCCESS",i
        if f<=0:return "EMPTY",i
        if h<=0:return "BROKEN",i
    raise ValueError("Missing B")


def tape(length,events):
    return "".join(events.get(t,"B" if t==length else ".") for t in range(1,length+1))


def check_stocks():
    cases=[]
    def case(name,events,d,needed,f,h,expected_gate,expected_status):
        acc,reason=admission(events,d,needed)
        status,n=execute(events,f,h)
        assert (acc,status)==(expected_gate,expected_status),(name,reason,status)
        cases.append(dict(name=name,gate=acc,reason=reason,status=status,steps=n))
    case("empty_needed_interval",tape(20,{10:"F"}),10,"F",15,10,False,"SUCCESS")
    case("B_before_intended_station",tape(14,{10:"B",11:"F"}),10,"F",11,10,False,"SUCCESS")
    for gap in (99,100,101):
        case(f"F_gap_{gap}",tape(20+gap,{20:"F"}),20+gap,"F",20,70,gap<100,
             "SUCCESS" if gap<=100 else "EMPTY")
    for first in (20,21):
        for gap in (199,200,201):
            events={first:"R",70:"F",140:"F",210:"F"}
            end=first+gap
            case(f"R_at_{first}_gap_{gap}",tape(end,events),180,"FR",70,(first+1)//2,gap<200,
                 "SUCCESS" if gap<=200-first%2 else "BROKEN")
    case("incidental_F_splits_gap",tape(121,{20:"F",70:"F"}),121,"F",20,70,True,"SUCCESS")
    for lower in (1,95,99,100,101):
        dist=pmf(lower)
        assert sum(dist.values())==int(lower<=100)
    assert pmf(95)[100]==Q(1,8) and pmf(99)[100]==Q(1,2)
    assert sum(pmf(4,4).values())==sum(pmf(4,31).values())==1
    return dict(cases=cases,missing_known_q=0,stock100_L95=str(pmf(95)[100]),stock100_L99=str(pmf(99)[100]))


if __name__=="__main__":
    cells={(x,1) for x in range(14)}|{(6,0),(6,2),(6,3)}
    out=dict(rank_test=endpoints(graph(cells)),stock_test=check_stocks())
    with (HERE/"V90-MATH-1.json").open("x",encoding="utf-8") as file:
        json.dump(out,file,indent=2)
    print(json.dumps(out))
