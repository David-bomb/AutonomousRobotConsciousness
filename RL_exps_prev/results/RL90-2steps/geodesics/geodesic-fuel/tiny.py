"""Independent enumeration of every wall completion with all four observed distances."""
from collections import Counter,defaultdict,deque
from itertools import product
import random
from common import HERE,Observation,Move,MOVES,write
from search import strict,joint
from controller import equal_possible

D=[m.value for m in MOVES];INF=10000
def graph(grid):
    cells={(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c!='#'}
    return {p:[(i,(p[0]+dx,p[1]+dy)) for i,(dx,dy) in enumerate(D)
            if (p[0]+dx,p[1]+dy) in cells and (p[0]+dx,p[1]) in cells and (p[0],p[1]+dy) in cells] for p in cells}
def dist(graph,targets):
    q=deque(targets);result=dict.fromkeys(targets,0)
    while q:
        p=q.popleft()
        for _,v in graph[p]:
            if v not in result:result[v]=result[p]+1;q.append(v)
    return result

def board(i):
    rng=random.Random(78139017+i);w=6+i%2;h=6
    s=(2,2);p=(1,2);goal=(w-1 if i%3==0 else w-2,h-2)
    grid=[['#' if rng.random()<.24 or (i%3 and (x in (0,w-1) or y in (0,h-1))) else '.' for x in range(w)] for y in range(h)]
    loc=[(x,y) for x in range(w) for y in range(h) if grid[y][x]!='#' and (x,y) not in (s,p,goal)]
    if len(loc)<4:return None
    f1,f2,r1,r2=rng.sample(loc,4)
    for cell,char in ((s,'.'),(p,'.'),(goal,'B'),(f1,'F'),(f2,'F'),(r1,'R'),(r2,'R')):grid[cell[1]][cell[0]]=char
    candidate=[(x,y) for x in range(w) for y in range(h) if grid[y][x] in '.#' and
        min(max(abs(x-a),abs(y-b)) for a,b in (s,p))>1 and (i%3==0 or (x not in (0,w-1) and y not in (0,h-1)))]
    unknown=rng.sample(candidate,min(8,len(candidate)))
    for x,y in unknown:grid[y][x]='?'
    return grid,unknown,s,p,goal,[f1,f2],[r1,r2]

def run(n=85):
    counts=Counter();examples=[]
    for i in range(n):
        case=board(i)
        if case is None:continue
        grid,holes,s,p,goal,fs,rs=case;mem=tuple(''.join(row) for row in grid)
        local=tuple(''.join(row[s[0]-1:s[0]+2]) for row in grid[s[1]-1:s[1]+2]);completions=[];exact=defaultdict(set);equal=defaultdict(set)
        for filling in product('.#',repeat=len(holes)):
            for (x,y),symbol in zip(holes,filling):grid[y][x]=symbol
            g=graph(grid);f=dist(g,fs);r=dist(g,rs)
            gauges=(f.get(s,INF),r.get(s,INF),f.get(p,INF),r.get(p,INF))
            counts['full_maps']+=1
            if gauges[0]==INF:continue
            support={a for a,q in g[s] if f.get(q)==f[s]-1}
            completions.append((gauges,support))
            if INF not in gauges:
                exact[gauges]|=support;equal[gauges]|={a for a,q in g[s] if f.get(q)==f[s]}
        counts['visible_boards']+=1;counts['boards_allowing_open_boundary']+=i%3==0
        for readings,truth in exact.items():
            df,dr,of,orr=readings
            v=Observation(mem,local,s,goal[0]-s[0],goal[1]-s[1],df,dr,df,30,Move.EAST,True)
            result,witness=strict(v,(of,orr),100000,1)
            support={a for a,x in enumerate(result) if x[0]!=0}
            necessary=set().union(*(acts for z,acts in completions if z[0]==df and all(x>=y for x,y in zip(z[1:],readings[1:]))))
            assert not any(x[0]==2 for x in result) and support==necessary and truth<=support,(i,readings,truth,support,necessary,mem)
            limited,_=strict(v,(of,orr),0,1);assert truth<={a for a,x in enumerate(limited) if x[0]!=0}
            jr,paths,cert=joint(v,(of,orr),100000,1)
            exact_joint={a for a,x in enumerate(jr) if x[0]!=0}
            assert not any(x[0]==2 for x in jr) and exact_joint==truth,(i,readings,truth,exact_joint)
            for a in exact_joint:
                mask=cert[a];filled=[''.join((mem[y][x] if mem[y][x]!='?' else '.') if mask[y,x] else '#' for x in range(len(mem[y]))) for y in range(len(mem))]
                g=graph(filled);fc=dist(g,fs);rc=dist(g,rs)
                assert (fc[s],rc[s],fc[p],rc[p])==readings and a in {b for b,q in g[s] if fc.get(q)==df-1}
                assert len(paths[a])==df and paths[a][0]==a
                counts['explicit_joint_certificates']+=1
            limited_joint,_,_=joint(v,(of,orr),0,1)
            assert truth<={a for a,x in enumerate(limited_joint) if x[0]!=0}
            for a in equal[readings]:
                assert equal_possible(v,(of,orr),a);counts['equal_distance_cases_retained']+=1
            counts['gauge_tuples']+=1;counts['action_tests']+=8;counts['exact_union']+=len(truth)
            counts['eliminated']+=8-len(support);counts['unresolved_by_relaxation']+=len(support-truth)
            counts['budget_zero_unknown']+=int(sum(x[0]==2 for x in limited))
            if support!=truth and len(examples)<10:examples.append(dict(index=i,memory=mem,readings=readings,exact=sorted(truth),relaxed=sorted(support)))
    write(HERE/'tiny-audit.json',dict(counts=counts,examples=examples,seed=78139017));print('tiny',counts,flush=True)
if __name__=='__main__':run()
