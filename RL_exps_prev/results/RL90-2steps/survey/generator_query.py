"""Refine one exact shared-gauge query with necessary constraints on generator families."""
from generator_bounds import WALL,UNKNOWN,infer,stamps
from joint_constraints import BoundedDistances,NEG,POS

def variables(problem,conditions):
    refs={n:args for n,_,args in problem.defs}
    used=set();queue=list(conditions)
    while queue:
        n=abs(queue.pop())
        if n==1 or n in used:continue
        used.add(n);queue.extend(refs.get(n,()))
    return used

def local_constraints(b,kind,used):
    if kind=="tree":return []
    g=b.literal;w,h=b.w,b.h;clauses=[]
    def clause(args):return b.combine(False,args)
    if kind=="rooms":
        for core,corners in stamps(w,h):
            if not any(g[i] in used for i in core):continue
            indicator=g[corners[0]]
            for j in corners[1:]:clauses.append(clause([-g[j],indicator]))
            for j in core:clauses.append(clause([-indicator,g[j]]))
    else:
        for y in range(2,h-1,2):
            for x in range(2,w-1,2):
                p=y*w+x;cross=(p,p-1,p+1,p-w,p+w)
                if g[p]==NEG or not any(g[i] in used for i in cross):continue
                horiz=b.combine(True,(g[p-1],g[p+1]))
                vert=b.combine(True,(g[p-w],g[p+w]))
                clauses.append(clause((-g[p],horiz,vert)))
    return clauses

def spanning_cuts(b,layout,used,pure):
    w,h=b.w,b.h;g=b.literal
    nodes=[y*w+x for y in range(1,h-1,2) for x in range(1,w-1,2)]
    groups={v:v for v in nodes};forest={v:[] for v in nodes};maybe={v:[] for v in nodes}
    def root(x):
        while groups[x]!=x:groups[x]=groups[groups[x]];x=groups[x]
        return x
    edges=[];cuts=[]
    for x in nodes:
        for y in (x+2,x+2*w):
            if y not in groups or (y==x+2 and y//w!=x//w):continue
            p=(x+y)//2;v=g[p];edges.append((x,y,v))
            if v!=NEG and (layout[p]!=WALL or v not in used):
                maybe[x].append(y);maybe[y].append(x)
            if not pure or layout[p]==WALL:continue
            first,second=root(x),root(y)
            if first!=second:
                groups[first]=second;forest[x].append((y,v));forest[y].append((x,v))
            else:
                parent={x:None};todo=[x]
                for u in todo:
                    if u==y:break
                    for z,door in forest[u]:
                        if z not in parent:parent[z]=(u,door);todo.append(z)
                cycle=[-v];u=y
                while parent[u] is not None:
                    u,door=parent[u];cycle.append(-door)
                cuts.append(b.combine(False,cycle))
    seen=set()
    for x in nodes:
        if x in seen:continue
        component={x};queue=[x]
        for u in queue:
            for y in maybe[u]:
                if y not in component:component.add(y);queue.append(y)
        seen.update(component)
        if len(component)<len(nodes):
            crossing=[v for a,c,v in edges if (a in component)!=(c in component)]
            cuts.append(b.combine(False,crossing))
    return cuts

def query(memory,w,h,p,prev,goal,fd,rd,pf,pr,q,k,family,budget=1000000):
    forced=infer(memory,w,h,goal,family)
    if forced is None:return "unsat",None,dict(excluded_family=True)
    b=BoundedDistances(forced,w,h,goal)
    cond=[b.exact(p,"F",fd),b.exact(p,"R",rd),b.within(q,"F",k)]
    for kind,d in (("F",pf),("R",pr)):
        if d>=0:cond.append(b.exact(prev,kind,d))
    used=variables(b,cond);cond+=local_constraints(b,family,used)
    witness=None;iterations=0;cut_count=0;size=0
    for i in range(4):
        result,witness,size=b.compiled(cond,budget)
        if result!="sat":break
        cuts=spanning_cuts(b,witness,variables(b,cond),family=="tree")
        if not cuts:break
        if i==3:
            result="unknown";witness=None;break
        cond.extend(cuts);cut_count+=len(cuts);iterations+=1
    return result,witness,dict(forced=len([1 for x,y in zip(memory,forced) if x==UNKNOWN and y!=UNKNOWN]),
                               variables=size,cuts=cut_count,iterations=iterations)
