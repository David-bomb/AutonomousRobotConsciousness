"""Exact bounded distance queries sharing one hidden layout across every measured gauge."""
from collections import deque
from functools import lru_cache
from pathlib import Path
import sys

MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
NEG=-1
POS=1

def solver_library():
    local=Path(__file__).resolve().parents[1]/"work/sat-libs"
    if local.is_dir() and str(local) not in sys.path:sys.path.insert(0,str(local))
    import z3
    return z3

class BoundedDistances:
    def __init__(self,raw,w,h,goal,hard=True):
        self.w,self.h=w,h;self.cells=bytearray(raw);self.cells[goal]=ord("B")
        self.literal=[];self.edges=[[] for _ in raw];self.names={};self.defs=[]
        self.unique={};self.next=2;self.memo={}
        for y in range(h):
            for x in range(w):
                p=y*w+x;c=self.cells[p]
                if hard and (x in (0,w-1) or y in (0,h-1)):
                    assert c in b"#?";self.cells[p]=ord("#")
                elif hard and x%2 and y%2:
                    assert c!=ord("#")
                    if c==ord("?"):self.cells[p]=ord(".")
                c=self.cells[p]
                if c==ord("?"):
                    self.names[p]=self.next;self.literal.append(self.next);self.next+=1
                else:self.literal.append(NEG if c==ord("#") else POS)
        for p,v in enumerate(self.literal):
            if v==NEG:continue
            x,y=p%w,p//w
            for dx,dy in MOVES:
                xx,yy=x+dx,y+dy
                if not(0<=xx<w and 0<=yy<h):continue
                q=yy*w+xx
                cells=(p,q,y*w+xx,yy*w+x)
                gate=self.combine(True,[self.literal[i] for i in cells])
                if gate!=NEG:self.edges[p].append((q,gate))
        self.fields={}
        for kind in ("F","R"):
            sites=[i for i,c in enumerate(self.cells) if c==ord(kind)]
            self.fields[kind]=(self.distances(sites,False),self.distances(sites,True))

    def combine(self,is_and,args):
        ident=POS if is_and else NEG
        values=set(args)
        if -ident in values or any(-x in values for x in values):return -ident
        values.discard(ident)
        if not values:return ident
        if len(values)==1:return values.pop()
        key=(is_and,tuple(sorted(values)))
        if key not in self.unique:
            self.unique[key]=self.next;self.defs.append((self.next,*key));self.next+=1
        return self.unique[key]

    def distances(self,sites,known):
        dist=[100000]*len(self.cells);queue=deque(sites)
        for p in sites:dist[p]=0
        while queue:
            p=queue.popleft()
            for q,gate in self.edges[p]:
                if dist[q]>dist[p]+1 and (not known or gate==POS):
                    dist[q]=dist[p]+1;queue.append(q)
        return dist

    def within(self,p,kind,k):
        lower,upper=self.fields[kind]
        if lower[p]>k:return NEG
        if upper[p]<=k:return POS
        key=p,kind,k
        if key not in self.memo:
            terms=[]
            for q,edge in self.edges[p]:
                if lower[q]>=k:continue
                rest=self.within(q,kind,k-1)
                terms.append(self.combine(True,(edge,rest)))
            self.memo[key]=self.combine(False,terms)
        return self.memo[key]

    def exact(self,p,kind,d):
        return self.combine(True,[self.within(p,kind,d),-self.within(p,kind,d-1)])

    def compiled(self,source,budget):
        z3=solver_library();model=z3.Tactic("sat").solver()
        model.set(rlimit=budget,random_seed=0)
        lookup={i:(gate,args) for i,gate,args in self.defs}
        used=set();stack=list(source)
        while stack:
            n=abs(stack.pop())
            if n==1 or n in used:continue
            used.add(n)
            if n in lookup:stack.extend(lookup[n][1])
        def expr(n):
            if n==1:return "true"
            if n==-1:return "false"
            return "v"+str(n) if n>0 else "(not v"+str(-n)+")"
        lines=[f"(declare-const v{n} Bool)" for n in sorted(used)]
        for n,gate,args in self.defs:
            if n in used:
                op="and" if gate else "or"
                lines.append(f"(assert (= v{n} ({op} {' '.join(map(expr,args))})))")
        lines.extend(f"(assert {expr(n)})" for n in source)
        model.from_string("\n".join(lines))
        result=model.check()
        if result==z3.unsat:return "unsat",None,len(used)
        if result!=z3.sat:return "unknown",None,len(used)
        assignment=model.model();layout=self.cells.copy()
        for pos,n in self.names.items():
            open_=n in used and z3.is_true(assignment.eval(z3.Bool("v"+str(n)),model_completion=True))
            layout[pos]=ord(".") if open_ else ord("#")
        return "sat",bytes(layout),len(used)

def query(raw,w,h,p,prev,goal,fd,rd,pf,pr,q,limit,all_gauges=True,budget=100000,hard=True):
    problem=BoundedDistances(raw,w,h,goal,hard)
    clauses=[problem.exact(p,"F",fd)]
    if all_gauges:
        clauses.append(problem.exact(p,"R",rd))
        for kind,d in (("F",pf),("R",pr)):
            if d>=0:clauses.append(problem.exact(prev,kind,d))
    clauses.append(problem.within(q,"F",limit))
    return problem.compiled(clauses,budget)
