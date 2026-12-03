"""Independent enumeration of the placement mechanism on named artificial grids."""
from itertools import combinations
from functools import lru_cache
import importlib.util
import math
import numpy as np
from run import R,save,sha
from policy_impl import analyze,recovered

def load_generator():
    path=R/"results/E-0018/data/generate.py"
    spec=importlib.util.spec_from_file_location("training_law_source",path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m,sha(path)

def far_distribution(order):
    n=len(order);out=dict.fromkeys(order,0.)
    cuts=sorted({.62,.95,*[i/n for i in range(n) if .62<i/n<.95]})
    for left,right in zip(cuts,cuts[1:]):
        options=order[int(n*(left+right)/2):]
        for q in options:out[q]+=(right-left)/(.33*len(options))
    assert abs(sum(out.values())-1)<1e-12
    return out

def reference(gen,grid,s,b,fs,rs):
    roads={(x,y) for y,row in enumerate(grid) for x,v in enumerate(row) if v=="."}
    adj=gen.graph(roads);dist,pred=gen.distances(adj,s);path=gen.route(pred,b);d=len(path)-1
    marks=[b,*fs,*rs];kinds=[0]+[1]*len(fs)+[2]*len(rs)
    pb=far_distribution(sorted(roads,key=lambda p:(dist[p],p)))[b]
    intervals=[(.14,.66),(.12,.35),(.44,.67)]
    rejected=[]
    @lru_cache(None)
    def walk(origin):
        dest={origin:.34}
        def go(p,depth,mass):
            if depth:dest[p]=dest.get(p,0)+.66*mass/5
            if depth<5:
                for q in adj[p]:go(q,depth+1,mass/len(adj[p]))
        go(origin,0,1.);assert abs(sum(dest.values())-1)<1e-10
        return dest
    def visit(phase,occ):
        lo,hi=intervals[phase]
        cuts=sorted({lo,hi,*[(j+.5)/d for j in range(d) if lo<(j+.5)/d<hi]})
        mass={}
        for left,right in zip(cuts,cuts[1:]):
            o=path[max(1,min(d-1,round(d*(left+right)/2)))]
            for q,v in walk(o).items():
                t=o if q in occ else q
                amount=v*(right-left)/(hi-lo)
                if t in occ:rejected.append(amount)
                else:mass[t]=mass.get(t,0)+amount
        return mass
    nf,nr=len(fs),len(rs);pf=.63 if nf else 0;pr=.63 if nr else 0
    def filler(selected):
        occupied=set(selected)|{s,b};u=nf-len(set(selected)&set(fs));v=nr-len(set(selected)&set(rs))
        remaining=len(roads)-len(occupied)
        return 1/(math.comb(remaining,u)*math.comb(remaining-u,v))
    m=len(marks);joints=np.zeros((m,m))
    joints[0,0]=(1-pf)*(1-pr)*filler([])
    single=visit(0,{s,b});first=visit(1,{s,b})
    for i,site in enumerate(marks[1:],1):
        ptype=pf*(1-pr) if kinds[i]==1 else pr*(1-pf)
        joints[i,0]=ptype*single.get(site,0)*filler([site])
        second=visit(2,{s,b,site})
        for j,t in enumerate(marks[1:],1):
            if kinds[i]!=kinds[j]:
                joints[i,j]=.5*pf*pr*first.get(site,0)*second.get(t,0)*filler([site,t])
    return pb,joints,dist[b],sum(rejected),path

def main():
    gen,source=load_generator();records=[];largest=0.;example=None
    configs=[(["."*15],(0,0),(14,0),[],[]),(["."*15],(0,0),(14,0),[(6,0)],[]),
             (["."*16],(0,0),(15,0),[(4,0),(6,0)],[]),
             (["."*15],(0,0),(14,0),[(3,0),(6,0)],[(7,0),(10,0)]),
             (["...............","..###.#####....","..............."],(0,1),(14,1),[(4,0),(6,2)],[(8,2)]),
             (["..............."]*3,(0,1),(14,2),[(5,1)],[(9,1)])]
    for grid,s,b,fs,rs in configs:
        board=np.array([list(r) for r in grid])=="."
        h,w=board.shape;idx=lambda loc:loc[1]*w+loc[0]
        sites=np.array(list(map(idx,[b,*fs,*rs])),np.int32)
        kinds=np.array([0]+[1]*len(fs)+[2]*len(rs),np.int32)
        post,facts,_,_=analyze(board,idx(s),sites,kinds,[idx(s)])
        pb,tab,dist,reject,path=reference(gen,grid,s,b,fs,rs)
        estimated=math.exp(facts[0,1])*post[0]
        delta=max(float(np.abs(tab-estimated).max()),abs(pb-facts[0,0]),abs(math.log(tab.sum())-facts[0,1]),float(np.abs(tab/tab.sum()-post[0]).max()))
        assert delta<1e-8 and int(facts[0,4])==dist
        largest=max(largest,delta)
        rec=dict(grid=grid,start=s,goal=b,F=fs,R=rs,pB=pb,log_station=math.log(tab.sum()),direct=path,rejection_terms=reject,
                 positive_orders=int((tab>0).sum()),raw_assignment_masses=tab.tolist(),sum_assignment_mass=float(tab.sum()),posterior=(tab/tab.sum()).tolist(),error=delta)
        records.append(rec)
        if fs and rs and reject>0 and (tab[1:,1:]>0).sum()>=2:example=rec
    assert example is not None
    # Compare every possible far-B cell with exact integration, including lexicographic ties in a rectangular room.
    grid=["."*12]*3;board=np.ones((3,12),np.uint8);s=(1,1);pos=13
    graph=gen.graph({(x,y) for y in range(3) for x in range(12)});ds,_=gen.distances(graph,s)
    ideal=far_distribution(sorted(graph,key=lambda p:(ds[p],p)));total=0.
    for b in graph:
        if b==s:continue
        pl=analyze(board,pos,np.array([b[1]*12+b[0]],np.int32),np.array([0],np.int32),[pos])
        val=pl[1][0,0];assert abs(val-ideal[b])<1e-10;total+=val
    assert abs(total-1)<1e-10
    square=np.ones((4,4),np.uint8);types=np.array([0],np.int32)
    graph=gen.graph({(x,y) for x in range(4) for y in range(4)});ds,_=gen.distances(graph,(0,0))
    expected=far_distribution(sorted(graph,key=lambda p:(ds[p],p)))
    row_order=far_distribution(sorted(graph,key=lambda p:(ds[p],p[1],p[0])))
    diff=[p for p in graph if abs(row_order[p]-expected[p])>1e-6 and ds[p]==3]
    assert diff
    raw=left=0.;last=None
    for (x,y) in graph:
        if x==y==0:continue
        law=analyze(square,0,np.array([4*y+x],np.int32),types,[0]);val=law[1][0,0];d=law[1][0,4]
        assert abs(val-expected[(x,y)])<1e-10
        raw+=val;left+=val*(d>=10)
        if x==y==3:
            z=recovered("full",[law],np.zeros(1),types)
            assert val>0 and z["positive"]==0 and z["fallback"]
            last=dict(raw_B=val,d=int(d),full_weight=0.,uniform_fallback=True)
    assert abs(raw-1)<1e-10 and left==0 and last
    slots=tuple(range(7));assignments=[(f,r) for f in combinations(slots,2) for r in combinations([q for q in slots if q not in f],2)]
    assert len(set(assignments))==math.comb(7,2)*math.comb(5,2)
    save("PL-M-result.json",dict(cases=records,example=example,max_absolute_error=largest,far_B_sum=total,
         square=dict(raw_sum=raw,after_min_distance=left,last=last,tie=dict(point=diff[0],x_first=expected[diff[0]],y_first=row_order[diff[0]])),
         far_rank_cells=35,fill_assignments=len(assignments),generator_sha256=source))
