"""Independent enumeration of the source law, route acceptance and target standardization."""
from collections import deque
import itertools
import numpy as np
from run import save
from policy_impl import rule,standardized

DELTA=((1,0),(0,1),(-1,0),(0,-1),(1,1),(1,-1),(-1,-1),(-1,1))
def graph(board):
    h,w=board.shape
    roads={(x,y) for y in range(h) for x in range(w) if board[y,x]}
    return {p:[(p[0]+x,p[1]+y) for x,y in DELTA if (p[0]+x,p[1]+y) in roads and (p[0]+x,p[1]) in roads and (p[0],p[1]+y) in roads] for p in roads}
def bfs(g,s):
    dist={s:0};parent={s:None};q=deque([s])
    while q:
        p=q.popleft()
        for v in g[p]:
            if v not in parent:parent[v]=p;dist[v]=dist[p]+1;q.append(v)
    return dist,parent
def path(g,s,t):
    _,parent=bfs(g,s);route=[t]
    while route[-1]!=s:route.append(parent[route[-1]])
    return route[::-1]
def source_law(g,transpose):
    n=len(g);ans={v:0. for v in g}
    for u in g:
        dist,_=bfs(g,u)
        ids=sorted(dist,key=lambda v:(dist[v],v[::-1] if transpose else v))
        for a in ids:ans[a]+=.23/n/n
        for a in ids[n//2:]:ans[a]+=.77/n/(n-n//2)
    return ans
def referee(g,s,pts,typ,i,j):
    b=pts[0];labels=dict(zip(pts,typ))
    seq=[a for a in (i,j) if a];needed={typ[t] for t in seq}
    route=[s]
    for t in [*seq,0]:route+=path(g,route[-1],pts[t])[1:]
    total=len(route)-1;direct=len(path(g,s,b))-1
    bits=int(len(g)<=len(pts)+2)+2*int(direct<10)+4*int(b in route[:-1])
    attr=[direct,total]
    for t in (1,2):
        hit=[k for k,p in enumerate(route[1:],1) if labels.get(p)==t]
        first=hit[0] if hit else total
        low=((first if t in needed else total)+t-1)//t
        up=min(100,(direct-1)//t if t in needed else low+4)
        worst=max([v-u for u,v in zip(hit,[*hit[1:],total])]+[0])
        if low>up:bits|=8<<(t-1)
        if worst>100*t-1:bits|=32<<(t-1)
        attr.extend((low,up,worst))
    return bits,attr,route
def stock_mass(lo,d,step,needed,q):
    caps=[min(100,(d-1)//step)] if needed else [min(100,lo+j) for j in (4,12,30,85)]
    return np.mean([1/(cap-lo+1) if lo<=q<=cap else 0. for cap in caps])
def main():
    ranks=[];records=[];maxerr=0.
    layouts=[["."*12],[".....","..#..","...#.","....."],["......","...#..","..##..","......","......"]]
    for rows in layouts:
        board=np.array([[ch=="." for ch in row] for row in rows]);g=graph(board);points=sorted(g)
        ids=np.array([y*board.shape[1]+x for x,y in points]);true=source_law(g,False);wrong=source_law(g,True)
        a,_,_=rule(board,[ids[-1]],[0],ids,0)
        err=max(abs(x-true[p]) for x,p in zip(a,points));maxerr=max(err,maxerr,abs(a.sum()-1))
        ranks.append(dict(n=len(g),sum=float(a.sum()),max_error=err,axis_tie_diff=max(abs(true[p]-wrong[p]) for p in points),mass=a.tolist()))
    assert max(r["axis_tie_diff"] for r in ranks)>0
    cases=[(np.ones((1,16),bool),[15,4,6,10],[0,1,1,2]),(np.ones((1,16),bool),[12,14,3],[0,1,2]),
           (np.ones((1,121),bool),[120,20],[0,1]),(np.ones((1,120),bool),[119,20],[0,1]),
           (np.ones((1,12),bool),[11,10],[0,1]),(np.ones((1,12),bool),[11,2],[0,1]),
           (np.ones((2,2),bool),[3,1],[0,1])]
    junction=np.ones((4,14),bool);junction[1,3:9]=False;junction[2,5:7]=False
    cases.append((junction,[13,15,37,41],[0,1,1,2]))
    for number,(board,sites,types) in enumerate(cases):
        w=board.shape[1];pts=[(s%w,s//w) for s in sites];g=graph(board)
        _,flags,v=rule(board,sites,types,[0],0,True)
        for i,j in itertools.product(range(len(sites)),repeat=2):
            if (not i and j) or (i and j and types[i]==types[j]):continue
            bits,info,route=referee(g,(0,0),pts,types,i,j)
            assert int(flags[0,i,j])==bits and v[0,i,j].tolist()==info,(number,i,j,bits,int(flags[0,i,j]),info,v[0,i,j])
            records.append(dict(case=number,order=[i,j],flags=bits,attrs=info))
    assert any(z["flags"]&4 for z in records)
    assert next(z["flags"] for z in records if z["case"]==2 and z["order"]==[1,0])&32
    assert next(z["flags"] for z in records if z["case"]==3 and z["order"]==[1,0])==0
    stock={}
    for lo,need in ((10,True),(2,True),(11,False),(12,True)):
        vals=[stock_mass(lo,11,1,need,q) for q in range(1,101)]
        wanted=0. if lo==12 and need else 1.;assert abs(sum(vals)-wanted)<1e-8
        stock[str((lo,need))]=dict(sum=sum(vals),q10=vals[9],q12=vals[11],positive=int(sum(x>0 for x in vals)))
    old=np.array([[.4,.1,0],[.1,.4,0]])
    new=np.array([[.7,0,.1],[.2,0,0.]])
    fixed,missing=standardized(old,new)
    assert np.allclose(fixed.sum(0),old.sum(0)) and np.allclose(fixed[:,1],old[:,1]) and missing.tolist()==[False,True,False]
    restored,_=standardized(old,np.zeros_like(old));assert np.allclose(restored,old)
    assert maxerr<1e-8
    save("AM-Mr1-result.json",dict(rank=ranks,max_error=maxerr,accepted_and_rejected=records,stock=stock,fixed=fixed.tolist(),old=old.tolist(),new=new.tolist(),zero=restored.tolist()))
