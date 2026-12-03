"""Independent edge-subset enumeration for cost and the physical P-to-T path."""
import itertools
import json
import traceback
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from policy_impl import HERE,MOVES,np
from steiner import Grid,first_steps

def enumerate_trees(n,edges,p,t,required):
    best=float("inf");starts=set()
    for bits in range(1<<len(edges)):
        graph=[[] for _ in range(n)];cost=0;number=0
        for i,(a,b,price) in enumerate(edges):
            if bits&(1<<i):
                graph[a].append(b);graph[b].append(a);cost+=price;number+=1
        if cost>best:continue
        parent={p:None};queue=[p]
        for a in queue:
            for b in graph[a]:
                if b not in parent:parent[b]=a;queue.append(b)
        if not set(required)<=set(parent) or len(parent)!=number+1:continue
        q=t
        while parent[q]!=p:q=parent[q]
        if cost<best:best=cost;starts.clear()
        starts.add(q)
    return (None if not np.isfinite(best) else best),starts

def compare(n,edges,p,t,l):
    arr=np.zeros((n,n))
    for a,b,w in edges:arr[a,b]=arr[b,a]=w
    d=dijkstra(csr_matrix(arr),directed=False)
    q=np.flatnonzero(arr[p])
    one,three,cost,meet=first_steps(d[p],d[t],d[l],d[q],arr[p,q],p,t)
    pair,expected_i=enumerate_trees(n,edges,p,t,[p,t])
    joint,expected_s=enumerate_trees(n,edges,p,t,[p,t,l])
    assert set(q[one])==expected_i
    assert cost==joint and set(q[three])==(expected_i if joint is None else expected_s)
    return dict(pair=pair,joint=cost,I=q[one].tolist(),S=q[three].tolist(),meeting=meet)

def main():
    out=HERE/"runs/LS00";out.mkdir(parents=True,exist_ok=False)
    try:
        cases=feasible=0
        all_edges=list(itertools.combinations(range(4),2))
        for weights in ((1,1,1,1,1,1),(3,2,6,4,3,1)):
            for bits in range(64):
                edges=[(*ab,w) for i,(ab,w) in enumerate(zip(all_edges,weights)) if bits&(1<<i)]
                for p,t,l in itertools.permutations(range(4),3):
                    ans=compare(4,edges,p,t,l);cases+=1;feasible+=ans["joint"] is not None
        switch=compare(4,[(0,1,2),(1,3,2),(0,2,2),(2,3,3)],0,3,2)
        assert switch["I"]==[1] and switch["S"]==[2]
        branch=compare(3,[(0,1,1),(0,2,1)],0,1,2);assert branch["S"]==[1]
        # Rectangle perimeter: P at (1,2), T at (5,2), F at (3,4).
        ring=("#######","#.....#","#.###B#","#.###.#","#..F..#","#######")
        f=Grid(ring,19,False);mask,l,price,_=f.proposals(15,19)
        assert np.flatnonzero(mask[0]).tolist()==[0] and np.flatnonzero(mask[1]).tolist()==[2] and price==80
        room=Grid(("..","FB"),3,False);m,_,_,_=room.proposals(0,3)
        assert m[0].sum()==1 and m[1].sum()==2 and m[1][2]
        for side,expected,cost in ((".",True,10),("#",False,0),("?",True,12)):
            g=Grid(("..",side+"F"),1,False)
            assert (g.end[0,5]==3)==expected and int(g.price[0,5])==cost
        g=Grid((".B",),1,False);m,l,c,_=g.proposals(0,1)
        assert np.array_equal(*m) and l is None and c is None
        assert not g.proposals(1,1)[0].any()
        assert not Grid((".#B",),2,False).proposals(0,2)[0].any()
        many=Grid(("R.F","FRB"),5,False);before=many.extra(1,5)
        many.sites=many.sites[::-1];assert many.extra(1,5)==before
        record=dict(cases=cases,connected=feasible,switch=switch,branch=branch,ring=dict(I="NORTH",S="SOUTH",cost=price),
                   room=dict(I=np.flatnonzero(room.proposals(0,3)[0][0]).tolist(),S=np.flatnonzero(room.proposals(0,3)[0][1]).tolist()),
                   diagonals=True,missing=True,duplicate=True,order=True)
        (out/"summary.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
        print(record)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
if __name__=="__main__":main()
