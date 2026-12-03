from itertools import combinations
from types import SimpleNamespace
import networkx as nx
import numpy as np
import torch
from data import RUNS,save
from tree import Belief,Conductance,Wilson,currents,layout,log_partition


def enumeration(q,a,b,w,source,target):
    total=0.;inc=np.zeros(len(a));first=np.zeros(len(a));examples=[]
    for selected in combinations(range(len(a)),q-1):
        graph=nx.Graph()
        graph.add_nodes_from(range(q))
        graph.add_edges_from((a[i],b[i],{"edge":i}) for i in selected)
        if not nx.is_tree(graph):continue
        weight=float(np.prod(w[list(selected)]))
        total+=weight;inc[list(selected)]+=weight
        path=nx.shortest_path(graph,source,target)
        first[graph.edges[path[0],path[1]]["edge"]]+=weight
        examples.append((list(selected),weight))
    return total,inc/total,first/total,examples


def main():
    out=RUNS/"MT00";out.mkdir(parents=True,exist_ok=False)
    findings=[]
    for q,aa,bb,ww in [(2,[0,0,0],[1,1,0],[2.,3.,15.]),(4,[0,0,1,1,2,2],[1,2,2,3,3,3],[2.,3.,5.,1.,7.,4.])]:
        a,b,w=map(np.asarray,(aa,bb,ww))
        z,inc,flow,trees=enumeration(q,a,b,w,0,q-1)
        s=torch.log(torch.from_numpy(w)).requires_grad_()
        val=log_partition(q,torch.from_numpy(a),torch.from_numpy(b),s)
        grad=torch.autograd.grad(val,s)[0].numpy()
        actual=currents(q,a,b,w,0,q-1)
        err=max(abs(np.log(z)-float(val.detach())),abs(grad-inc).max(),abs(actual-flow).max())
        assert err<1.e-10 and abs(inc.sum()-q+1)<1e-10
        pick=torch.tensor(trees[0][0],dtype=torch.long)
        v=log_partition(q,torch.from_numpy(a),torch.from_numpy(b),s)-s[pick].sum()
        g=torch.autograd.grad(v,s)[0].numpy()
        ref=inc.copy();ref[pick.numpy()]-=1
        assert abs(g-ref).max()<1e-10 and abs(float(v.detach())+np.log(trees[0][1]/z))<1e-10
        rng=np.random.default_rng(6500); est=np.zeros(len(w))
        gen=Wilson(q,a,b,w)
        for _ in range(5000):est[gen.draw(rng)]+=1
        assert abs(est/5000-inc).max()<.04
        findings.append(dict(q=q,Z=z,marginal=inc.tolist(),first=flow.tolist(),worst=err,Wilson=(est/5000).tolist()))
    assert findings[0]["Z"]==5. and 5*findings[0]["Z"]==25.
    empty=torch.zeros(0,dtype=torch.float64,requires_grad=True)
    assert float(log_partition(1,torch.tensor([],dtype=torch.long),torch.tensor([],dtype=torch.long),empty).exp().detach())==1.
    # A fully revealed nine-node tree with F, R and B at midpoints on its upper row.
    memory=(".F.R.","F####",".B...","R####",".....")
    f,state=layout(memory,11);assert state=="tree" and f.ncomp==1
    belief=Belief(f,Conductance(),True)
    for target,expected in [(0,3),(2,1),(3,1),(11,3)]:
        m,internal,_=belief.mass(1,target,(0,2),True)
        assert internal and m.argmax()==expected
    d,_=belief._distances(1)[0]
    assert min(d[f.stations[0]])==0 and min(d[f.stations[1]])==2 and f.labels[11]>=0
    cyc=(memory[0],"F#.##",*memory[2:]);assert layout(cyc,11)[1]=="cycle"
    split=(memory[0],"#####",*memory[2:]);assert layout(split,11)[1]=="disconnected"
    # Three labelled source exits, first two share physical move E. For these
    # hand-projected anchors path 0->1->2 is mandatory, 0->5 is a second branch.
    fake=SimpleNamespace(shape=(3,5),features=np.zeros((3,18),np.float32),door=np.array([3,4,10]),
        labels=np.array([0]*9+[1]*6),edge_a=np.array([0,0,0]),edge_b=np.array([1,1,1]),
        a=np.array([1,2,5]),b=np.array([9,9,9]),ncomp=2,inside=lambda pos:({0:0,1:1,2:2,5:1},{1:1,2:1,5:2}),
        stations=[np.array([5,6]),np.array([7])])
    belief=Belief(fake,Conductance(),True);belief.w=np.array([2.,3.,4.])
    m,_,_=belief.mass(0,9,(1,1),False)
    assert np.allclose(m,[0,5/9,4/9,0])
    d=np.arange(15,dtype=float);p=np.zeros(15,dtype=int);p[9]=5
    d1=d.copy();d1[[5,6,7]]=[1,1,2]
    d2=d.copy();d2[[5,6,7]]=[2,2,1]
    belief.distances=lambda pos:[(d1,p),(d2,p)]
    m0,_,k=belief.mass(0,9,(1,1),True)
    assert k==0 and np.allclose(m0,m)
    post,_,k=belief.mass(0,9,(1,2),True)
    assert k==1 and np.allclose(post,(2*m+[0,0,1,0])/3)
    fake.stations[0]=np.array([],int)
    _,_,k=belief.mass(0,9,(None,2),True)
    assert k==1
    save(out/"summary.json",dict(enumerations=findings,q1_Z=1,midpoint=True,cycle=True,disconnected=True,
        aggregated=m.tolist(),sensor_vote=post.tolist(),strict_joint=True,absent_station=True))


if __name__=="__main__":main()
