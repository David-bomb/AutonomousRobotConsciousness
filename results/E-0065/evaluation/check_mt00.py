"""Compare the E65 production normalizer, physical exit currents and first moves with enumeration."""
from collections import Counter,deque
from hashlib import sha256
from itertools import product
import json
from math import exp,log
from pathlib import Path
import sys
import numpy as np
import torch

from exact_trees import enumerate_trees,cofactor

HERE=Path(__file__).resolve().parent
BR=HERE.parent
sys.path.insert(0,str(BR))
import tree


def exit_on_path(n,edges,chosen,components,s,t):
    source=components.index(s)
    target=components.index(t)
    adj=[[] for _ in range(n)]
    for i in chosen:
        u,v,_=edges[i]
        adj[u].append((v,i))
        adj[v].append((u,i))
    todo=deque([(source,None)])
    seen={source}
    while todo:
        node,exit_edge=todo.popleft()
        if node==target:
            return exit_edge
        for nxt,i in adj[node]:
            if nxt not in seen:
                seen.add(nxt)
                edge=i if exit_edge is None and components[nxt]!=s else exit_edge
                todo.append((nxt,edge))
    raise AssertionError("Spanning path absent")


def check_assignment(n,edges,mask,stats):
    req=[i for i,v in enumerate(mask) if v==1]
    ban=[i for i,v in enumerate(mask) if v==2]
    trees=list(enumerate_trees(n,edges,req,ban))
    z=sum(weight for _,weight in trees)
    assert cofactor(n,edges,req,ban)==z
    stats["assignments"]+=1
    if not z:
        stats["zero_mass"]+=1
        return
    roots=list(range(n))
    fixed_weight=1
    for i in req:
        u,v,w=edges[i]
        a,b=roots[u],roots[v]
        roots=[a if k==b else k for k in roots]
        fixed_weight*=w
    labels={k:i for i,k in enumerate(sorted(set(roots)))}
    comp=[labels[k] for k in roots]
    q=len(labels)
    opt=[i for i,(u,v,_) in enumerate(edges) if i not in ban and comp[u]!=comp[v]]
    aa=np.array([comp[edges[i][0]] for i in opt],int)
    bb=np.array([comp[edges[i][1]] for i in opt],int)
    ww=np.array([edges[i][2] for i in opt],float)
    s=torch.tensor(np.log(ww),dtype=torch.float64,requires_grad=True)
    value=tree.log_partition(q,torch.LongTensor(aa),torch.LongTensor(bb),s)
    assert abs(float(value.detach())-log(z/fixed_weight))<1e-10
    value.backward()
    exact=[sum(w for chosen,w in trees if i in chosen)/z for i in opt]
    assert np.allclose(exact,s.grad.numpy(),rtol=0,atol=1e-10) and abs(sum(exact)-(q-1))<1e-10
    stats["positive_mass"]+=1
    stats["optional_marginals"]+=len(exact)
    for source,target in product(range(q),repeat=2):
        if source==target:
            continue
        mass=Counter()
        for chosen,w in trees:
            mass[exit_on_path(n,edges,chosen,comp,source,target)]+=w
        actual=tree.currents(q,aa,bb,ww,source,target)
        assert np.allclose(actual,[mass[i]/z for i in opt],rtol=0,atol=1e-10)
        stats["ordered_current_pairs"]+=1


def physical():
    memory=("#####","#.?B#","#.#.#","#.#.#","#F#.#","#A#.#","#.#R#","#.#.#","#.#.#","#.?.#","#####")
    w=5
    goal=1*w+3
    f,state=tree.layout(memory,goal)
    assert state=="tree" and f.ncomp==2 and f.door.tolist()==[7,47]
    def model(_):
        return torch.tensor([log(2),log(3)],dtype=torch.float64)
    b=tree.Belief(f,model,False)
    source=5*w+1
    target=6*w+3
    got=b.mass(source,target,(1,99),False)
    assert np.allclose(got[0],[.4,0,.6,0],atol=1e-10)
    own=b.mass(source,4*w+1,(1,99),False)
    assert own[1] and own[0].tolist()==[1,0,0,0]
    from_mid=b.mass(4*w+1,target,(0,99),False)
    assert np.allclose(from_mid[0],[.4,0,.6,0],atol=1e-10)
    none=b.mass(source,target,(1,99),True)
    assert none[2]==0 and np.allclose(none[0],got[0])
    # From (1,5) to R(3,6), top route = 4+2+5=11, bottom = 4+2+3=9.
    bottom=b.mass(source,target,(1,9),True)
    top=b.mass(source,target,(1,11),True)
    assert top[2]+bottom[2]==8
    for m,action in ((top,0),(bottom,2)):
        votes=np.zeros(4)
        votes[action]=m[2]
        assert np.allclose(m[0],(2*got[0]+votes)/(2+m[2]))
    both=tuple(row.replace("?",".") for row in memory)
    neither=tuple(row.replace("?","#") for row in memory)
    assert tree.layout(both,goal)[1]=="cycle" and tree.layout(neither,goal)[1]=="disconnected"
    return dict(first_probabilities=got[0].tolist(),exact_worlds=2,top_matches=top[2],bottom_matches=bottom[2],
                F_distance=1,reachable_R_distances=[9,11],internal_north=True,source_and_target_midpoints=True,
                impossible_pair_matches=none[2],cycle_and_disconnection_rejected=True)


def main():
    stats=Counter()
    for n,edges,masks in [(3,[(0,1,5),(0,2,2),(1,2,3)],None),
                          (4,[(0,1,2),(1,2,3),(2,3,5),(3,0,7),(0,1,11)],None),
                          (6,[(0,1,2),(1,2,5),(3,4,3),(4,5,7),(0,3,4),(1,4,6),(2,5,9)],range(0,3**7,19))]:
        assignments=product(range(3),repeat=len(edges))
        for i,mask in enumerate(assignments):
            if masks is None or i in masks:
                check_assignment(n,edges,mask,stats)
    report=dict(counts=dict(stats),physical=physical(),tree_sha256=sha256((BR/"tree.py").read_bytes()).hexdigest(),
                imported_forest_sha256=sha256((BR.parent/"E-0038/exits.py").read_bytes()).hexdigest(),
                oracle_sha256=sha256((HERE/"exact_trees.py").read_bytes()).hexdigest())
    with (HERE/"MT00-independent.json").open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2)
        file.write("\n")
    print(json.dumps(report))

if __name__=="__main__":
    torch.set_num_threads(1)
    main()
