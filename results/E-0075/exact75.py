"""Direct finite tree products vs joint (path, conditioned tree) on physical fixtures."""
from collections import Counter,deque
from fractions import Fraction as Q
import itertools,json,math
from types import SimpleNamespace
from actor75 import HERE,World,np
from paths75 import adjacency,choose_type,enumerate_paths,Transfer
from sampler import lattice
from tree import ex

E=lattice(3,2);W,H=5,3
NODES=np.asarray([0,2,4,10,12,14]);DOORS=(NODES[E[:,0]]+NODES[E[:,1]])//2
# Cells are physical row-major indices; 1,7,11,13 are door cells.
CASES=[("ties",[],0,[2,10],[14],4),("bridge-station",[6],0,[13],[4],14),
       ("door-origin",[0],1,[10,14],[4],12),("parallel",[1,3],0,[4,14],[10],14),
       ("zero-missing",[0],0,[0],[],14),("absent",[],0,[],[],14),
       ("known-chain",[0,2],0,[4],[10,14],14)]
def build(req,pos,fs,rs,seed=1):
    nodes=np.zeros((H,W),bool);nodes.flat[NODES]=True
    doors=np.zeros_like(nodes);doors.flat[DOORS]=True
    cells=np.full((H,W),ord("#"),np.uint8);cells[nodes]=ord(".");cells[doors]=ord("?")
    kind=np.zeros(len(E),np.int32)
    for e in req:kind[e]=1;cells.flat[DOORS[e]]=ord(".")
    for s,k in ((fs,"F"),(rs,"R")):cells.flat[s]=ord(k)
    f=ex.Forest(cells,nodes,doors,12,0)
    return SimpleNamespace(f=f,node=NODES,edges=E,door=DOORS,kind=kind,sites=[np.array(fs,int),np.array(rs,int)],seed=seed,inside=f.inside)
def all_trees(req):
    for subset in itertools.combinations(range(len(E)),5):
        if not set(req)<=set(subset):continue
        connected={0}
        for _ in range(5):
            for e in subset:
                a,b=map(int,E[e])
                if a in connected or b in connected:connected.update((a,b))
        if len(connected)==6:yield tuple(subset)
def dist(tree,pos):
    road=np.zeros((H,W),bool);road.flat[NODES]=True;road.flat[DOORS[list(tree)]]=True
    adj=adjacency(road);front=deque([pos]);d={pos:0};first={}
    while front:
        v=front.popleft()
        for u in adj[v]:
            if u in d:continue
            d[u]=d[v]+1;first[u]=({-W:0,1:1,W:2,-1:3}[u-v] if v==pos else first[v])
            front.append(u)
    return d,first
def writes(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
def main():
    out=HERE/"runs/DP00";out.mkdir(parents=True,exist_ok=False)
    summ=[];wrong=[];peak=0.;samples=[];rows=[]
    for cid,(name,req,pos,fs,rs,target) in enumerate(CASES):
        src=build(req,pos,fs,rs);world=World(src,8);trees=list(all_trees(req))
        distances={t:dist(t,pos) for t in trees}
        readings={t:tuple(min(distances[t][0][s] for s in sites) if sites else None for sites in (fs,rs)) for t in trees}
        combos=sorted(set(readings.values()),key=lambda e:tuple(-1 if k is None else k for k in e))
        combos += [(73,72)]
        if cid<2:samples.append((cid,next(b for b in combos if min(b)>0),trees,distances,readings))
        for weighted in (False,True):
            conductance=[1+e%3 if weighted else 1 for e in range(len(E))]
            weight={t:math.prod(conductance[e] for e in t) for t in trees};total=sum(weight.values());pi={t:Q(v,total) for t,v in weight.items()}
            triple=Transfer(world.f.ncomp,world.transfer.ends,np.asarray(conductance)[world.ids])
            # All subsets of labelled free edges, independent of any proposed path.
            for length in range(len(world.ids)+1):
                for sub in itertools.combinations(range(len(world.ids)),length):
                    ids={int(world.ids[j]) for j in sub}
                    expected=sum(pi[t] for t in trees if ids.issubset(t))
                    peak=max(peak,abs(math.exp(triple.log_probability(sub))-float(expected)))
            for reading in combos:
                typ=choose_type(reading);expected={t:v for t,v in pi.items() if readings[t]==reading}
                if typ is None:
                    summ.append(dict(case=name,reading=reading,weighted=weighted,fallback=True,mass=str(sum(expected.values()))));continue
                ps,stats=enumerate_paths(world.adj,world.by_cell,triple,pos,src.sites[typ],reading[typ])
                assert ps is not None
                for skew in (False,True):
                    acc=Counter();incorrect=Counter();direct=Counter()
                    multiplicities={}
                    for i,(path,sub) in enumerate(ps):
                        chosen={int(world.ids[j]) for j in sub};contains=[t for t in trees if chosen.issubset(t)]
                        s=sum(pi[t] for t in contains);assert s>0
                        q=Q(i+1,len(ps)*(len(ps)+1)//2) if skew else Q(1,len(ps))
                        det=math.exp(triple.log_probability(sub))
                        for tree in contains:
                            if readings[tree]!=reading:continue
                            d=distances[tree][0];k=sum(d[int(st)]==reading[typ] for st in src.sites[typ])
                            pair=q*pi[tree]/s
                            acc[tree]+=pair*s/(q*k);incorrect[tree]+=pair*s/q;direct[tree]+=float(pair)*det/float(q*k)
                            multiplicities[tree]=k
                    assert dict(acc)==expected
                    peak=max([peak]+[abs(direct[t]-float(v)) for t,v in expected.items()])
                    first=Counter()
                    for t,v in acc.items():first[distances[t][1][target]]+=v
                    summ.append(dict(case=name,weighted=weighted,skew=skew,reading=reading,M=len(ps),exact_mass=str(sum(acc.values())),
                        trees={str(t):str(v) for t,v in acc.items()},directions={int(a):str(v) for a,v in first.items()},
                        no_k_mass=str(sum(incorrect.values())),k_values=sorted(set(multiplicities.values()))))
                    if len(set(multiplicities.values()))>1 and sum(incorrect.values())!=sum(acc.values()):wrong.append(summ[-1])
    # Cap reached mid-search: never return a prefix of the list.
    src=build([],0,[2,10],[14]);world=World(src,8)
    ps,stats=enumerate_paths(world.adj,world.by_cell,world.transfer,0,[2,10],2,limit_paths=1)
    assert ps is None and stats["search"]=="path_cap"
    rows.append(stats)
    ps,stats=enumerate_paths(world.adj,world.by_cell,world.transfer,0,[2,10],2,limit_nodes=1)
    assert ps is None and stats["search"]=="prefix_cap";rows.append(stats)
    # Force the registered all-or-nothing fallback in the public inference call.
    # An injected failed enumeration changes only the search mechanism in this synthetic fixture.
    world.search=lambda *args:(None,stats)
    for rr in [(2,8),(41,43)]:
        a,ar=world.answer(0,14,rr,"R");b,br=world.answer(0,14,rr,"P")
        assert (a is None and b is None) or np.array_equal(a,b)
        assert all(ar[k]==br[k] for k in ("positive","ess","evidence","log_weights","multiplicities"))
    assert wrong and peak<=1e-8
    writes(out/"result.json",dict(cases=summ,wrong_example=wrong[0],max_error=peak,caps=rows))
    # DP00s: numerical finite-population test of the actual physical predictor and its raw weights.
    testout=HERE/"runs/DP00s";testout.mkdir(exist_ok=False);mx=0.;meas=[]
    for cid,rr,trees,ds,rd in samples:
        name,req,pos,fs,rs,target=CASES[cid]
        exact=np.zeros(8)
        for t in trees:
            if rd[t]==rr:exact[ds[t][1][target]]+=1/len(trees)
        for arm in "RP":
            estimates=[];raw=[]
            for i in range(128):
                src=build(req,pos,fs,rs,7500+i);w=World(src,8)
                mass,diag=w.answer(pos,target,rr,arm)
                estimates.append((np.zeros(8) if mass is None else mass)*diag["evidence"])
                raw.append(dict(seed=7500+i,**diag))
            estimate=np.mean(estimates,axis=0);err=max(abs(estimate.sum()-exact.sum()),abs(estimate-exact).max())
            mx=max(mx,float(err));meas.append(dict(case=name,arm=arm,readings=rr,exact=exact.tolist(),estimate=estimate.tolist(),error=float(err)))
            writes(testout/f"{name}-{arm}.json",raw)
    writes(testout/"result.json",dict(results=meas,max_error=mx));assert mx<=.12
    print("DP00",peak,"DP00s",mx)
if __name__=="__main__":main()
