"""An E18 BlindView produces one physical distribution; observations fully key the inference."""
from functools import lru_cache
from pathlib import Path
import math
import sys
import time
import numpy as np
from paths75 import adjacency,choose_type,enumerate_paths,Transfer
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"E-0073"))
from actor73 import (BlindView,MOVES,Head,Policy as PhysicalPolicy,fixed,guarded,load_head,
                     layout as layout73,physical_graph,first_move,dijkstra,sha,torch)
from sampler import population

def fresh():
    torch.manual_seed(7502);return Head().eval()

class World:
    def __init__(self,src,k):
        self.src=src;self.f=src.f;self.k=k
        pairs=self.f.labels[src.node[src.edges]]
        ids=np.flatnonzero((src.kind==0)&(pairs[:,0]!=pairs[:,1]))
        self.ids=ids;self.transfer=Transfer(self.f.ncomp,pairs[ids])
        self.by_cell={int(src.door[e]):j for j,e in enumerate(ids)}
        road=self.f.open.copy();road.flat[src.door[ids]]=True
        self.adj=adjacency(road)
        self.draw_prior=lru_cache(maxsize=3)(self._draw_prior)
        self.search=lru_cache(maxsize=24)(self._search)
        self.log_inclusion=lru_cache(maxsize=128)(self.transfer.log_probability)
    def sample(self,kind,seed,k):
        s=self.src
        ts,ws,d=population(len(s.node),s.edges,kind,"U",seed,k=k)
        if not d["alive"]:raise ArithmeticError("Wilson failed with feasible constraints")
        graphs=[]
        for t in ts:
            road=np.zeros(self.f.shape,bool);road.flat[s.node]=True;road.flat[s.door[t.astype(bool)]]=True
            graphs.append(physical_graph(road))
        return graphs
    def _draw_prior(self,k):return self.sample(self.src.kind,self.src.seed,k)
    def _search(self,pos,typ,length):
        return enumerate_paths(self.adj,self.by_cell,self.transfer,pos,self.src.sites[typ],length)
    def answer(self,pos,target,readings,arm):
        t0=time.perf_counter()
        k=self.k
        diag=dict(eligible=False,positive=0,ess=0.,draws=0,search="none",paths=None,expanded=0,cycles=0,
                  evidence=0.,log_weights=[],multiplicities=[])
        def done(m,reason):
            diag.update(reason=reason,seconds=time.perf_counter()-t0,match=diag["positive"]/k,relative_ess=diag["ess"]/k)
            return m,diag
        sc,tc=self.f.labels[[pos,target]]
        if pos==target or min(sc,tc)<0:return done(None,"bad_endpoint")
        if sc==tc:
            m=np.zeros(8);m[self.src.inside(pos)[1][target]]=1.
            return done(m,"fixed")
        typ=choose_type(readings);diag["eligible"]=typ is not None
        paths=None
        if arm=="P" and typ is not None:
            length=readings[typ]
            if length<=40:
                paths,stats=self.search(pos,typ,length);diag.update(stats)
                if paths==[]:return done(None,"empty_path_set")
            else:diag["search"]="length_cap"
        if paths is None:
            graphs=self.draw_prior(k);log_adj=np.zeros(k);diag["draws"]=k
        else:
            assert k==8
            rng=np.random.default_rng([self.src.seed,pos,typ,readings[typ]])
            draws=rng.integers(len(paths),size=k);graphs=[];log_adj=[]
            for j in draws:
                _,free=paths[j];kind=self.src.kind.copy()
                if free:kind[self.ids[list(free)]]=1
                seed=int(rng.bit_generator.random_raw())
                graphs.append(self.sample(kind,seed,1)[0])
                log_adj.append(self.log_inclusion(free)+math.log(len(paths)))
            diag["draws"]=k
        actions=[];lw=[]
        for g,base in zip(graphs,log_adj):
            dist,pred=dijkstra(g,indices=pos,unweighted=True,return_predecessors=True)
            estimate=tuple(int(min(dist[s])) if len(s) else None for s in self.src.sites)
            if estimate!=readings:
                diag["log_weights"].append(None);diag["multiplicities"].append(0);continue
            cnt=int(np.count_nonzero(dist[self.src.sites[typ]]==readings[typ])) if paths is not None else 1
            if cnt<1:raise ArithmeticError("Path did not witness measured minimum")
            val=float(base-math.log(cnt));lw.append(val);diag["log_weights"].append(val);diag["multiplicities"].append(cnt)
            actions.append(first_move(pred,pos,target,self.f.shape[1]))
        if not actions:return done(None,"zero_weight")
        diag["positive"]=len(actions)
        weights=np.exp(np.array(lw)-max(lw));norm=float(weights.sum())
        diag["evidence"]=float(math.exp(max(lw))*norm/k)
        weights/=norm;diag["ess"]=float(1/np.square(weights).sum())
        m=np.bincount(actions,weights=weights,minlength=8)
        return done(m,"sample")

class Policy(PhysicalPolicy):
    def __init__(self,head,arm,k=8):
        if arm not in ("P","R") or k not in (8,16,32) or (arm=="P" and k!=8):raise ValueError((arm,k))
        self.head,self.arm,self.k=head,arm,k
        self.guard=guarded.GuardedPolicy(fixed())
        self.world=lru_cache(maxsize=3)(self._world)
        self.encode=lru_cache(maxsize=128)(self._encode)
    def _world(self,memory,goal):
        src,reason=layout73(memory,goal)
        if src is None:return None,reason
        return World(src,self.k),reason

def load_policy(weights_path):
    torch.set_num_threads(1);return Policy(load_head(weights_path),"P")
