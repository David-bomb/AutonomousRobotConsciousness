"""Test pure depth-first topology on exhaustive small forests, training maps and public snapshots."""
from collections import Counter
import ctypes as ct
from functools import lru_cache
import json
import numpy as np
from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put

@lru_cache(1)
def library():
    dll=ct.CDLL(str(SURVEY/"depth_first.dll"))
    ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    doubles=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    dll.depth_roots.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ints,ints]
    dll.depth_votes.argtypes=[ct.c_char_p]+[ct.c_int]*12+[ct.c_uint,doubles,ints]
    return dll

def native(memory,w,h):
    out=np.full(w*h,-1,np.int32);stats=np.zeros(5,np.int32)
    assert library().depth_roots(memory,w,h,out,stats)==1
    return out,stats

def small():
    w=h=7;n=9
    positions=[(2*(u//3)+1)*w+2*(u%3)+1 for u in range(n)]
    edges=[(u,v) for u in range(n) for v in range(u+1,n) if abs(v%3-u%3)+abs(v//3-u//3)==1]
    assert len(edges)==12
    stats=Counter()
    for mask in range(1<<12):
        m=bytearray(b"#"*(w*h));graph=[[] for _ in positions]
        for p in positions:m[p]=ord(".")
        for j,(u,v) in enumerate(edges):
            if mask & (1<<j):
                graph[u].append(v);graph[v].append(u)
                m[(positions[u]+positions[v])//2]=ord(".")
        roots,report=native(bytes(m),w,h)
        allowed=[];forest=True;components={}
        for root in range(n):
            paths={root:{root}};queue=[(root,-1)]
            for u,parent in queue:
                for v in graph[u]:
                    if v==parent:continue
                    if v in paths:forest=False;continue
                    paths[v]=paths[u]|{v};queue.append((v,u))
            valid=all(u in paths[v] or v in paths[u] for u,v in edges if u in paths and v in paths)
            allowed.append(int(valid));components.setdefault(min(paths),[]).append(valid)
        assert bool(report[0])==forest
        if forest:
            assert roots[positions].tolist()==allowed
            assert bool(report[1])==all(any(c) for c in components.values())
            stats.update(forests=1,root_labels=n)
        stats["graphs"]+=1
    return stats

def main():
    toys=small();print("explicit",toys,flush=True)
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    families={}
    for line in raw[:1200]:
        row=json.loads(line);m="".join(row["grid"]).encode();w=len(row["grid"][0]);h=len(row["grid"])
        roots,st=native(m,w,h);g=families.setdefault(row["family"],Counter())
        g.update(maps=1,pure_tree=int(st[0]),possible_dfs=int(st[1]),possible_roots=int((roots==1).sum()))
        if row["family"]=="corridors":assert st[0] and st[1] and st[2]==1
    print("training",families,flush=True)
    groups={};records=[]
    frames=json.loads((SURVEY/"conditioned-tree-audit.json").read_bytes())["records"]
    for rec in frames:
        index,t,tag=rec["index"],rec["t"],rec["tag"]
        row=json.loads(raw[index]);b=Board(row);trip=Trip(b);w=b.width
        log=bytes.fromhex(json.loads((SURVEY/"late-opportunity-data"/f"{index:05}.json").read_bytes())["base"]["actions"])
        prev=trip.p;pf=pr=-1
        for a in log[:t]:
            _,_,_,_,_,pf,pr,_,_=trip.snapshot();prev=trip.p;trip.step(a)
        _,_,_,fuel,hp,fd,rd,_,_=trip.snapshot();m=trip.memory.copy();m[b.goal]=ord("B");m=bytes(m)
        roots,st=native(m,w,b.height);family=row["family"]
        if family=="corridors":assert st[1]
        votes=np.zeros((3,8,6));stats=np.zeros((3,3),np.int32)
        assert library().depth_votes(m,w,b.height,trip.p,prev,b.goal,fd,rd,pf,pr,fuel,hp,64,291136401,votes,stats)==1
        assert np.all(stats[0]>=stats[1])
        own=log[t];truth=np.array([b.lengths["F"][q]<fd for q in b.table[trip.p]]);picks=[]
        for name,arm in enumerate(("contracted","filtered","direct")):
            n=votes[name,:,0];score=np.divide(votes[name,:,1],n,out=np.full(8,-1.),where=n>0)
            a=own if not n.any() or score[own]==score.max() else int(score.argmax());picks.append(a)
            for prefix in (tag,"family-"+family):
                g=groups.setdefault(prefix+"/"+arm,Counter())
                g.update(states=1,partial_tree=int(st[0]),possible_dfs=int(st[1]),completed=int(stats[name,0]),
                         distinct=int(stats[name,1]),matches=int(stats[name,2]),supported=int(n.any()),
                         gained=int(truth[a] and not truth[own]),lost=int(truth[own] and not truth[a]))
        records.append(dict(index=index,step=t,tag=tag,family=family,public=st.tolist(),sample=stats.tolist(),
                            own=own,picks=picks,fuel_down=truth.tolist()))
    put(SURVEY/"depth-first-audit.json",encode(dict(toy=toys,families=families,groups=groups,records=records,
        plan=digest(HERE/"depth-first-plan.json"),native=digest(SURVEY/"depth_first.dll"))))
    print("critical",{k:v for k,v in groups.items() if k.startswith("last_viable/")},flush=True)

if __name__=="__main__":main()
