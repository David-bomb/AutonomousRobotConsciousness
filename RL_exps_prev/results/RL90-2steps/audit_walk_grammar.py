"""Independently enumerate short weighted paths and check the learned transition table."""
from collections import Counter,deque
from functools import lru_cache
import ctypes as ct
import json
import os
import sys
import numpy as np
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(HERE/"verify-wave4"))
from review import Board,Trip,STEPS


def graph(board,w,h,unknown):
    def road(x,y):return 0<x<w-1 and 0<y<h-1 and board[y*w+x]!=35 and (unknown or board[y*w+x]!=63)
    edges={}
    for p in range(w*h):
        x,y=p%w,p//w
        if road(x,y):
            edges[p]={a:p+dx+dy*w for a,(dx,dy) in enumerate(STEPS)
                      if road(x+dx,y+dy) and road(x+dx,y) and road(x,y+dy)}
    return edges


def distances(graph,starts):
    q=deque(starts);result={p:0 for p in q}
    while q:
        p=q.popleft()
        for n in graph[p].values():
            if n not in result:result[n]=result[p]+1;q.append(n)
    return result


def weights():
    data=np.fromfile(SURVEY/"walk-turns.bin",dtype="<u4")
    n=8**3*4*9*8
    table=data[:n].reshape(-1,9,8).astype(float);sites=data[n:].reshape(6400,102)
    b=table[:,8,:]+1;b/=b.sum(1,keepdims=True)
    prob=table+12*b[:,None,:];prob/=prob.sum(2,keepdims=True)
    return prob,sites


def explicit(b,trip,prev,prev_f,table,sites):
    w,h=b.width,b.height;pos=trip.p;length=b.lengths["F"][pos];rd=b.lengths["R"][pos]
    k=graph(trip.memory,w,h,False);g=graph(trip.memory,w,h,True)
    start=distances(k,[pos]);old=distances(k,[prev]);kf=distances(k,b.points["F"]);kr=distances(k,b.points["R"])
    output=np.zeros((8,3))
    def bucket(q):return sum(q>limit for limit in (0,1,2,5,9,15,24))
    for goal in b.points["F"]:
        low=distances(g,[goal])
        if low.get(pos,9999)>length:continue
        @lru_cache(None)
        def orient(p,rem):
            x,y=p%w,p//w;dx,dy=goal%w-x,goal//w-y;swap=abs(dy)>abs(dx)
            if swap:dx,dy=dy,dx;x,y=y,x
            ux=-1 if dx<0 else 1;uy=-1 if dy<0 else 1
            order=[STEPS.index((ux*(b if swap else a),uy*(a if swap else b))) for a,b in STEPS]
            u,v=abs(dx),abs(dy);parity=2*(x%2)+y%2
            return order,((bucket(u)*8+bucket(v))*8+bucket(rem-u))*4+parity,(u*40+v)*4+parity
        _,_,s=orient(pos,length);hist=sites[s]
        prior=(hist[length]+.30*(hist[length-1]+hist[length+1])+.05)/(1.+hist[101])
        def visit(p,rem,incoming,first,cond,plain):
            if rem==0:
                if p==goal:output[first]+=np.array([prior*cond,cond,prior*plain])
                return
            depth=length-rem
            if low.get(p,9999)>rem or start.get(p,9999)<depth or kf.get(p,9999)<rem or depth+kr.get(p,9999)<rd:return
            if prev_f>=0 and abs(prev_f-rem)>old.get(p,9999):return
            trans,token,_=orient(p,rem);inc=8 if incoming is None else trans[incoming]
            for a,q in (k[p] if incoming is None else g[p]).items():
                if incoming is not None and tuple(-v for v in STEPS[a])==STEPS[incoming]:continue
                pa=table[token,inc,trans[a]];pb=table[token,8,trans[a]]
                visit(q,rem-1,a,a if first is None else first,cond*pa,plain*pb)
        visit(pos,length,None,None,1.,1.)
    return output/np.maximum(output.sum(0),1e-300)


def main():
    sys.path.insert(0,str(SURVEY))
    from walk_grammar import canonical_effects
    dll=ct.CDLL(str(SURVEY/"walk_grammar.dll"))
    dll.grammar_io.argtypes=[ct.c_char_p,ct.c_int]
    dll.grammar_predict.argtypes=[ct.c_char_p]+[ct.c_int]*7+[np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")]
    assert json.loads((SURVEY/"walk-turns-fit.json").read_bytes())["excluded_validation"]==343
    assert dll.grammar_io(os.fsencode(SURVEY/"walk-turns.bin"),0)
    table,site=weights();totals=Counter();err=0.;equiv=0.
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    for i in range(0,700,7):
        row=json.loads(raw[i]);b=Board(row);w,h=b.width,b.height;trip=Trip(b)
        base=json.loads((SURVEY/"recovery-rollin"/f"{i:05}.json").read_bytes());prev=b.start;old=-1
        for j,a in enumerate(bytes.fromhex(base["early"])):
            trip.snapshot();p=trip.p;fd=b.lengths["F"][p];rd=b.lengths["R"][p]
            if 0<fd<=100 and j in (0,2,5,9):
                def predict(grid,current,prior):
                    out=np.zeros((8,3),float)
                    assert dll.grammar_predict(grid,w,h,current,prior,fd,rd,old,out)==1
                    return out
                target=np.array([b.lengths["F"][n]<fd for n in b.table[p]])
                complete=predict(b.tiles.encode(),p,prev);assert np.array_equal(complete>0,np.tile(target[:,None],(1,3)))
                obs=predict(bytes(trip.memory),p,prev);assert np.all(obs[target]>0)
                if fd<=6 and totals["enumerated"]<40:
                    exact=explicit(b,trip,prev,old,table,site);err=max(err,float(np.max(np.abs(obs-exact))))
                    totals["enumerated"]+=1
                if totals["equivariance"]<120:
                    source=bytes(trip.memory);arr=np.frombuffer(source,dtype=np.uint8).reshape(h,w)
                    reflected=arr[:,::-1].tobytes();reflect=lambda z:z//w*w+(w-1-z%w)
                    undo=[STEPS.index((-dx,dy)) for dx,dy in STEPS]
                    c=canonical_effects(source,w,h,p,prev,fd,rd,old)
                    alt=canonical_effects(reflected,w,h,reflect(p),reflect(prev),fd,rd,old)
                    equiv=max(equiv,float(np.max(np.abs(c-alt[undo]))));totals["equivariance"]+=1
                totals["states"]+=1
            prev=p;old=fd;trip.step(a)
        totals["held_maps"]+=1
    assert totals["enumerated"]>=10 and err<1e-10 and equiv<1e-12,(totals,err,equiv)
    put(SURVEY/"walk-grammar-audit.json",encode(dict(counts=totals,enumeration_max_error=err,equivariance_max_error=equiv,
        model=digest(SURVEY/"walk-turns.bin"),native=digest(SURVEY/"walk_grammar.dll"))))
    print(totals,err,equiv,flush=True)


if __name__=="__main__":main()
