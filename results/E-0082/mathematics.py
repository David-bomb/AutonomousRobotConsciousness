"""Small enumerated cases, independent of the native environment and map banks."""
import itertools
from collections import deque
import numpy as np
from run import save
from policy_impl import MOVES, reduce_tree, table

def brute(u,keys):
    scores=[]
    for a in range(8):
        ks=[tuple(v) for v in keys[:,a]];groups=list(dict.fromkeys(ks));best=-np.inf
        for actions in itertools.product(range(8),repeat=len(groups)):
            distinct=len(set(actions))
            if distinct>2:continue
            val=np.mean([u[i,:,a,actions[groups.index(k)]].mean() for i,k in enumerate(ks)],dtype=np.float64)
            best=max(best,val-.03*(distinct==2))
        scores.append(best)
    return np.array(scores)
def decode(word):
    v=int(word);out=[]
    while v:
        out.append((v&15)-1);v>>=4
    return out
def physical():
    layouts=[[".......","..#....","......#","......."],[".......","..#....","..#...#","......."]]
    roads=np.array([[[int(c==".") for c in row] for row in g] for g in layouts],np.uint8)
    kind=np.zeros((4,7),np.uint8);kind[1,3]=1;kind[3,3]=2;goal=6;start=8
    rr=np.array([[1,1,1],[9,9,0],[2,15,0]],np.int32)
    largest=0.;examples=[]
    for pre,post in ((1,1),(3,5)):
        u,keys,words=table(roads,kind,start,goal,rr,pre,post)
        for k,board in enumerate(roads):
            h,w=board.shape;flat=kind.ravel()
            def dest(p,a):
                dx,dy=MOVES[a].value;x,y=p%w,p//w;xx,yy=x+dx,y+dy
                if 0<=xx<w and 0<=yy<h and board[y,xx] and board[yy,x] and board[yy,xx]:return yy*w+xx
            def bfs(t):
                d={t:0};q=deque([t])
                while q:
                    p=q.popleft()
                    for a in range(8):
                        to=dest(p,a)
                        if to is not None and to not in d:d[to]=d[p]+1;q.append(to)
                return d
            sites=[goal,10,24];fields={s:bfs(s) for s in sites}
            comp=(0,2,4,6,1,3,5,7)
            def command(p,prev,intent):
                scores=[]
                for a in range(8):
                    target=dest(p,a)
                    if target is not None:
                        d=abs(comp[a]-comp[intent])
                        scores.append((target==prev,min(d,8-d),a))
                return min(scores)[2] if scores else intent
            def trace(a,b,res,shadow=False):
                p=start;f,health,par=map(int,res);prev=None;acts=[];bumps=0;ok=False;term=0
                for j in range(pre+(0 if shadow else post)):
                    z=a if j==0 else command(p,prev,a if j<pre else b)
                    to=dest(p,z);ok=to is not None
                    acts.append(z);f-=1;health-=par;par=1-par;prev=p if ok else None;bumps+=int(not ok)
                    if ok:
                        p=to
                        if flat[p]==1:f=100
                        if flat[p]==2:health=100
                    term=1 if p==goal else 2 if min(f,health)<=0 else 0
                    if term:break
                if shadow:
                    x,y=p%w,p//w
                    bits=sum(int(0<=x+dx<w and 0<=y+dy<h and board[y+dy,x+dx])<<((dy+1)*3+dx+1) for dy in (-1,0,1) for dx in (-1,0,1))
                    return [p,bits,fields[10].get(p,-1),fields[24].get(p,-1),acts[-1],int(ok)]
                if term:value=2. if term==1 else -20.
                else:
                    value=-np.inf
                    for itinerary in ((goal,),(10,goal),(24,goal),(10,24,goal),(24,10,goal)):
                        loc=p;fuel=f;life=health*2-par;phase=par;length=shortfall=0
                        for t in itinerary:
                            length_t=fields[t][loc]
                            if length_t==0 and t!=goal:continue
                            typ=flat[t]
                            shortfall=max(shortfall,length_t+int(typ==2)-fuel,length_t+int(typ==1)-life)
                            length+=length_t;fuel-=length_t;life-=length_t;phase=(phase+length_t)%2
                            if typ==1:fuel=100
                            if typ==2:life=200-phase
                            loc=t
                        value=max(value,-min(100,length)/20-.2*min(40,shortfall))
                return acts,value-.01*len(acts)-.25*bumps
            for a in range(8):
                assert keys[k,a].tolist()==trace(a,0,(100,100,0),True)
                for t,res in enumerate(rr):
                    for b in range(8):
                        path,value=trace(a,b,res)
                        assert decode(words[k,t,a,b])==path
                        largest=max(largest,abs(float(u[k,t,a,b])-value))
                        if k==0 and a==1 and b==1:examples.append(dict(pre=pre,post=post,res=res.tolist(),path=path,value=value))
    assert largest<1e-5
    return largest,examples
def main():
    u=np.full((2,2,8,8),-5.,np.float64);k=np.zeros((2,8,6),int)
    u[:,:,0,:]=.7
    u[:,:,1,:]=0.;u[0,:,1,0]=.88;u[1,:,1,1]=.88;k[1,1,0]=1
    u[:,:,2,:]=0.;u[:,0,2,0]=1.2;u[:,1,2,1]=1.2
    z=reduce_tree(u,k)
    assert [int(q.argmax()) for q in (z.opened,z.cond,z.upper)]==[0,1,2]
    allsame=reduce_tree(u,np.zeros_like(k));assert np.allclose(allsame.opened,allsame.cond)
    for uu,kk in ((u,k),(u[::-1],k[::-1]),(u.repeat(2,0),k.repeat(2,0))):
        assert np.allclose(brute(uu,kk),reduce_tree(uu,kk).cond) and np.allclose(reduce_tree(uu,kk).cond,z.cond)
    absorbed=u.copy();absorbed[1]=.4
    same=reduce_tree(absorbed,k)
    assert np.allclose(same.cond,same.opened)
    absent=(123,)*6
    assert z.rules[1].get(absent,int(z.one[1]))==z.one[1]
    err,paths=physical()
    save("OP-M-result.json",dict(open=z.opened.tolist(),conditional=z.cond.tolist(),clair=z.upper.tolist(),root=[0,1,2],
        single_key_equal=True,absorption_equal=True,permutations_and_replication=True,fallback=True,max_error=err,physical_examples=paths,U=u.tolist(),keys=k.tolist()))
