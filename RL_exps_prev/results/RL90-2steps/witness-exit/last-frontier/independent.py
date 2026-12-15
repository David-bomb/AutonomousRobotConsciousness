"""Independent Python graph and layered path search for a particular designated last crossing."""
import collections,hashlib,json
from base import *
from frontier import query
from proof import graph,bfs,DIR
def fields(mem,w,b):
    h=len(mem)//w
    def board(optimistic):
        g=list(mem);g[b]='B'
        for p,c in enumerate(g):
            if p%w in (0,w-1) or p//w in (0,h-1):g[p]='#'
            elif c=='?':g[p]='.' if optimistic else '#'
        return ''.join(g)
    return graph(board(False),w),graph(board(True),w)
def path_exists(opt,start,b,u,v,K,limit):
    # Layer 0 permits arbitrary visits to K. Jump to layer 1 only at this u->v;
    # layer 1 never occupies a member of K. Uniform-cost BFS checks the joint budget directly.
    layers=[set([start]),set()];q=collections.deque([(start,0,0)])
    while q:
        p,after,d=q.popleft()
        if after and p==b:return True
        if d==limit:continue
        for a,z in opt[p]:
            if after:
                if z in K or z in layers[1]:continue
                layers[1].add(z);q.append((z,1,d+1))
            else:
                if p==u and z==v and z not in layers[1]:
                    layers[1].add(z);q.append((z,1,d+1))
                if z not in layers[0]:
                    layers[0].add(z);q.append((z,0,d+1))
    return False
def audit(c,stress=False):
    g=c['mem'];w=c['w'];p=c['p'];b=c['b'];kn,opt=fields(g,w,b);K={k for k,d in enumerate(bfs(kn,p)) if d<10000}
    m,rows,component,pairinfo=query(g.encode(),w,c['h'],p,b,c['f'],c['hp']);assert set(k for k,v in enumerate(component) if v)==K
    assert c['official']['meta']==list(m) and [list(r) for r in rows]==[list(r) for r in c['official']['rows']]
    if b in K:assert m[0]==0;return dict(status=m[0],edges=0)
    sites=[k for k,x in enumerate(g) if x in 'FR'];low={s:bfs(opt,s) for s in sites};high={s:bfs(kn,s) for s in sites};pairs=[]
    for i in sites:
        for j in sites:
            if g[i]==g[j]:continue
            l=low[i][j];L=min(93,99-max(4,l))
            if l<=43 and high[i][j]>=4 and low[j][b]<=L:pairs.append((i,j,l,L))
    assert pairs==pairinfo
    if not pairs or any(j not in K for i,j,d,L in pairs):
        assert m[0]==(1 if pairs else 3);return dict(status=m[0],edges=0)
    assert m[0]==2;outside={b};q=collections.deque([b])
    while q:
        x=q.popleft()
        for _,v in opt[x]:
            if v not in outside and v not in K:outside.add(v);q.append(v)
    topo={(u,v) for u in K for a,v in opt[u] if v in outside}
    assert {(r[0],r[1]) for r in rows}==topo
    caps={j:max(L for i,jj,l,L in pairs if jj==j) for j in {z[1] for z in pairs}}
    yes={};count=0;corners=sum(r[8]>0 for r in rows)
    # Every edge, every possible j; the sampled snapshots are few enough to test the whole action set.
    for u,v in sorted(topo):
        mask=0
        for j,L in caps.items():
            if path_exists(opt,j,b,u,v,K,L):mask|=1<<sites.index(j)
            count+=1
        yes[u,v]=mask
    assert all(yes[r[0],r[1]]==r[6] for r in rows)
    return dict(status=m[0],edges=len(topo),retained=sum(bool(v) for v in yes.values()),explicit_queries=count,unknown_corner=corners,known_outside=sum(not r[9] for r in rows))
def make_fixture(mem,w,p,b):
    m,rr,cc,pairs=query(mem.encode(),w,len(mem)//w,p,b,65,65)
    return dict(mem=mem,w=w,h=len(mem)//w,p=p,b=b,f=65,hp=65,official=dict(meta=list(m),rows=rr,pairs=pairs))
def snake():
    w,h=35,29;mem=['#']*(w*h)
    def put(x,y,c):mem[x+y*w]=c
    for k in range(12):
        y=3+2*k
        for x in range(2,16):put(x,y,'.')
        for x in range(19,33):put(x,y,'?')
        if k<11:
            put(2 if k%2==0 else 15,y+1,'.');put(32 if k%2==0 else 19,y+1,'?')
    for y in (3,25):
        for x in (16,17,18):put(x,y,'?')
    for x,c in ((3,'F'),(8,'R'),(12,'F'),(15,'R')):put(x,3,c)
    return make_fixture(''.join(mem),w,8+3*w,22+3*w)
def corner():
    w,h=21,13;g=['?']*(w*h)
    for i in range(w*h):
        if i%w in (0,w-1) or i//w in (0,h-1):g[i]='#'
    for x in range(2,15):g[5*w+x]='.'
    for x,c in ((3,'F'),(7,'R'),(11,'F'),(13,'R')):g[5*w+x]=c
    g[6*w+15]='.'
    return make_fixture(''.join(g),w,7+5*w,17+9*w)
def outside_corner():
    w,h=15,13;g=['#']*(w*h)
    for x,y in [(x,5) for x in range(2,8)]+[(7,6),(6,7),(5,7),(5,6)]:g[x+y*w]='.'
    for x,y in [(6,6),(7,7),(8,7),(9,7),(10,7)]:g[x+y*w]='?'
    for x,y,c in [(2,5,'F'),(3,5,'R'),(6,7,'F'),(7,6,'R')]:g[x+y*w]=c
    frame=make_fixture(''.join(g),w,3+5*w,10+7*w)
    # As endpoint geometry, the two corners are not visited; replacing K by walls changes legal diagonal clearance.
    kn,opt=fields(frame['mem'],w,frame['b']);comp={p for p,d in enumerate(bfs(kn,frame['p'])) if d<10000}
    assert {7+6*w,6+7*w}<=comp
    rebuilt=list(frame['mem'])
    for p in comp:rebuilt[p]='#'
    _,wrong=fields(''.join(rebuilt),w,frame['b']);v=6+6*w
    assert bfs(wrong,v)[frame['b']]==10000
    assert any(r[0]==5+6*w and r[1]==v and r[6] for r in frame['official']['rows'])
    return frame
def main():
    cases=[];f1=snake();s=audit(f1);assert 0<s['retained']<s['edges'];cases.append(dict(name='bounded-double-snake',result=s,frame=f1))
    f2=corner();s=audit(f2);assert s['known_outside']>0 and s['unknown_corner']>0;cases.append(dict(name='diagonal-to-known-outside',result=s,frame=f2))
    f3=outside_corner();s=audit(f3);cases.append(dict(name='outside-diagonal-with-two-K-clearances',result=s,frame=f3))
    # Observation memory can show B inside K or potentially second stations outside: these cases must abstain.
    fg=f2.copy();g=list(fg['mem']);k=2+5*fg['w'];g[k]='B';fg=make_fixture(''.join(g),fg['w'],fg['p'],k);res=audit(fg);assert res['status']==0;cases.append(dict(name='goal-inside',result=res,frame=fg))
    fg=f2.copy();mg=list(fg['mem']);mg[3+5*fg['w']]='.';mg[2+2*fg['w']]='F';fg=make_fixture(''.join(mg),fg['w'],fg['p'],fg['b']);res=audit(fg);assert res['status']==1;cases.append(dict(name='possible-second-outside',result=res,frame=fg))
    natural=[read(f) for f in sorted((P/'natural').glob('*.json'))];witness=[read(f) for f in sorted((P/'witness-checks').glob('*.json'))]
    broad=[(z['index'],z['wide']) for z in witness if z['wide']];more=[(z['index'],z['wide']) for z in natural if z['wide']]
    more.sort(key=lambda pair:hashlib.sha256(('broad-'+str(pair[0])).encode()).digest())
    for mode,pool in [('true-planted',broad),('ordinary-W9',more[:24])]:
        for idx,frame in pool:cases.append(dict(name=mode,index=idx,result=audit(frame),frame=frame))
    # Explicitly test the first actual pruned frame of every affected ordinary map as well.
    from proof import Physical
    raw=(P/'train-1600.jsonl').read_bytes().splitlines()
    for z in natural:
        rec=next((r for r in z['records'] if r['data'].get('retained_alt')),None)
        if rec is None:continue
        i=z['index'];e=Physical(json.loads(raw[i]))
        for a in bytes.fromhex(z['actions'])[:rec['t']]:e.move(a)
        frame=make_fixture(bytes(e.memory).decode(),e.w,e.p,e.b);res=audit(frame);assert res['retained']<res['edges']
        cases.append(dict(name='all-affected-natural',index=i,t=e.t,result=res,frame=frame))
    counts=collections.Counter()
    for z in cases:
        counts.update(cases=1,explicit_queries=z['result'].get('explicit_queries',0),edges=z['result']['edges'],retained=z['result'].get('retained',0))
    write(P/'independent-check.json',dict(counts=counts,cases=cases));print(counts,flush=True)
if __name__=='__main__':main()
