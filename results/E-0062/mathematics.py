"""Synthetic counterexamples and an independent two-step native oracle on named artificial grids."""
from itertools import permutations
from collections import defaultdict
import numpy as np
from run import save, MOVES, BlindView, Environment, Status, Level
from policy_impl import evaluate_worlds, reductions
from maze.grid import wave
from functools import lru_cache

def rendered(board,kind,pos,goal):
    chars=np.where(board,".","#");chars[kind==1]="F";chars[kind==2]="R"
    chars.flat[pos]="A";chars.flat[goal]="B"
    return ["".join(row) for row in chars]

def nums(rows):
    a=np.array([list(r) for r in rows]);return a!="#",(a=="F").astype(np.uint8)+2*(a=="R")

def group_choices(t,a):
    answer=[]
    for key in sorted(set(map(tuple,t.keys[:,a].tolist()))):
        subset=np.all(t.keys[:,a]==key,axis=1)
        means=t.u[subset,:,a].mean((0,1))
        answer.append(dict(key=list(map(int,key)),worlds=np.flatnonzero(subset).tolist(),action=int(means.argmax()),values=means.tolist()))
    return answer

@lru_cache(maxsize=256)
def fields(grid):
    h,w=len(grid),len(grid[0])
    sites=[(x,y) for y in range(h) for x in range(w) if grid[y][x] in "BFR"]
    distances={s:{p:d for p,d,_ in wave(grid,[s])} for s in sites}
    return sites,distances

def leaf(env):
    if env.status is Status.SUCCESS:return 2.
    if env.status is not Status.RUNNING:return -20.
    grid=env.level.grid;goal=env.level.goal;sites,dist=fields(grid)
    stations=[s for s in sites if s!=goal]
    itins=[(goal,)]+[(i,goal) for i in stations]+[(i,j,goal) for i,j in permutations(stations,2) if grid[i[1]][i[0]]!=grid[j[1]][j[0]]]
    best=None
    for itinerary in itins:
        f=env.fuel;health=env.health;steps=env.steps;position=env.position;length=shortage=0
        for to in itinerary:
            gap=dist[to].get(position)
            if gap is None:break
            if gap==0:continue
            kind=grid[to[1]][to[0]]
            life=2*health-steps%2
            shortage=max(shortage,gap-f+(kind not in "BF"),gap-life+(kind not in "BR"))
            health-=(steps+gap)//2-steps//2
            steps+=gap;length+=gap;f-=gap
            if kind=="F":f=100
            if kind=="R":health=100
            position=to
        else:
            val=-min(100,length)/20-.2*min(40,shortage)
            best=max(best,val) if best is not None else val
    if best is None:return -10-.02*max(abs(env.position[0]-goal[0]),abs(env.position[1]-goal[1]))
    return best

def observe_key(v):
    mask=sum(1<<(3*i+j) for i,row in enumerate(v.window) for j,ch in enumerate(row) if ch!="#")
    return [mask,*[x if x is not None else -1 for x in (v.fuel_distance,v.repair_distance)]]

def check_native(t,grids,res):
    root_views=set();n=0;partitions=[{} for _ in MOVES];reverse=[{} for _ in MOVES]
    for k,grid in enumerate(grids):
        for j,(f,h,par) in enumerate(res):
            level=Level.parse("\n".join(["CT-M-synthetic",f"{f} {h}",*grid]))
            for a in range(8):
                for b in range(8):
                    env=Environment(level);env.steps=int(par);root_views.add(BlindView.observe(env.view))
                    after=env.step(MOVES[a]);penalty=.25*int(not after.moved)
                    observation=BlindView.observe(after);key=tuple(t.keys[k,a])
                    assert observe_key(observation)==list(key)
                    if env.status is Status.RUNNING:
                        assert partitions[a].setdefault(key,observation)==observation
                        assert reverse[a].setdefault(observation,key)==key
                    assert abs(leaf(env)-penalty-t.first[k,j,a])<1e-4
                    if env.status is Status.RUNNING:
                        after=env.step(MOVES[b]);penalty+=.25*int(not after.moved)
                    assert abs(leaf(env)-penalty-t.u[k,j,a,b])<1e-4,(a,b,leaf(env),t.u[k,j,a,b])
                    n+=1
    assert len(root_views)==1
    return n

def main():
    rng=np.random.default_rng(62010);examples={};checked=0;roots=0
    rr=np.array([(3,30,0),(30,2,1),(50,25,0)],np.int32)
    for i in range(2000):
        w,h=11,9;x,y=3,4;pos=y*w+x;goal=y*w+9
        kind=np.zeros((h,w),np.uint8);kind[y-1,x-1]=1;kind[y+1,x-1]=2
        boards=rng.random((4,h,w))>.34;boards[:,:,0]=boards[:,:,-1]=False;boards[:,0,:]=boards[:,-1,:]=False
        boards[:,y-1:y+2,x-1:x+2]=True;boards[:,y,9]=True
        t=evaluate_worlds(boards,kind,pos,goal,rr)
        o,c,_=reductions(t);u=t.u.max(axis=-1).mean((0,1),dtype=np.float64)
        assert np.all(o<=c+1e-6) and np.all(c<=u+1e-6)
        for a in range(8):
            # Enumerate each feasible observation's actions independently for this fixed physical root.
            groups=group_choices(t,a)
            manual=sum(len(g["worlds"])*max(g["values"]) for g in groups)/len(boards)
            assert abs(manual-c[a])<1e-5
        roots+=1
        found=[]
        for name,gap in (("open",c-o),("clair",u-c)):
            if name not in examples and gap.max()>1e-4:
                found.append((name,int(gap.argmax())))
        if "root_switch" not in examples and o.argmax()!=c.argmax() and c[c.argmax()]>c[o.argmax()]+1e-4 and o[o.argmax()]>o[c.argmax()]+1e-4:
            found.append(("root_switch",int(c.argmax())))
        if found:
            grids=[rendered(board,kind,pos,goal) for board in boards]
            checked+=check_native(t,grids,rr)
            for name,a in found:
                examples[name]=dict(index=i,action=a,grids=grids,reserves=rr.tolist(),open=o.tolist(),contingent=c.tolist(),
                     clair=u.tolist(),groups=group_choices(t,a),individual=t.u[:,:,a].argmax(-1).tolist(),utilities=t.u[:,:,a].tolist())
        if len(examples)==3:break
    assert {"open","clair"}<=examples.keys()
    # Coarsening every observation into one group equals open. One scenario per key equals per-scenario maximization.
    from types import SimpleNamespace
    rng=np.random.default_rng(62010);q=rng.normal(size=(4,1,8,8))
    collapsed=SimpleNamespace(u=q,keys=np.zeros((4,8,3),int))
    o,c,_=reductions(collapsed);assert np.allclose(o,c)
    collapsed.keys[:,:,0]=np.arange(4)[:,None]
    o,c,_=reductions(collapsed);assert np.allclose(c,q.max(-1).mean((0,1)))
    # Isolated goal, blocked move and both sensors None on a separate pair with unchanged public root.
    grids=[["#####","#A#B#","#####"]]*2
    board,kind=nums(grids[0]);res=np.array([(1,1,1),(7,5,0)],np.int32)
    t=evaluate_worlds([board,board],kind,6,8,res);checked+=check_native(t,grids,res)
    # One hidden gate flips the nearest-F reading following NORTH while the entire new window is identical.
    h,w=7,13;pair=np.zeros((2,h,w),np.uint8)
    pair[:,1,2:11]=pair[:,5,2:11]=pair[:,1:6,2]=pair[:,1:6,10]=pair[:,3,1]=1
    pair[0,1,7]=0;pair[1,5,7]=0;kind=np.zeros((h,w),np.uint8);kind[3,10]=1
    pos=3*w+2;goal=3*w+1
    grids=[rendered(z,kind,pos,goal) for z in pair]
    t=evaluate_worlds(pair,kind,pos,goal,rr)
    assert t.keys[0,0,0]==t.keys[1,0,0] and t.keys[0,0,1]!=t.keys[1,0,1] and t.keys[0,0,2]==-1
    checked+=check_native(t,grids,rr)
    # Exact survival counterexample proposed by the independent reviewer.
    rescue=["#F.R#","##A##","##.B#"];boards,kinds=nums(rescue)
    t=evaluate_worlds([boards],kinds,7,13,np.array([(2,10,0),(10,1,0)]))
    lives=[]
    for fuel,health in ((2,10),(10,1)):
        per=[]
        for b in MOVES:
            e=Environment(Level.parse("\n".join(["CT-M-reserve",f"{fuel} {health}",*rescue])))
            e.step(MOVES[0]);e.step(b);per.append(int(e.status is Status.RUNNING))
        lives.append(per)
    assert np.mean(lives,axis=0).max()==.5 and np.max(lives,axis=1).mean()==1.
    checked+=check_native(t,[rescue],np.array([(2,10,0),(10,1,0)]))
    mixed=np.array([[-20.]*8,[2.,0,0,0,0,0,0,0,]])
    q=SimpleNamespace(u=np.broadcast_to(mixed[None,:,None,:],(1,2,8,8)),keys=np.zeros((1,8,3),int))
    oo,cc,_=reductions(q);assert np.all(oo==-9.) and np.all(cc==-9.)
    save("CT-M-result.json",dict(examples=examples,panels=roots,native_pairs=checked,seed=62010,reviewer_survival=lives,terminal_mixture=-9))
