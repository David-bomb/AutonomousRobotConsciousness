"""Preregistered rectangle, group, deterministic tie and native mechanics fixtures."""
from dataclasses import fields
import time
from actor66 import *
from common66 import RUNS,PINS,Status,bank,begin,env_for,secure,setup,write


def probabilities(z):
    p=np.exp(z-z.max());return p/p.sum()


def geometry_gate(v):
    compositions=0
    for g in range(8):
        t=transform(v,g)
        assert np.array_equal(legal_moves(t)[PERM[g]],legal_moves(v))
        assert position(v.position[0]+v.dx,v.position[1]+v.dy,len(v.memory[0]),len(v.memory),g)==(t.position[0]+t.dx,t.position[1]+t.dy)
        assert t.fuel_distance==v.fuel_distance and t.repair_distance==v.repair_distance and t.moved==v.moved
        for h in range(8):
            idx=next(k for k in range(8) if np.array_equal(PERM[k],PERM[h][PERM[g]]))
            assert transform(t,h)==transform(v,idx)
            compositions+=1
        inv=next(h for h in range(8) if np.array_equal(PERM[h][PERM[g]],np.arange(8)))
        assert transform(t,inv)==v
    return compositions


def synthetic():
    a=BlindView(("F...R",".#...","....."),("###",".R#","..#"),(4,0),-3,2,7,13,MOVES[4],False)
    b=BlindView(("..B..","..#..",".....","..#..","....."),(".#.","...",".#."),(2,2),0,-2,None,None,None,None)
    return a,b


def equivariance(net,vs):
    checks=[];timing=[]
    for v in vs:
        start=time.perf_counter()
        o=Orbit(net);base=o.combined(v,range(1))
        single=time.perf_counter()-start
        start=time.perf_counter();o=Orbit(net);z=o.combined(v,range(8))
        grouped=time.perf_counter()-start
        assert np.array_equal(base,aggregate([base]*8))
        timing.append([single,grouped])
        for g in range(8):
            t=transform(v,g)
            aligned=o.combined(t,range(8))[PERM[g]]
            legal=legal_moves(v)
            diff=float(np.max(abs(aligned[legal]-z[legal])))
            dp=float(np.max(abs(probabilities(aligned)-probabilities(z))))
            singleton=sum(z==z.max())==sum(aligned==aligned.max())==1
            disagree=choose(z)!=choose(aligned,g)
            checks.append(dict(frame=g,logit=diff,probability=dp,singleton=bool(singleton),disagree=bool(disagree)))
    assert max(r["logit"] for r in checks)<1e-5 and not any(r["singleton"] and r["disagree"] for r in checks)
    return checks,timing


def motion(rows):
    from maze.grid import destination,wave
    selected=[]
    for symbol in ("F","R"):
        found=False
        for row in rows:
            native=env_for(row);s=native.position;view=BlindView.observe(native.view)
            if legal_moves(view).all():continue
            parent={s:(None,None)};queue=[s];target=None
            for pos in queue:
                previous,depth=parent[pos];depth=depth or 0
                if native.level.grid[pos[1]][pos[0]]==symbol and depth:
                    target=pos;break
                if depth>=3:continue
                for m in MOVES:
                    dst=destination(native.level.grid,pos,m)
                    if dst is not None and dst!=native.level.goal and dst not in parent:
                        parent[dst]=(pos,depth+1);queue.append(dst)
            if target is None:continue
            route=[];p=target
            while p!=s:
                q,_=parent[p];route.append(next(i for i,m in enumerate(MOVES) if m.value==(p[0]-q[0],p[1]-q[1])));p=q
            actions=[int(np.flatnonzero(~legal_moves(view))[0]),*reversed(route)]
            if any(native.level.grid[p[1]][p[0]]=="B" for p in (s,target)):continue
            for g in range(8):
                left=env_for(row)
                right=env_for(dict(row,grid=grid(row["grid"],g)))
                for a in actions:
                    assert transform(BlindView.observe(left.view),g)==BlindView.observe(right.view)
                    assert left.status is right.status is Status.RUNNING
                    left.step(MOVES[a]);right.step(MOVES[PERM[g,a]])
                    assert (left.status,left.steps,left.refuels,left.repairs,left.fuel,left.health)==(right.status,right.steps,right.refuels,right.repairs,right.fuel,right.health)
                assert transform(BlindView.observe(left.view),g)==BlindView.observe(right.view)
                assert left.refuels>0 if symbol=="F" else left.repairs>0
            selected.append(dict(name=row["name"],symbol=symbol,actions=actions,frames=list(range(8))))
            found=True;break
        assert found,symbol
    return selected


def main():
    out=begin("S00",["gate66.py"])
    setup()
    for path in PINS:secure(path)
    net=initial();save_model(net,8,out/"initial-D4.pt");save_model(net,1,out/"initial-F.pt")
    a,b=synthetic()
    assert transform(a,1).position==(2,4) and transform(a,1).last_move is MOVES[5]
    count=0
    for x,y in ((0,0),(4,0),(0,2),(4,2)):
        window=tuple("".join(a.memory[j][i] if 0<=i<5 and 0<=j<3 else "#" for i in range(x-1,x+2)) for j in range(y-1,y+2))
        fixture=BlindView(a.memory,window,(x,y),1-x,2-y,7,13,MOVES[4],False)
        count+=geometry_gate(fixture)
    count+=geometry_gate(b)
    assert transform(b,4)==b and np.array_equal(np.flatnonzero(legal_moves(b)),[1,3])
    z=Orbit(net).combined(b,range(8))
    assert z[1]==z[3] and choose(z)!=choose(z,4)
    trapped=BlindView((".B.","###","#.#","###"),("###","#.#","###"),(1,2),0,-2,None,None,None,None)
    assert not legal_moves(trapped).any()
    trap_scores=Orbit(net).combined(trapped,range(8))
    assert np.array_equal(probabilities(trap_scores),np.full(8,.125)) and choose(trap_scores)==0
    rows=bank("fit");native=motion(rows)
    real=BlindView.observe(env_for(rows[0]).view)
    vs=[a,b,real];checks,timing=equivariance(net,vs)
    sequences=[]
    env=env_for(rows[0]);orbit=Orbit(net)
    for t in range(12):
        if env.status is not Status.RUNNING:break
        v=BlindView.observe(env.view);g=t%8
        u=orbit.combined(v,range(8));w=orbit.combined(transform(v,g),range(8))[PERM[g]]
        if (u==u.max()).sum()==1:assert choose(u)==choose(w,g)
        a0=choose(u);env.step(MOVES[a0]);sequences.append((g,a0))
    write(out/"result.json",dict(fields=[f.name for f in fields(BlindView)],composition_checks=count,
          stabilizer=dict(scores=z.tolist(),original=choose(z),mirror_order=choose(z,4)),
          source_native_conditions=native,cold_single_and_eight_seconds=timing,equivariance=checks,
          switching=dict(name=rows[0]["name"],frames_and_commands=sequences),initial=sha(out/"initial-D4.pt")))


if __name__=="__main__":main()
