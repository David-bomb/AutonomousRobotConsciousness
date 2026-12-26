"""Учебные физические префиксы и привилегированные ответы. Политика этот модуль не импортирует."""
import ctypes as ct
from hashlib import sha256
from importlib import import_module
import json
import sys
import time
import numpy as np
import arrival_policy as pol
from banks import HERE,SEED,put,rows,sha
from maze.environment import Environment,Status
from maze.levels import Level
from spatial_model import WIDTH,lib as spatial,sites as ordered_sites
import torch

native=ct.CDLL(str(HERE/"margin_teacher.dll"))
native.setup.argtypes=[ct.c_char_p,ct.c_int,ct.c_int]
native.labels.argtypes=[ct.c_int,ct.c_int,ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.int16)]
native.labels.restype=None
Teacher=import_module("results.RL-2steps.shared.teacher").Teacher
SAMPLES=HERE/"samples"
CHUNK=40


def level(row):
    return Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))


def prepare(l):
    assert native.setup("".join(l.grid).encode(),len(l.grid[0]),len(l.grid))==0


def targets(e):
    y=np.empty((8,5,4),np.int16)
    native.labels(e.position[0]+len(e.level.grid[0])*e.position[1],e.fuel,e.health,e.steps,y)
    return y


def raw_image(v,pair):
    w=len(v.memory[0]);x,y=v.position;p=y*w+x
    ids=ordered_sites(v.memory,p+v.dx+w*v.dy)
    now=np.array([v.fuel_distance,v.repair_distance],np.int32)
    old=np.array([-1 if d is None else d for d in pair],np.int32)
    dx,dy=v.last_move.value if v.moved else (0,0)
    z=np.empty((2,WIDTH),np.uint8);order=np.empty((2,8),np.int32)
    board="".join(v.memory).encode()
    for j in (0,1):
        spatial.spatial_input(board,w,len(v.memory),p,ids,now,old,dx,dy,v.fuel,v.health,j,z[j],order[j])
    return z,order


@torch.inference_mode()
def signs(images,orders):
    result=[]
    net=pol.previous.image().net
    for i in range(0,len(images),128):
        z=np.concatenate(images[i:i+128]);a=np.concatenate(orders[i:i+128])
        q=net(torch.from_numpy(z)).softmax(2).numpy()[:,:,0]
        r=np.take_along_axis(q,a,axis=1).reshape(-1,2,8).transpose(0,2,1)
        result.append(r.astype(np.float16))
    return np.concatenate(result)


def check_teacher(e,t,y):
    from maze.grid import destination
    first=list(t.sites)
    assert [t.sites[s] for s in first]==list("FFRRB")
    count=0
    for a,move in enumerate(pol.MOVES):
        q=destination(e.level.grid,e.position,move)
        for j,site in enumerate(first):
            if q is None or (q in t.sites and q!=site):
                assert y[a,j,0]==9999 and y[a,j,1]==-1
                continue
            lengths=[1] if q==site else [1+t.legs[site][q,par] for par in (0,1) if (q,par) in t.legs[site]]
            assert y[a,j,0]==min(lengths,default=9999)
            for side in (1,2):
                if j==4 and side==2:continue
                margin=int(y[a,j,side])
                for ticks in {0,2,4,2*max(0,margin),2*max(0,margin+1)}:
                    viable=False
                    for d in lengths:
                        pre=ticks if side==1 else 0
                        post=ticks if side==2 else 0
                        before=d+pre
                        f=e.fuel-before
                        hp=e.health-(e.steps%2+before)//2
                        if before>min(e.fuel,2*e.health-e.steps%2):continue
                        f=(100 if j<2 else f)-post
                        hp=(100 if 2<=j<4 else hp)-post//2
                        remain=t.remaining(site,f,hp,e.steps+before+post)
                        viable|=remain<10**8 and e.steps+before+post+remain<=e.limit
                    assert viable==(margin*2>=ticks),(e.level.name,e.steps,a,j,side,ticks,margin)
                    count+=1
    return count


def guide(y,mask,rng,noise):
    dist=y[:,:,0].astype(float);viable=y[:,:,1]>=0
    strength=np.minimum(y[:,:,1],12)*.8+np.minimum(y[:,:,2],12)*.35
    merit=np.where(viable,12+strength/10-dist/43,-dist/30)
    merit[~mask]=-1e5
    site=int((merit.max(0)+rng.normal(0,.12,5)*noise).argmax())
    best=dist[mask,site].min()
    q=merit[:,site]+2.5*(dist[:,site]==best)+noise*rng.normal(0,.6,8)
    return int(np.where(mask,q,-1e6).argmax())


def one(index,row,bag):
    l=level(row);prepare(l)
    teacher=Teacher(l) if index%103==0 else None
    rng=np.random.default_rng(SEED+index)
    visited=set();routes=[]
    counts=0
    for route in range(2):
        e=Environment(l,health_period=2);pair=(None,None);acts=[]
        protocol="teacher exploration" if not route else "fuel-strict" if index%8==0 else "visible navigation"
        while e.status is Status.RUNNING and not (e.refuels or e.repairs) and e.steps<72:
            v=e.view
            x,mask=pol.observation(v,pair)
            y=targets(e)
            if teacher and e.steps in (0,7) and route==0:counts+=check_teacher(e,teacher,y)
            # The training distribution contains physically obtained early states. At drive time the stricter
            # inherited service-window gate decides automatically whether the correction is allowed.
            if (e.steps<4 or e.steps%2==0) and (v,pair) not in visited:
                visited.add((v,pair));image,order=raw_image(v,pair)
                bag["x"].append(x.astype(np.float16));bag["mask"].append(mask);bag["y"].append(y)
                bag["image"].append(image);bag["perm"].append(order)
            own=guide(y,mask,rng,0. if not route else .8)
            if protocol=="fuel-strict":
                a=int(pol.reference(v,pair).argmax())
            elif protocol=="visible navigation" and rng.random()<.84:
                df,dr=v.fuel_distance,v.repair_distance
                kind=0 if (v.fuel-df)<(2*v.health-dr) else 1
                cols=slice(2*kind,2*kind+2)
                site=int(x[mask][:,cols,19].mean(0).argmin())+2*kind
                advance=.8*x[:,site,20]+.5*x[:,site,23]+.22*x[:,site,18]-.5*x[:,site,13]
                a=int(np.where(mask,advance+rng.normal(0,.4,8),-1e6).argmax())
            else:
                a=own if rng.random()>.12 else int(rng.choice(np.flatnonzero(mask)))
            pair=(v.fuel_distance,v.repair_distance);acts.append(a);e.step(pol.MOVES[a])
        routes.append(dict(mode=protocol,actions=bytes(acts).hex(),steps=e.steps,status=e.status.name,
                       refuels=e.refuels,repairs=e.repairs,final=[*e.position,e.fuel,e.health]))
    pol.observation.cache_clear();pol.reference.cache_clear()
    return dict(name=row["name"],geometry=row["geometry"],states=len(visited),crosschecks=counts,routes=routes)


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    SAMPLES.mkdir(exist_ok=True);maps=rows("fit")
    begin=time.monotonic()
    for off in range(0,len(maps),CHUNK):
        out=SAMPLES/f"states-{off:04}.npz"
        manifest=out.with_suffix(".json")
        if manifest.is_file():
            assert out.is_file() and sha(out)==json.loads(manifest.read_bytes())["sha256"]
            continue
        bag={k:[] for k in ("x","mask","y","image","perm")}
        meta=[one(i,maps[i],bag) for i in range(off,min(off+CHUNK,len(maps)))]
        sign=signs(bag.pop("image"),bag.pop("perm"))
        with out.open("wb") as stream:
            np.savez_compressed(stream,x=np.stack(bag["x"]),mask=np.stack(bag["mask"]),y=np.stack(bag["y"]),sign=sign)
        put(manifest,dict(file=out.name,sha256=sha(out),states=len(sign),maps=meta))
        print("samples",off+len(meta),len(sign),round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    main()
