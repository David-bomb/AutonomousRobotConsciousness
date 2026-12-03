"""Ordinary input -> deterministic posterior -> canonical simulated W9 trajectories."""
import ctypes as ct, hashlib, json, os, sys, time
from copy import copy
from functools import lru_cache
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
LAB=Path(os.environ.get('LAB_ROOT','C:/Users/David/pers_projects/Codex_research_lab'))
DIP=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))
FAM=DIP/'results/RL90-2steps/directions/family-fuel'
sys.path[:0]=[str(DIP),str(FAM)]
from maze.environment import Environment,Status
from maze.levels import Level
from maze.interface import Move,Observation
import torch
torch.set_num_threads(1)
MOVES=tuple(Move)
SURVEY=LAB/'projects/diplom-rl90/survey'
NATIVE=HERE/'native'
def save(p,d):
    q=p.with_suffix('.partial');q.write_text(json.dumps(d,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8');q.replace(p)
@lru_cache(1)
def parent():
    from fuel_entry import load
    return load((FAM/'selection.json').read_bytes()).parent
@lru_cache(8192)
def decide(v,pair):return int(parent().scores(v,pair).argmax())
def make_environment(row):
    return Environment(Level.parse('\n'.join([row['name'],f'{row["fuel"]} {row["health"]}',*row['grid']])))
def pack(v,h):
    return dict(memory=v.memory,window=v.window,position=v.position,dx=v.dx,dy=v.dy,fuel_distance=v.fuel_distance,
                repair_distance=v.repair_distance,fuel=v.fuel,health=v.health,last_move=MOVES.index(v.last_move) if v.last_move else None,moved=v.moved,pair=h)
def unpack(d):
    d=dict(d);h=tuple(d.pop('pair'))
    for k in ('memory','position','window'):d[k]=tuple(d[k])
    if d['last_move'] is not None:d['last_move']=MOVES[d['last_move']]
    return Observation(**d),h
@lru_cache(1)
def native():
    return load_native(NATIVE/'world_draw.dll',True)
def load_native(p,extended):
    lib=ct.CDLL(str(p));I=ct.c_int;P=ct.c_void_p
    lib.read_paths.argtypes=[ct.c_char_p];assert lib.read_paths(os.fsencode(NATIVE/'paths.bin'))>0
    common=[ct.c_char_p]+[I]*12+[ct.c_uint,P,P]
    lib.capacity_worlds.argtypes=common
    if extended:
        lib.draw_worlds.argtypes=common+[P,P,I,I]
        lib.open_tail.argtypes=[ct.c_char_p,I,I];lib.open_tail.restype=P
        lib.tail.argtypes=[P,I,I,I,I];lib.close_tail.argtypes=[P];lib.close_tail.restype=None
    return lib
def inputs(v,pair):
    w=len(v.memory[0]);h=len(v.memory);x,y=v.position;p=y*w+x
    lx,ly=v.last_move.value if v.moved else (0,0)
    return (''.join(v.memory).encode(),w,h,p,p-lx-w*ly,p+v.dx+w*v.dy,v.fuel_distance,v.repair_distance,
            *(-1 if z is None else z for z in pair),v.fuel,v.health,128,291136201)
def draw(v,pair,maximum=4,tally=False):
    args=inputs(v,pair);_,w,h,*_=args
    assert 1<=maximum<=16
    maps=np.zeros((maximum,w*h),np.uint8);styles=np.zeros(maximum,np.int32)
    stats=np.zeros(7,np.int32);votes=np.zeros((6,9),np.float64)
    assert native().draw_worlds(*args,votes.ctypes.data,stats.ctypes.data,maps.ctypes.data,styles.ctypes.data,maximum,int(tally))==1
    return [(m.tobytes(),int(s)) for m,s in zip(maps[:stats[2]],styles)],stats,votes
def simulated(flat,v,pair):
    w=len(v.memory[0]);x,y=v.position;g=tuple(flat[i:i+w].decode() for i in range(0,len(flat),w))
    assert all(a=='?' or a==b for aa,bb in zip(v.memory,g) for a,b in zip(aa,bb))
    lvl=Level('public-completion',g,v.position,(x+v.dx,y+v.dy),v.fuel,v.health)
    e=Environment(lvl);e._memory.grid=v.memory;e.last_move=v.last_move;e.moved=v.moved
    assert e._observe()==v
    dx,dy=v.last_move.value if v.moved else (0,0);old=(x-dx,y-dy)
    assert all(expected is None or e._lengths[s].get(old)==expected for s,expected in zip('FR',pair))
    return e
def rollout(v,pair,own,alt,maximum,skip=0):
    start=time.perf_counter();assert decide(v,pair)==own and alt!=own
    worlds,stats,_=draw(v,pair,maximum);w=len(v.memory[0]);h=len(v.memory);out=[]
    for flat,style in worlds[skip:]:
        e0=simulated(flat,v,pair);handle=native().open_tail(flat,w,h);traces=[]
        try:
            for phase in (0,1):
                for first in (own,alt):
                    e=copy(e0);e._memory=copy(e0._memory);e.steps=phase
                    prior=pair;actions=[];tails=[];outcomes=[]
                    for t in range(1,25):
                        if e.status==Status.RUNNING:
                            o=e.view;a=first if t==1 else decide(o,prior)
                            prior=(o.fuel_distance,o.repair_distance)
                            e.step(MOVES[a]);actions.append(a)
                        if t in (1,8,16,24):
                            x,y=e.position
                            ok=e.status==Status.SUCCESS or (e.status==Status.RUNNING and bool(native().tail(handle,y*w+x,e.fuel,e.health,e.steps%2)))
                            tails.append(int(ok));outcomes.append(e.status.name)
                    assert tails==sorted(tails,reverse=True)
                    traces.append(dict(first=first,phase=phase,actions=bytes(actions).hex(),tail=tails,observed=outcomes))
        finally:native().close_tail(handle)
        out.append(dict(geometry=hashlib.sha256(flat).hexdigest(),style=style,flat=flat.decode(),traces=traces))
    return dict(seconds=time.perf_counter()-start,stats=stats.tolist(),worlds=out)
