"""Portable adapter for the published closed-loop-worlds binary and shared survey path table."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
from maze.interface import Observation,Move
HERE=Path(__file__).resolve().parent
DIP=Path(os.environ.get("DIPLOM_ROOT","C:/Users/David/University/Diplom"))
MOVES=tuple(Move)
@lru_cache(1)
def native():
    lib=ct.CDLL(str(HERE/"world_draw.dll"))
    lib.read_paths.argtypes=[ct.c_char_p];assert lib.read_paths(os.fsencode(DIP/"results/RL90-2steps/survey/paths.bin"))>0
    lib.draw_worlds.argtypes=[ct.c_char_p]+[ct.c_int]*12+[ct.c_uint]+[ct.c_void_p]*4+[ct.c_int]*2
    return lib

def draw(v,pair,maximum=4,tally=False):
    w,h=len(v.memory[0]),len(v.memory);x,y=v.position;p=y*w+x;lx,ly=v.last_move.value if v.moved else (0,0)
    assert 1<=maximum<=16
    worlds=np.zeros((maximum,w*h),np.uint8);styles=np.zeros(maximum,np.int32);stats=np.zeros(7,np.int32);votes=np.zeros((6,9),np.float64)
    rc=native().draw_worlds("".join(v.memory).encode(),w,h,p,p-lx-w*ly,p+v.dx+w*v.dy,v.fuel_distance,v.repair_distance,
                     *(-1 if q is None else q for q in pair),v.fuel,v.health,128,291136201,
                     votes.ctypes.data,stats.ctypes.data,worlds.ctypes.data,styles.ctypes.data,maximum,int(tally))
    assert rc==1
    return [(m.tobytes(),int(s)) for m,s in zip(worlds[:stats[2]],styles)],stats,votes

def unpack(data):
    d=dict(data);old=tuple(d.pop("pair"))
    for k in ("memory","position","window"):d[k]=tuple(d[k])
    if d["last_move"] is not None:d["last_move"]=MOVES[d["last_move"]]
    return Observation(**d),old
