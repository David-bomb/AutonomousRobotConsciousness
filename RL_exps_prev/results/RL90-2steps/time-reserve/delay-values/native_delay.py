"""Public view encoder plus separately named training-only calls to the native library."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; WIDTH=1923; MOVES=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)); INF=10**8
integer=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');byte=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');short=np.ctypeslib.ndpointer(np.uint16,flags='C_CONTIGUOUS')
@lru_cache(1)
def lib():
    dll=ct.CDLL(str(HERE/'reserve.dll'));ci=ct.c_int;cp=ct.c_char_p
    dll.delay_input.argtypes=[cp,ci,ci,ci,integer,integer,integer,ci,ci,ci,byte,integer];dll.delay_input.restype=None
    dll.delay_oracle.argtypes=[cp,*([ci]*7),integer];dll.delay_oracle.restype=None
    dll.delay_samples.argtypes=[cp,*([ci]*4),byte,ci,ci,ct.c_uint,ci,byte,short,integer];dll.delay_samples.restype=ci;return dll
@lru_cache(1024)
def places(m,g):
    w=len(m[0]);return np.array([y*w+x for c in 'FR' for y,s in enumerate(m) for x,v in enumerate(s) if c==v]+[g],np.int32)
@lru_cache(1024)
def inputs(v,h):
    w=len(v.memory[0]);p=v.position[0]+w*v.position[1];s=places(v.memory,p+v.dx+w*v.dy);now=np.array((v.fuel_distance,v.repair_distance),np.int32);old=np.array([-1 if i is None else i for i in h],np.int32);last=MOVES.index(v.last_move.value) if v.moved else 8
    x=np.empty(WIDTH,np.uint8);pm=np.empty(8,np.int32);lib().delay_input(''.join(v.memory).encode(),w,len(v.memory),p,s,now,old,last,v.fuel,v.health,x,pm);return x,pm
def oracle(r,e):
    g=r['grid'];w=len(g[0]);o=np.empty((8,11),np.int32);lib().delay_oracle(''.join(g).encode(),w,len(g),e.position[0]+w*e.position[1],e.fuel,e.health,e.steps,e.limit,o);return o
def samples(r,seed,actions=b'',urgent=-1,cap=44):
    if urgent is None:urgent=-1
    g=r['grid'];x=np.empty((cap,WIDTH),np.uint8);y=np.empty((cap,8),np.uint16);m=np.empty((cap,18),np.int32);a=np.frombuffer(actions,np.uint8)
    n=lib().delay_samples(''.join(g).encode(),len(g[0]),len(g),r['fuel'],r['health'],a,len(a),urgent,seed,cap,x,y,m);return x[:n],y[:n],m[:n]
