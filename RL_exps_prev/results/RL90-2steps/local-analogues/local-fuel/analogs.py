from functools import lru_cache
import ctypes as ct,os,itertools,json,time,sys
import numpy as np
try:from .common import HERE,SOURCE,read,write,sha
except ImportError:from common import HERE,SOURCE,read,write,sha
MODES=("full","window","no_previous","no_service","no_parity")
@lru_cache(1)
def native():
    dll=ct.CDLL(str(HERE/"analogues.dll"));car=ct.c_char_p;integer=ct.c_int
    intvec=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS");real=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    dll.add_grid.argtypes=[car,integer,integer,integer];dll.store_index.argtypes=[car];dll.load_index.argtypes=[car]
    dll.query.argtypes=[car,intvec,integer,real,intvec];return dll
@lru_cache(1)
def loaded(name="index.bin"):
    rc=native().load_index(os.fsencode(HERE/name));assert rc>0;return rc
def offset(v,icon):
    x,y=v.position;sites=[(i-x,j-y) for j,row in enumerate(v.memory) for i,c in enumerate(row) if c==icon]
    if not sites:return (100,100)
    r=min(u*u+w*w for u,w in sites);best=[s for s in sites if s[0]**2+s[1]**2==r]
    return best[0] if len(best)==1 else (100,100)
def encode(v,old):
    x,y=v.position;w=len(v.memory[0]);h=len(v.memory)
    patch="".join(v.memory[j][i] if 0<=i<w and 0<=j<h else "#" for j in range(y-3,y+4) for i in range(x-3,x+4))
    assert len(patch)==49 and all(patch[j*7+i]!="?" for j in (2,3,4) for i in (2,3,4))
    dx,dy=v.last_move.value;df,dr=v.fuel_distance,v.repair_distance
    args=np.array([-dx,-dy,df,dr,old[0]-df,old[1]-dr,x,y,w,h,v.dx,v.dy,*offset(v,"F"),*offset(v,"R")],np.int32)
    return patch.encode(),args
def query(patch,args,mode=0):
    p=np.zeros(8);stats=np.zeros(4,np.int32);assert native().query(patch,args,mode,p,stats)>=0
    return p,stats
def build(n):
    p=HERE/("pilot.bin" if n==800 else "index.bin");start=time.perf_counter();native().clear_index()
    assert n in (800,4000);entries=[];cells=0;training=read(HERE/"training.json")
    with SOURCE.open(encoding="utf8") as f:
        for i,s in enumerate(itertools.islice(f,6000,6000+n)):
            r=json.loads(s);grid=r["grid"];assert r["geometry"]==training[i][1]
            num=native().add_grid("".join(grid).encode(),len(grid[0]),len(grid),i);assert num>0;cells+=num;entries.append(num)
    tmp=p.with_suffix(".partial");assert native().store_index(os.fsencode(tmp))==cells;tmp.replace(p)
    info=dict(rows=n,cells=cells,per_geometry=entries,bytes=p.stat().st_size,seconds=time.perf_counter()-start,sha=sha(p))
    write(HERE/("pilot-build.json" if n==800 else "index-build.json"),info)
    print(n,cells,info["bytes"],info["seconds"],info["sha"],flush=True)
if __name__=="__main__":build(int(sys.argv[1]))
