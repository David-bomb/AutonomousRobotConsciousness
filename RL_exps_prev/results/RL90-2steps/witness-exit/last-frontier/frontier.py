"""Public frontier query. SDK-free ABI uses an ordinary ASCII memory and two stock values."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
P=Path(__file__).resolve().parent
@lru_cache(1)
def native():
    lib=C.CDLL(str(P/'frontier.dll'));lib.frontier_eval.argtypes=[C.c_char_p]+[C.c_int]*6+[C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
    return lib
def query(mem,w,h,p,b,fuel,hp):
    n=w*h;meta=(C.c_int*12)();rows=(C.c_int*(12*8*n))();cc=(C.c_ubyte*n)();pairs=(C.c_int*64)()
    count=native().frontier_eval(mem,w,h,p,b,fuel,hp,meta,rows,8*n,cc,pairs);assert count>=0,(count,w,h,p,b)
    rr=[tuple(rows[i:i+12]) for i in range(0,12*count,12)]
    return tuple(meta),rr,bytes(cc),[tuple(pairs[i:i+4]) for i in range(0,4*meta[1],4)]
def rank(rows,col=10):
    pool=[r for r in rows if r[col] and r[7]>=0];return min(pool,key=lambda r:(r[3]+1+r[4],r[0],r[1])) if pool else None
