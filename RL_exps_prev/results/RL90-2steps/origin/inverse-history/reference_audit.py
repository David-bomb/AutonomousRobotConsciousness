"""Use the original topology C++ constructor to verify the independent baseline port."""
import ctypes
from hashlib import sha256
import json
from banks import HERE,SUITE,save
from learn_rank import stream
from runtime_local import np,previous
def main():
    source=SUITE/"transfer/topology/experiment/topo.cpp"
    digest=sha256(source.read_bytes()).hexdigest()
    assert digest=="19ba46168a2e48b41fb678ef56080553be2e0e2a5a9e0cf62a0d76e9f7c7e892"
    dll=ctypes.CDLL(str(HERE/"reference.dll"));fn=dll.original_origin
    ints=np.ctypeslib.ndpointer(dtype="int32",flags="C_CONTIGUOUS");flt=np.ctypeslib.ndpointer(dtype="float64",flags="C_CONTIGUOUS")
    fn.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*4),ints,ints,ints,flt];fn.restype=None
    count=0;mismatch=[]
    for geom,v,ev,start,t in stream("cal"):
        c,local,info,feas,post,sites=ev;w=len(v.memory[0]);h=len(v.memory)
        p=v.position[0]+v.position[1]*w;dx,dy=v.last_move.value if v.moved else (0,0)
        readings=np.array([*previous(v),-1,-1],np.int32);stocks=np.array([v.fuel,v.health],np.int32);out=np.empty(3,float)
        # The predecessor constructor uses the previous position. The pair is
        # copied for later topology inference and does not enter this constructor's BFS.
        fn("".join(v.memory).encode(),w,h,p,p-dx-dy*w,sites,readings,stocks,out)
        expect=[info[0],info[1],np.exp(-.20*info[2])]
        if not np.allclose(out,expect,rtol=0,atol=1e-12):mismatch.append(dict(geometry=geom,step=t,reference=out.tolist(),implementation=np.asarray(expect).tolist()))
        count+=1
    save(HERE/"reference-check.json",dict(source=str(source),sha256=digest,n=count,mismatches=mismatch));print(count,len(mismatch))
if __name__=="__main__":main()
