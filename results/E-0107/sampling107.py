"""Independent check using the historical loaders on original NPZ. Does not fit a network."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import zipfile
import numpy as np
from core107 import H,N,Q,F,OUT,MARK,read,pinned,sha,digest,bind,check,engine,select,decode,SEED
from fitting107 import SITES,LATER,Stream,registered

def main():
    torch,_,_=engine()
    reg=registered()
    with zipfile.ZipFile(OUT/"before-w28-a26.zip") as z:
        source=z.read("registered/elite_initializer.py")
    check(sha(source)==read(pinned(N/"registration.json"))["driver"],"Original sampler")
    load,draw=select(source.decode("utf8"),["load","draw"],dict(OUT=N,np=np,BATCH=96,read=read,digest=digest,FOLDER=F/"family-frontier"))
    from hashlib import blake2b
    datasets,mix=select(pinned(F/"achieved_elite.py").read_text("utf8"),["datasets","draw_mixed"],dict(original=SimpleNamespace(load=load),read=read,
                OUT=Q,MAPS=F/"achieved-goals",np=np,digest=digest,base_draw=draw,blake2b=blake2b))
    native,fams,bounds,extra,nested,offsets=datasets()
    current=Stream("A-old-old",arrays=False)
    check(fams==current.families and nested==current.nested and np.array_equal(bounds,current.edges) and
         np.array_equal(offsets,current.offsets),"Family hierarchy or orientation boundaries changed")
    size=len(native["grids"])
    extra_size=len(extra["packed_grid"])
    check(size==current.n==168744 and extra_size==274184,"Row count")
    del native,extra
    rng=np.random.default_rng(SEED)
    trace={}
    for label,grid,folder in (("W-old",SITES,N/"models/warm"),("A-old-old",LATER,Q/"achieved-more/models/warm")):
        h=hashlib.sha256()
        result={}
        for i in range(1 if label=="W-old" else 8193,grid[-1]+1):
            idx=draw(rng,fams,bounds) if label=="W-old" else mix(rng,fams,bounds,size,nested,offsets)
            h.update(idx.astype("<i8").tobytes())
            if i in grid:result[i]=h.hexdigest()
        state=decode(pinned(folder/"state.pt").read_bytes())
        check(state["step"]==grid[-1] and state["rng"]==rng.bit_generator.state,"Not at exact historical budget")
        trace[label]=dict(predicted_cumulative_index_hashes=result,verified_legacy_rng=grid[-1],rng=state["rng"])
        print(label,"complete",grid[-1],h.hexdigest(),flush=True)
    bind(H/"sampling.json",dict(code=digest(Path(__file__)),registration=reg,native_rows=size,goal_rows=extra_size,
          legacy_loader_and_boundaries_equal=True,trace=trace,
          caveat="Derived from published code and old arrays. A raw historical per-update index log is unavailable."))

if __name__=="__main__":main()
