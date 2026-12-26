"""Z-GRID: compare raster requirements with the native movement rule, without episodes."""
from common import start,write
from segments import template,OFFSETS
from policy import MOVES
from maze.grid import destination
import numpy as np


def main():
    out=start("Z-GRID",dict(seed=45001,trials=16))
    rng=np.random.default_rng(45001)
    checked=0;blocked=0
    for i in range(16):
        h,w=7+i%3,8+i%4
        cells=np.where(rng.random((h,w))<.2,"#",".") if i else np.full((h,w),".")
        grid=tuple("".join(row) for row in cells)
        s,e,a,n,required,centres,_,_=template(h,w)
        wall=np.r_[(cells=="#").ravel(),False]
        for j in np.flatnonzero(~wall[s]):
            point=(int(s[j]%w),int(s[j]//w))
            for _ in range(n[j]):
                point=destination(grid,point,MOVES[a[j]])
                if point is None:
                    break
            expected=not wall[required[j]].any()
            assert expected==(point is not None)
            if point is not None:
                assert point==(e[j]%w,e[j]//w)
            real=required[j][required[j]!=h*w]
            assert len(real)==len(set(real)) and s[j] not in real
            checked+=1;blocked+=not expected
    write(out/"result.json",dict(segments=checked,blocked=blocked,mismatches=0))
    print(checked,blocked)


if __name__=="__main__":
    main()
