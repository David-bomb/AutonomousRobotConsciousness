"""Проверка выпущенного ядра по полному перебору маленьких искусственных карт."""
import ctypes
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

from review_examples import completions


HERE=Path(__file__).resolve().parent
BRANCH=HERE.parent


def main():
    original=sha256((BRANCH/"path_kernel.dll").read_bytes()).hexdigest()
    dll=ctypes.CDLL(str(BRANCH/"path_kernel.dll"))
    kernel=dll.path_scores
    kernel.argtypes=[ctypes.c_char_p,*([ctypes.c_int]*7),ctypes.c_void_p,ctypes.c_void_p]
    kernel.restype=ctypes.c_int
    n=tight=positives=0
    cases=[(["A.?F.R",".##...","...B.."],(0,0)),
           (["F.A.F","#####","R...B"],(2,0)),
           (["F.A.R"],(0,0)),
           (["A#","?F"],(0,0)),
           (["A..??F","..??#?","R.?..B"],(0,0)),
           (["#F?.?R","A.??..","..#?FB"],(0,1)),
           (["A..B","...#"],(0,0))]
    for grid,pos in cases:
        worlds=completions(grid,pos)
        readings={tuple(t[k]["distance"] for k in "FR") for t in worlds}
        options=[{d[k] for d in readings}|{None,0,1} for k in (0,1)]
        h,w=len(grid),len(grid[0])
        cells="".join(grid)
        start=pos[1]*w+pos[0]
        goal=cells.find("B")
        if goal<0:
            goal=start
        for pair in product(*options):
            scores=(ctypes.c_float*(2*8*14))()
            meta=(ctypes.c_int*16)()
            assert kernel(cells.encode(),h,w,start,goal,*(-1 if d is None else d for d in pair),-1,scores,meta)==0
            n+=1
            eligible=[world for world in worlds if tuple(world[k]["distance"] for k in "FR")==pair]
            assert not meta[9] or eligible,(grid,pair)
            if meta[10]:
                tight+=1
                assert eligible
            for k,letter in enumerate("FR"):
                allowed={int(a) for world in eligible for a in world[letter]["first"] if a!="start"}
                masses=[scores[(8*k+a)*14+10] for a in range(8)]
                supported={a for a,m in enumerate(masses) if m>0}
                assert supported<=allowed,(grid,pair,letter,supported,allowed)
                positives+=len(supported)
                if supported:
                    assert abs(sum(masses)-1)<1e-5
                if meta[10]:
                    fully_open=worlds[-1][letter]["first"]
                    counts=[fully_open.get(str(a),0) for a in range(8)]
                    denom=sum(counts) or 1
                    assert all(abs(count/denom-mass)<1e-6 for count,mass in zip(counts,masses))
    width=900
    wide=["B"+"."*(width-1),"A"+"."*(width-2)+"F","."*width]
    exact=completions(wide,(0,1))[0]["F"]["first"]
    out=(ctypes.c_float*(2*8*14))()
    meta=(ctypes.c_int*16)()
    assert kernel("".join(wide).encode(),3,width,width,0,width-1,-1,2*width-1,out,meta)==0
    count=sum(exact.values())
    assert count>10**308
    assert all(abs(out[a*14+10]-exact.get(str(a),0)/count)<1e-6 for a in range(8))
    assert original==sha256((BRANCH/"path_kernel.dll").read_bytes()).hexdigest()
    result=dict(sha256_dll=original,
                sha256_cpp=sha256((BRANCH/"path_kernel.cpp").read_bytes()).hexdigest(),
                grids=len(cases),reading_pairs=n,tight_pairs=tight,jointly_supported_actions=positives,
                spurious_joint_directions=0,wrong_tight_masses=0,wide_grid_width=width,wide_exact_count_digits=len(str(count)))
    with (HERE/sys.argv[1]).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print(result)


if __name__=="__main__":
    main()
