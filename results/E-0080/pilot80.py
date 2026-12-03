import math
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp,softmax
from store80 import HERE,start,end
from sensor_policy import BITS,CROSS,PAIRS,OFF,BlindView,geometry
from maze.grid import destination,wave,cell
from maze.interface import Move

def main():
    clock=start("P01",{"seed":8001})
    left=("#######","#..F..#","#.#####","#.#####","#.#####","#.....#","#######")
    right=tuple(r[::-1] for r in left)
    startp=(3,5)
    results=[]
    views=[]
    for grid in (left,right):
        grid=(*grid[:5],grid[5][:5]+"B"+grid[5][6:],grid[6])
        dist={p:d for p,d,_ in wave(grid,[(3,1)])}
        d=dist[startp]
        window=tuple("".join(cell(grid,x,y) for x in range(2,5)) for y in range(4,7))
        memory=[list("???????") for _ in grid]
        memory[1][3]="F"
        for iy,line in enumerate(window):
            memory[4+iy][2:5]=list(line)
        v=BlindView(tuple("".join(r) for r in memory),window,startp,2,0,d,None,None,None)
        views.append(v)
        reducing=[m.name for m in Move if (q:=destination(grid,startp,m)) and dist[q]==d-1]
        results.append({"grid":grid,"d":d,"decreasing":reducing})
    assert views[0]==views[1] and np.array_equal(geometry(views[0]),geometry(views[1]))
    assert results[0]["decreasing"]==["WEST"] and results[1]["decreasing"]==["EAST"]
    bits=BITS[:15,:4]
    size=bits.sum(1)
    theta=minimize_scalar(lambda t:logsumexp(t*size)-2*t,method="brent").x
    unary=softmax(theta*size)
    energy=np.zeros(15)
    for i,j in PAIRS:
        if j<4:
            energy+=(12 if (i,j) in ((0,1),(2,3)) else -12)*bits[:,i]*bits[:,j]
    joint=softmax(energy)
    true=[2,11]  # 0011 and 1100, index = mask - 1
    nll=lambda p:float(-np.log(p[true]).mean())
    assert np.allclose(unary@bits,.5,atol=1e-6) and np.ptp(joint@bits)<1e-8
    # При симметрии все четыре команды имеют одинаковую вероятность попадания.
    end("P01",clock,dict(conflict=results,identical_view=True,
        distribution={"unary_nll":nll(unary),"pair_nll":nll(joint),
        "unary_marginals":(unary@bits).tolist(),"pair_marginals":(joint@bits).tolist(),
        "expected_membership_any_action":.5,"tie_action":0},
        route={"method":"manual","initial_fuel":3,"initial_health":2,"corridor":"FA.F.B",
               "via_farther":"EEEE: SUCCESS on step 4","via_nearest":"WEEE: BROKEN on step 4"}))
if __name__=="__main__":
    main()

