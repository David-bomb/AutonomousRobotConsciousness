"""V90-NATIVE-1. Compare actual DLLs and correction code with independent finite cases."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from v_math import graph,ranks,path,admission
from v_direction import geometry,evaluate,START,FUEL,GOAL

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE.parent),str(ROOT/"results/E-0018"),str(ROOT)]
import policy_impl as actual


def special(cells):
    ref=evaluate(cells)
    w,h=13,9
    board=np.asarray([[(x,y) in cells for x in range(w)] for y in range(h)],np.uint8)
    index=lambda p:p[1]*w+p[0]
    ss=[index(GOAL),index(FUEL)]
    law=actual.prev.analyze(board,index(START),np.array(ss,np.int32),np.array([0,1],np.int32),[index(START)])
    orders,features,masks,distances=law
    assert tuple(distances)==(12,-1)
    assert masks[1]==(1 if ref["first"]==(1,5) else 4)
    c=features[0]
    mass=np.exp(c[1])*orders[0]
    assert np.isclose(c[0],float(ref["B"]),atol=1e-12,rtol=0)
    assert np.isclose(mass[1,0],float(ref["required_F"]),atol=1e-12,rtol=0)
    assert np.isclose(mass[0,0],float(ref["incidental_F"]),atol=1e-12,rtol=0)
    rr=ranks(graph(cells))
    sorted_cells=sorted(cells);n=len(cells)
    exact,flags,_=actual.rule(board,ss,[0,1],[index(START)],0,True)
    approx,flags2,_=actual.rule(board,ss,[0,1],[index(START)],12,True)
    expected=.23/n
    for i in range(12):
        lo,hi=i*n//12,(i+1)*n//12
        h=sorted_cells[(lo+hi)//2]
        if rr[h].index(START)>=n//2:expected+=.77*(hi-lo)/(n*(n-n//2))
    assert abs(exact[0]-float(ref["A"]))<1e-12 and abs(approx[0]-expected)<1e-12
    assert flags[0,1,0]==(0 if ref["admitted"] else 8) and np.array_equal(flags,flags2)
    return (*law,sha256(board.tobytes()).hexdigest(),board),dict(
        pA=float(exact[0]),stratified=float(approx[0]),pB=float(c[0]),required_F=float(mass[1,0]),
        incidental_F=float(mass[0,0]),flags=flags[0].tolist(),first_mask=int(masks[1]))


def filter_lines():
    cases=[]
    for length,service in ((119,[(20,"F")]),(120,[(20,"F")]),(121,[(20,"F"),(70,"F")]),
                           (220,[(70,"F"),(140,"F"),(210,"F"),(20,"R")]),
                           (15,[(3,"F"),(7,"F"),(12,"R")]), (13,[(5,"F"),(14,"R")])):
        width=max(length,*(p for p,_ in service))+1
        sites=[length]+[p for p,_ in service]
        types=[0]+[1 if c=="F" else 2 for _,c in service]
        symbols=dict(service)
        grid=np.ones((1,width),np.uint8)
        _,flags,_=actual.rule(grid,sites,types,[0],12,True)
        adj=graph({(x,0) for x in range(width)})
        for i in range(len(sites)):
            for j in range(len(sites)):
                if j and (not i or types[j]==types[i]):continue
                order=[sites[k] for k in (i,j) if k]+[length]
                route=[(0,0)]
                for target in order:route.extend(path(adj,route[-1],(target,0))[1:])
                tape="".join("B" if x==length else symbols.get(x,".") for x,_ in route[1:])
                needed="".join("F" if types[k]==1 else "R" for k in (i,j) if k)
                ok,reason=admission(tape,length,needed)
                assert (flags[0,i,j]==0)==ok,(length,i,j,tape,flags[0,i,j],reason)
                cases.append(dict(length=length,stations=service,order=[i,j],accepted=ok,native_bits=int(flags[0,i,j])))
    return cases


def check():
    laws=[];details=[]
    for upper in (True,False):
        law,stat=special(geometry(upper))
        laws.append(law);details.append(stat)
    visited=np.zeros(2,dtype=float)
    old=actual.prev.recovered("full",laws,visited,np.array([0,1]))
    d=dict(laws=laws,results=dict(full=old),types=np.array([0,1]),sites=np.array([GOAL[1]*13+GOAL[0],FUEL[1]*13+FUEL[0]]),
           starts=np.array([START[1]*13+START[0]]),evidence=visited)
    modes,extra=actual.corrected(d,actual.MODES,True)
    for key in ("fixed","admit","start"):
        np.testing.assert_allclose(modes[key]["target"],modes["old"]["target"],atol=1e-12,rtol=0)
    assert modes["fixed"]["unit"][1,0]==1 and modes["fixed"]["unit"][1,2]==0
    assert not np.allclose(modes["free"]["target"],modes["old"]["target"])
    old_table=np.array([[.15,.03,1e-15],[.55,.27-1e-15,0.]])
    new_table=np.array([[.7,0.,0.],[.3,0.,0.]])
    fixed,missing=actual.standardized(old_table,new_table)
    assert np.array_equal(fixed[:,1:],old_table[:,1:]) and list(missing)==[False,True,True]
    assert np.allclose(fixed.sum(0),old_table.sum(0),atol=1e-15,rtol=0)
    empty,_=actual.standardized(old_table,np.zeros_like(old_table))
    assert np.array_equal(empty,old_table)
    return dict(graph_checks=details,admission_cases=filter_lines(),preserved_target=modes["fixed"]["target"].tolist(),
                votes_toward_F={m:modes[m]["unit"][1].tolist() for m in actual.MODES},
                zero_column_fallback=True,whole_table_fallback=True,
                sha={name:sha256((HERE.parent/name).read_bytes()).hexdigest() for name in
                     ("policy_impl.py","placement71.py","admit.cpp","admit.dll","placement.cpp","placement.dll")})


if __name__=="__main__":
    report=check()
    with (HERE/"V90-NATIVE-1.json").open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k not in ("sha","admission_cases")}))
    print("order comparisons",len(report["admission_cases"]))
