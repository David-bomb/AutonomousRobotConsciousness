"""F89-G. Check address fields on synthetic rectangular boards against an independent coordinate BFS."""
from itertools import product
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
BR=HERE.parent
R=BR.parent
sys.path[:0]=[str(BR),str(R/"E-0078"),str(R/"E-0018"),str(R.parent),str(R/"E-0086/evaluation")]
from roads89 import exact_bounds,proposal
from reference86 import points,distances,neighbors
def run():
    full=sites_cnt=actions=zeros=unreachable=0
    values=set()
    for template in [(".B",".F"),(".B.F",),(".??.B","..#..","R?..F"),("..B",)]:
        w=len(template[0]);goal,=points(template,"B");gi=goal[1]*w+goal[0]
        all_sites,lower,upper=exact_bounds(template,gi)
        targets=[goal]+points(template,"F")+points(template,"R")
        assert list(all_sites)==[y*w+x for x,y in targets]
        unknown=points(template,"?")
        for choices in product(".#",repeat=len(unknown)):
            rows=[list(r) for r in template]
            for (x,y),c in zip(unknown,choices):rows[y][x]=c
            board=tuple("".join(r) for r in rows); ids,actual,conservative=exact_bounds(board,gi)
            assert np.array_equal(ids,all_sites) and np.array_equal(actual,conservative)
            assert np.all(lower<=actual) and np.all(actual<=upper)
            for k,t in enumerate(targets):
                ref=distances(board,[t],forbidden=None if t==goal else goal)
                for p in points(board,".BFR"):
                    px,py=p;d=ref.get(p,np.inf)
                    assert actual[k,py*w+px]==d
                    if not np.isfinite(d):
                        unreachable+=1;continue
                    if d==0:
                        zeros+=1;continue
                    first=[]
                    for a,q in neighbors(board,p):
                        if q==goal and t!=goal:continue
                        cost=int(1+ref[q]-d)
                        assert cost==int(1+actual[k,q[1]*w+q[0]]-actual[k,py*w+px]) and cost in (0,1,2)
                        first.append(cost);actions+=1;values.add(cost)
                    assert min(first)==0
                sites_cnt+=1
            full+=1
    assert values=={0,1,2}
    assert exact_bounds((".B",".F"),1)[1][1,0]==1
    assert np.isinf(exact_bounds((".B.F",),1)[1][1,0])
    legal=np.array([True,False,True,False,False,False,False,False])
    _,pr=proposal(np.array([1]),0,np.array([1.]),legal,-1,np.array([1]))
    assert np.all(pr[~legal]==0) and pr.argmax()==0 and np.isclose(pr.sum(),1)
    result=dict(complete_boards=full,address_fields=sites_cnt,legal_action_costs=actions,possible_costs=sorted(values),
                at_address=zeros,unreachable=unreachable,diagonal_finish_support=True,illegal_action_mass=0)
    with (HERE/"F89-G.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    run()
