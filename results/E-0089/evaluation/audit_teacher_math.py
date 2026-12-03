"""F89-G. Check the actual training-label interface with independently derived per-action regrets."""
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
from check_geometry import HERE,BR,R,points,distances,neighbors
sys.path.insert(0,str(BR))
from collect89 import Labels
def main():
    checks=zero=absent=0
    values=set()
    for template in [(".B",".F"),(".B.F",),(".??.B","..#..","R?..F"),("..B",)]:
        w=len(template[0]);goal,=points(template,"B");u=points(template,"?")
        for bits in product(".#",repeat=len(u)):
            rows=[list(r) for r in template]
            for (x,y),b in zip(u,bits):rows[y][x]=b
            board=tuple("".join(r) for r in rows)
            labeler=Labels(board,goal);tlist=[goal]+points(board,"F")+points(board,"R")
            sites=np.array([y*w+x for x,y in tlist])
            for p in points(board,".BFR"):
                prices,reasons=labeler.prices(p,sites)
                for k,t in enumerate(tlist):
                    ref=distances(board,[t],forbidden=goal if t!=goal else None)
                    want=[-1]*8
                    if p==t:
                        reason="at-address";zero+=1
                    elif p not in ref:
                        reason="unreachable-before-goal";absent+=1
                    else:
                        reason="reachable"
                        for a,q in neighbors(board,p):
                            if q in ref:
                                want[a]=1+ref[q]-ref[p]
                                values.add(want[a])
                    assert reason==reasons[k] and list(prices[k])==want
                    checks+=1
    assert values=={0,1,2}
    result=dict(address_rows=checks,physical_command_entries=8*checks,at_address=zero,unreachable=absent,values=sorted(values))
    with (HERE/"teacher-math.json").open("x",encoding="utf-8") as file:json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
