"""Pre-registered synthetic checks of return ordering and T01 label geometry."""
from itertools import permutations
import numpy as np
from common import BlindView,start,write
from frontier import Scene,Door,select,road_graph,scene
from data import label


def artificial(rows,doors,component,goal,target):
    h,w=len(rows),len(rows[0]);c=np.zeros(h*w,bool);c[component]=True
    groups=[Door(np.array([u]),np.array([v]),u,0,0) for u,v in doors]
    st=Scene((h,w),component[0],target,goal,c,groups,None,None,None,None)
    return label(st,np.frombuffer("".join(rows).encode("ascii"),np.uint8))


def main():
    out=start("FR-MATH",dict(source="hand-specified digital grids and orderings"))
    dist=np.array([[0,6],[6,0],[5,1]])
    p=np.array([.9,.5]);s=np.array([5,2]);e=np.array([5,1])
    one=select(dist,p,s,e,40,False)(2,3)
    rec=select(dist,p,s,e,40,True)(2,3)
    def fixed_order(order):
        def price(j,origin):
            if j==len(order):
                return 40
            i=order[j]
            return dist[origin,i]+p[i]*s[i]+(1-p[i])*(e[i]+price(j+1,i))
        return float(price(0,2))
    orders={str(v):fixed_order(v) for v in permutations(range(2))}
    assert one[1]==0 and rec[1]==1 and abs(rec[0]-min(orders.values()))<1e-8
    results={"one_step":list(one),"recursive":list(rec),"orders":orders}
    for name,row,expected in (("open","...B",[1,3,0]),("closed",".#.B",[0,0,0]),("dead_end","..#B",[0,0,2])):
        y,_=artificial([row],[(0,1)],[0],3,3)
        assert np.array_equal(y[0],expected)
        results[name]=y[0].tolist()
    y,shared=artificial(["..#B","..##","..##"],[(0,1),(8,9)],[0,4,8],3,3)
    assert (y[:2,2]==6).all() and shared[0,1]==3
    results["shared_dead_end"]=[y[:2].tolist(),int(shared[0,1])]
    y,_=artificial(["..BF"],[(0,1)],[0],2,3)
    assert y[0,0]==0 and y[0,2]==2
    results["service_behind_finish"]=y[0].tolist()
    for rows,edge in ((["..",".."],1),([".#",".."],0)):
        open_=np.frombuffer("".join(rows).encode("ascii"),np.uint8)!=ord("#")
        assert int(road_graph((2,2),open_,open_)[0,3])==edge
    v=BlindView(("..??B",),("###","#..","###"),(0,0),4,0,None,None,None,None)
    st=scene(v,4)
    assert len(st.doors)==1 and not st.active
    results["absent_services"]={"doors":len(st.doors),"active":st.active}
    results["corner_checks"]=2
    write(out/"result.json",results);print(results)


if __name__=="__main__":
    main()
