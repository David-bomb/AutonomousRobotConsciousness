"""PP-M independently enumerates the native resource transitions on fixed paths."""
import numpy as np
from run import save
from maps_base import encode
from policy_impl import requirements,PERMS
from policy import BlindView
from maze.interface import Move


def line(path,siteids):
    grid=("#"*(len(path)+2),"#"+path+"#","#"*(len(path)+2))
    w=len(grid[0])
    sites=np.asarray([w+1+i for i in siteids],np.int32)
    v=BlindView(grid,("###",grid[1][:3],"###"),(1,1),siteids[0],0,None,None,None,None)
    pub=encode(v)
    road=np.asarray([[c!="#" for c in r] for r in grid],bool)
    return v,sites,pub,road


def simulate(symbols,f,h,parity):
    for i,c in enumerate(symbols,1):
        f-=1;h-=int((parity+i)%2==0)
        if c=="F": f=100
        if c=="R": h=100
        if c=="B":return True
        if f<=0 or h<=0:return False
    return False


def main():
    checks=0;examples=[]
    patterns=[".B","..B","...B",".FRB","..F.R.B",".RF..B",".F"+"."*98+"RB",".F"+"."*101+"RB",
              ".R"+"F."*99+"B",".R"+"F."*101+"B"]
    for path in patterns:
        v,sites,pub,g=line(path,[path.index("B")])
        r=requirements(v,pub,g[None],sites,np.array([[0,-1,-1]],np.int32),np.zeros((1,3),np.int32))[0,0,1]
        assert r[0]==len(path)-1 and r[4]==0
        for f in (1,2,3,5,50,99,100):
            for h in (1,2,3,5,50,99,100):
                for ph in (0,1):
                    ok=f>=r[1] and h>=r[2+ph]
                    assert bool(ok)==simulate(path[1:],f,h,ph),(path,f,h,ph,r)
                    checks+=1
        examples.append(dict(path=path,thresholds=r.tolist()))
    path=".B.F";v,s,pub,g=line(path,[1,3])
    orders=np.array([[1,0,-1]],np.int32)
    r=requirements(v,pub,g[None],s,orders,np.zeros((1,3),np.int32))[0,0,1]
    assert r[0]==1 and r[5]==1
    v,s,pub,g=line(".F..B",[4,1])
    g[1,3]=False
    r=requirements(v,pub,g[None],s,orders,np.zeros((1,3),np.int32))[0,0,1]
    assert r[0]<0 and r[4]==2
    assert all(np.array_equal(np.sort(PERMS[:,j]),np.arange(8)) for j in range(3))
    assert np.any(PERMS[:,0]!=PERMS[:,1]) and np.any(PERMS[:,0]!=PERMS[:,2])
    save("PP-M-result.json",dict(resource_conditions=checks,early_B=True,no_tail=True,
         permutations=PERMS.tolist(),examples=examples))
